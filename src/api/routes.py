import uuid
import time
import secrets
import tempfile
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
from typing import Any
import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException, Depends, Header, Request, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import func
from starlette.concurrency import run_in_threadpool
from src.common.config import Config
from src.business_agent.agent import BusinessAgent
from src.common.database import *
from src.knowledge_assistant.rag import RAGAssistant
from src.knowledge_assistant.search import DocumentSearch
from src.ticket_intelligence.classification import TicketClassifier
from src.customer_prediction.prediction import *
from src.document_analyser.document_analysis import DocumentAnalyzer
from src.document_analyser.document_reader import DocumentReader

router = APIRouter()

request_times = defaultdict(list)

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"


@lru_cache
def get_rag_assistant():
    return RAGAssistant()

@lru_cache
def get_document_search():
    return DocumentSearch()


class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None


class AgentRunRequest(BaseModel):
    message: str
    session_id: str | None = None


class ApprovalRequest(BaseModel):
    approved: bool


class TicketRequest(BaseModel):
    ticket_text: str


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class ChurnRequest(BaseModel):
    features: dict[str, Any]
    model_name: str = "logistic_regression"


def verify_api_key(x_api_key: str = Header(None)):
    if not Config.API_KEY:
        raise HTTPException(
            status_code=503,
            detail="API key is not configured",
        )
    if not x_api_key or not secrets.compare_digest(x_api_key, Config.API_KEY):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
        )
    

def check_rate_limit(request: Request):
    client_ip = request.client.host if request.client else "unknown"
    current_time = time.time()
    request_times[client_ip] = [
        timestamp
        for timestamp in request_times[client_ip]
        if current_time - timestamp < 60
    ]
    if len(request_times[client_ip]) >= 10:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Try again later.",
        )
    request_times[client_ip].append(current_time)


def load_conversation(session_id):
    db = SessionLocal()
    try:
        count = (
            db.query(func.count(ChatMessage.id))
            .filter(ChatMessage.session_id == session_id)
            .scalar()
        )
        summary_record = get_conversation_summary(db, session_id)
        summary = summary_record.summary if summary_record else None
        older = []

        if count > 30:
            older = get_messages_to_summarize(db, session_id, keep_last=20)
        recent = get_conversation_history(db, session_id, limit=20)
        return (
            count,
            summary,
            [
                {
                    "id": m.id,
                    "role": m.role,
                    "content": m.content,
                }
                for m in older
            ],
            [
                {
                    "role": m.role,
                    "content": m.content,
                }
                for m in recent
            ],
        )
    finally:
        db.close()


def update_summary(session_id, summary, message_ids):
    db = SessionLocal()
    try:
        save_conversation_summary(db, session_id, summary)
        delete_summarized_messages(db, message_ids)
    finally:
        db.close()


def save_user_message(session_id, question):
    db = SessionLocal()
    try:
        save_message(db, session_id, "user", question)
    finally:
        db.close()


def save_assistant_message(session_id, answer):
    db = SessionLocal()
    try:
        save_message(db, session_id, "assistant", answer)
    finally:
        db.close()


@router.get("/health")
def health_check():
    return {"status": "healthy"}


@router.post("/chat")
async def chat(
    request: ChatRequest,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_rate_limit),
):
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty",
        )

    session_id = request.session_id or str(uuid.uuid4())
    assistant = get_rag_assistant()
    count, summary, older, history = await run_in_threadpool(
        load_conversation, session_id
    )
    if count > 30 and older:
        old_text = "\n".join(f"{m['role']}: {m['content']}" for m in older)
        messages = [
            {
                "role": "system",
                "content": (
                    "Summarise this conversation. Preserve "
                    "important questions, decisions and context. "
                    "Do not invent facts. Return only the summary."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Previous summary: {summary or 'None'}\n\n"
                    f"Older messages:\n{old_text}"
                ),
            },
        ]

        response = await assistant.call_openrouter(messages)
        new_summary = response["choices"][0]["message"]["content"]
        message_ids = [m["id"] for m in older]

        await run_in_threadpool(
            update_summary,
            session_id,
            new_summary,
            message_ids,
        )
        _, summary, _, history = await run_in_threadpool(load_conversation, session_id)
    if summary:
        history = [
            {
                "role": "system",
                "content": (f"Previous conversation summary:\n{summary}"),
            }
        ] + history[-19:]
    await run_in_threadpool(
        save_user_message,
        session_id,
        request.question,
    )

    async def generate_answer():
        answer_parts = []
        async for chunk in assistant.stream_answer(request.question, history):
            answer_parts.append(chunk)
            yield chunk
        await run_in_threadpool(
            save_assistant_message,
            session_id,
            "".join(answer_parts),
        )
    return StreamingResponse(
        generate_answer(),
        media_type="text/plain",
        headers={"X-Session-ID": session_id},
    )

@router.post("/agent/run")
async def run_agent(
    request: AgentRunRequest,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_rate_limit),
):
    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty",
        )
    session_id = request.session_id or str(uuid.uuid4())

    def execute_agent():
        agent = BusinessAgent()

        try:
            return agent.run(
                request.message,
                session_id,
            )
        finally:
            agent.close()
    try:
        result = await run_in_threadpool(execute_agent)
        return result
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Agent execution failed: {str(error)}",
        )
@router.post("/agent/approve/{action_id}")
async def approve_agent_action(
    action_id: str,
    request: ApprovalRequest,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_rate_limit),
):
    def process_approval():
        agent = BusinessAgent()
        try:
            return agent.approve_action(
                action_id,
                request.approved,
            )
        finally:
            agent.close()

    try:
        result = await run_in_threadpool(process_approval)
        if not result.get("success"):
            raise HTTPException(
                status_code=404,
                detail=result.get("error", "Approval failed"),
            )
        return result
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Approval failed: {str(error)}",
        )


@router.post("/search")
async def search_documents(
    request: SearchRequest,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_rate_limit),
):
    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Search query cannot be empty",
        )
    if not 1 <= request.top_k <= 20:
        raise HTTPException(
            status_code=400,
            detail="top_k must be between 1 and 20",
        )
    try:
        search_engine = get_document_search()
        results = await run_in_threadpool(
            search_engine.hybrid_search,
            request.query,
            request.top_k,
        )
        return {
            "query": request.query,
            "total_results": len(results),
            "results": results,
        }
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document search failed: {str(error)}",
        )

@router.post("/predict/churn")
async def predict_churn(
    request: ChurnRequest,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_rate_limit),
):
    required_features = [
        "annual_contract_value",
        "health_score",
        "monthly_active_users",
        "signup_year",
        "signup_month",
        "contract_length_days",
        "health_activity_interaction",
        "log_monthly_active_users",
        "log_annual_contract_value",
        "industry",
        "region",
        "plan",
        "country",
        "consent_marketing",
    ]
    model_names = [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
    ]
    if request.model_name not in model_names:
        raise HTTPException(
            status_code=400,
            detail=f"Choose a model from: {model_names}",
        )
    missing_features = [
        feature for feature in required_features if feature not in request.features
    ]

    if missing_features:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Missing required features",
                "missing_features": missing_features,
            },
        )
    model_path = MODEL_DIR / f"churn_{request.model_name}.pkl"

    if not model_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Model file not found: {model_path.name}",
        )
    try:
        model = await run_in_threadpool(joblib.load, model_path)
        input_data = pd.DataFrame(
            [{feature: request.features[feature] for feature in required_features}]
        )
        prediction = await run_in_threadpool(model.predict, input_data)
        probability = None
        if hasattr(model, "predict_proba"):
            probabilities = await run_in_threadpool(model.predict_proba, input_data)
            probability = float(probabilities[0][1])
        return {
            "prediction": int(prediction[0]),
            "churn_probability": probability,
            "model": request.model_name,
        }
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Churn prediction failed: {str(error)}",
        )

@router.post("/predict/ticket")
async def predict_ticket(
    request: TicketRequest,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_rate_limit),
):
    if not request.ticket_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Ticket text cannot be empty",
        )
    try:
        def classify():
            classifier = TicketClassifier()

            predictions = classifier.predict_ticket(request.ticket_text)
            entities = classifier.extract_entities(request.ticket_text)
            return predictions, entities

        predictions, entities = await run_in_threadpool(classify)
        return {
            "ticket_text": request.ticket_text,
            "predictions": predictions,
            "entities": entities,
        }
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Ticket prediction failed: {str(error)}",
        )

@router.post("/analyze/document")
async def analyze_document(
    file: UploadFile = File(...),
    document_type: str = Form("resume"),
    job_description: str = Form(""),
    _: None = Depends(verify_api_key),
    __: None = Depends(check_rate_limit),
):
    allowed_extensions = {
        ".pdf",
        ".docx",
        ".txt",
    }
    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX and TXT files are supported",
        )
    temporary_path = None

    try:
        file_content = await file.read()
        if not file_content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty",
            )

        if len(file_content) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="File size cannot exceed 10 MB",
            )

        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temporary_file:
            temporary_file.write(file_content)
            temporary_path = temporary_file.name

        def process_document():
            reader = DocumentReader()
            document = reader.read_document(temporary_path)
            analyzer = DocumentAnalyzer()
            return analyzer.analyze_document(
                document["text"],
                document_type=document_type,
                job_description=job_description or None,
            )
        result = await run_in_threadpool(process_document)
        return {
            "file_name": file.filename,
            "analysis": result,
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document analysis failed: {str(error)}",
        )
    finally:
        if temporary_path and Path(temporary_path).exists():
            Path(temporary_path).unlink()
        await file.close()
