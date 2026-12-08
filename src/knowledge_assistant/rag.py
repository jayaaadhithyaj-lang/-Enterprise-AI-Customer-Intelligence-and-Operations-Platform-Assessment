import asyncio
import json
import csv
import re
from contextvars import ContextVar
import httpx
import tiktoken
from openai import AsyncOpenAI
from sentence_transformers import CrossEncoder
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
)
from src.common.config import Config
from src.knowledge_assistant.search import DocumentSearch


class RAGAssistant:

    def __init__(self):
        Config.check_openrouter_key()
        self.search = DocumentSearch()
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.api_key = Config.OPENROUTER_API_KEY
        self.api_url = Config.OPENROUTER_API_URL
        self.model = Config.OPENROUTER_MODEL

        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self._last_usage = ContextVar("rag_last_usage", default={})
        self._last_contexts = ContextVar("rag_last_contexts", default=[])

    @property
    def last_usage(self):
        return self._last_usage.get()

    @property
    def last_contexts(self):
        return self._last_contexts.get()

    def count_tokens(self, text):
        return len(self.tokenizer.encode(text))

    async def call_openrouter(self, messages):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "top_p": 0.9,
        }

        for attempt in range(4):
            async with httpx.AsyncClient(timeout=90) as client:
                response = await client.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                )
            if response.status_code == 429:
                if attempt == 3:
                    response.raise_for_status()

                await asyncio.sleep(2**attempt)
                continue
            response.raise_for_status()
            result = response.json()

            usage = result.get("usage", {})
            previous_usage = self.last_usage.copy()

            previous_usage["prompt_tokens"] = previous_usage.get(
                "prompt_tokens", 0
            ) + usage.get("prompt_tokens", 0)

            previous_usage["completion_tokens"] = previous_usage.get(
                "completion_tokens", 0
            ) + usage.get("completion_tokens", 0)

            previous_usage["total_tokens"] = previous_usage.get(
                "total_tokens", 0
            ) + usage.get("total_tokens", 0)

            if usage.get("cost") is not None:
                previous_usage["provider_cost"] = (
                    previous_usage.get("provider_cost") or 0
                ) + usage["cost"]

            self._last_usage.set(previous_usage)

            return result

        raise RuntimeError("OpenRouter request failed")

    async def prepare_query(self, question):
        messages = [
            {
                "role": "system",
                "content": (
                    "Rewrite the question as a clear search query "
                    "and create a hypothetical answer for HyDE. "
                    "Return valid JSON with rewritten_query "
                    "and hypothetical_answer."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ]
        response = await self.call_openrouter(messages)
        content = response["choices"][0]["message"]["content"]

        try:
            content = content.strip()
            if content.startswith(""):
                content = re.sub(
                    r"\A(?:json)?\s*",
                    "",
                    content,
                    flags=re.IGNORECASE,
                )
                content = re.sub(
                    r"\s*\Z",
                    "",
                    content,
                )
            start = content.find("{")
            end = content.rfind("}")

            if start == -1 or end == -1 or end < start:
                return question, question
            result = json.loads(content[start : end + 1])
            rewritten = result.get("rewritten_query")
            hypothetical = result.get("hypothetical_answer")

            if not isinstance(rewritten, str) or not rewritten.strip():
                rewritten = question
            if not isinstance(hypothetical, str) or not hypothetical.strip():
                hypothetical = question
            return rewritten, hypothetical

        except (json.JSONDecodeError, TypeError, AttributeError):
            return question, question

    def retrieve_documents(self, question, rewritten, hypothetical):
        documents = {}
        for query in [question, rewritten, hypothetical]:
            results = self.search.hybrid_search(
                query,
                top_k=10,
                rrf_k=60,
            )
            for document in results:
                documents[document["id"]] = document
        return list(documents.values())

    def rerank_documents(self, question, documents):
        if not documents:
            return []
        pairs = [(question, document["text"]) for document in documents]
        scores = self.reranker.predict(pairs)

        for document, score in zip(documents, scores):
            document["rerank_score"] = float(score)
        documents.sort(
            key=lambda document: document["rerank_score"],
            reverse=True,
        )
        return documents[:5]

    def build_context(self, documents):
        context = []
        for document in documents:
            metadata = document.get("metadata", {})

            source = metadata.get("source", "Unknown document")
            page = metadata.get("page_number")
            section = metadata.get("section")

            if page is not None:
                citation = f"[Source: {source}, Page {page}]"
            else:
                citation = f"[Source: {source}]"

            section_info = ""
            if section:
                section_info = f"\nSection: {section}"
            context.append(f"{citation}{section_info}\n{document['text']}")
        return "\n\n".join(context)

    def build_messages(self, question, context, history=None):
        system_message = """
You are an enterprise knowledge assistant.
Answer using only the supplied document context.
Rules:
1. Do not invent information.
2. Include inline citations for factual claims.
3. Use the exact source filename and page number provided.
4. Never invent citations.
5. Cite every factual claim using the relevant source.
6. If the documents do not contain enough information,
   respond exactly: "I don't have information on that."
"""
        messages = [
            {
                "role": "system",
                "content": system_message,
            }
        ]
        if history:
            messages.extend(history[-20:])

        messages.append(
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n" f"Document context:\n{context}"
                ),
            }
        )
        return messages

    async def stream_answer(self, question, history=None):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        self._last_contexts.set([])

        self._last_usage.set(
            {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "provider_cost": None,
            }
        )

        rewritten, hypothetical = await self.prepare_query(question)

        documents = await asyncio.to_thread(
            self.retrieve_documents,
            question,
            rewritten,
            hypothetical,
        )

        documents = await asyncio.to_thread(
            self.rerank_documents,
            question,
            documents,
        )

        context = self.build_context(documents)
        contexts = [
            (
                f"[Source: {document.get('metadata', {}).get('source', 'Unknown document')}, "
                f"Page {document.get('metadata', {}).get('page_number', 'Unknown')}]\n"
                f"{document['text']}"
            )
            for document in documents
        ]
        self._last_contexts.set(contexts)

        if not documents:
            yield "I don't have information on that."
            return

        messages = self.build_messages(
            question,
            context,
            history,
        )

        prompt = "\n".join(message["content"] for message in messages)

        prompt_tokens = self.count_tokens(prompt)
        completion_tokens = 0
        provider_cost = None

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "top_p": 0.9,
            "stream": True,
            "stream_options": {
                "include_usage": True,
            },
        }

        for attempt in range(4):
            retry = False

            async with httpx.AsyncClient(timeout=90) as client:
                async with client.stream(
                    "POST",
                    self.api_url,
                    headers=headers,
                    json=payload,
                ) as response:

                    if response.status_code == 429:
                        if attempt == 3:
                            response.raise_for_status()

                        retry = True

                    else:
                        response.raise_for_status()

                        async for line in response.aiter_lines():
                            if not line.startswith("data:"):
                                continue

                            data = line[5:].strip()

                            if data == "[DONE]":
                                break

                            try:
                                event = json.loads(data)
                            except json.JSONDecodeError:
                                continue

                            usage = event.get("usage")

                            if usage:
                                prompt_tokens = usage.get(
                                    "prompt_tokens",
                                    prompt_tokens,
                                )

                                completion_tokens = usage.get(
                                    "completion_tokens",
                                    completion_tokens,
                                )

                                provider_cost = usage.get("cost")

                            choices = event.get("choices", [])

                            if choices:
                                content = choices[0].get("delta", {}).get("content")

                                if content:
                                    yield content

            if not retry:
                break
            await asyncio.sleep(2**attempt)

        previous_usage = self.last_usage.copy()

        previous_usage["prompt_tokens"] = (
            previous_usage.get("prompt_tokens", 0) + prompt_tokens
        )

        previous_usage["completion_tokens"] = (
            previous_usage.get("completion_tokens", 0) + completion_tokens
        )

        previous_usage["total_tokens"] = (
            previous_usage.get("total_tokens", 0) + prompt_tokens + completion_tokens
        )

        if provider_cost is not None:
            previous_usage["provider_cost"] = (
                previous_usage.get("provider_cost") or 0
            ) + provider_cost

        self._last_usage.set(previous_usage)

    async def answer_question(self, question, history=None):
        answer = []

        async for chunk in self.stream_answer(question, history):
            answer.append(chunk)

        return {
            "answer": "".join(answer),
            "token_usage": self.last_usage,
            "contexts": self.last_contexts,
        }

    async def evaluate_golden_questions(self):
        path = Config.DATA_DIR / "evaluation" / "golden_dataset.json"

        # evaluation_limit = 2

        with open(path, "r", encoding="utf-8") as file:
            questions = json.load(file)["questions"] #[:evaluation_limit]

        if not questions:
            raise ValueError("Golden dataset contains no questions")

        client = AsyncOpenAI(
            api_key=self.api_key,
            base_url="https://openrouter.ai/api/v1",
        )

        try:
            llm = llm_factory(
                self.model,
                client=client,
            )

            embeddings = HuggingFaceEmbeddings(model=Config.EMBEDDING_MODEL)

            faithfulness = Faithfulness(llm=llm)

            relevancy = AnswerRelevancy(
                llm=llm,
                embeddings=embeddings,
            )

            precision = ContextPrecision(llm=llm)

            results = []

            for item in questions:
                question = item["question"]
                reference = item["expected_answer"]

                response = await self.answer_question(question)

                answer = response["answer"]
                contexts = response["contexts"]

                if contexts:
                    faith = await faithfulness.ascore(
                        user_input=question,
                        response=answer,
                        retrieved_contexts=contexts,
                    )

                    context_score = await precision.ascore(
                        user_input=question,
                        reference=reference,
                        retrieved_contexts=contexts,
                    )

                    faith_score = faith.value
                    precision_score = context_score.value

                else:
                    faith_score = None
                    precision_score = None

                relevant = await relevancy.ascore(
                    user_input=question,
                    response=answer,
                )

                result = {
                    "question_id": item["question_id"],
                    "question": question,
                    "expected_answer": reference,
                    "generated_answer": answer,
                    "retrieved_contexts": "\n\n".join(contexts),
                    "faithfulness": faith_score,
                    "answer_relevancy": relevant.value,
                    "context_precision": precision_score,
                }

                results.append(result)

                print(item["question_id"], result)

            output = Config.OUTPUTS_DIR / "reports"
            output.mkdir(parents=True, exist_ok=True)

            fieldnames = [
                "question_id",
                "question",
                "expected_answer",
                "generated_answer",
                "retrieved_contexts",
                "faithfulness",
                "answer_relevancy",
                "context_precision",
            ]

            with open(
                output / "ragas_evaluation.csv",
                "w",
                newline="",
                encoding="utf-8",
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=fieldnames,
                )

                writer.writeheader()
                writer.writerows(results)

            print(
                "Evaluation report saved:",
                output / "ragas_evaluation.csv",
            )

            return results

        finally:
            await client.close()

    def close(self):
        self.search.close()


if __name__ == "__main__":

    async def main():
        assistant = RAGAssistant()

        try:
            await assistant.evaluate_golden_questions()

        finally:
            assistant.close()

    asyncio.run(main())
