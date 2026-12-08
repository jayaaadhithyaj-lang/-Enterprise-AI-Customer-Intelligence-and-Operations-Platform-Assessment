import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
import src.api.api as api_module
import src.api.routes as routes
from src.common.config import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

class FakeRAGAssistant:

    async def stream_answer(self, question, history):
        yield "Test answer"


@pytest.fixture
def client(monkeypatch):

    monkeypatch.setattr(Config, "API_KEY", "test-secret")
    monkeypatch.setattr(api_module, "create_tables", lambda: None)
    monkeypatch.setattr(api_module, "close_database", lambda: None)

    monkeypatch.setattr(
        routes, "load_conversation", lambda session_id: (0, None, [], [])
    )

    monkeypatch.setattr(routes, "save_user_message", lambda session_id, question: None)
    monkeypatch.setattr(
        routes, "save_assistant_message", lambda session_id, answer: None
    )
    monkeypatch.setattr(routes, "get_rag_assistant", lambda: FakeRAGAssistant())

    routes.request_times.clear()

    with TestClient(api_module.app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_missing_api_key(client):
    response = client.post("/chat", json={"question": "Hello"})

    assert response.status_code == 401


def test_invalid_api_key(client):
    response = client.post(
        "/chat", json={"question": "Hello"}, headers={"x-api-key": "wrong-key"}
    )
    assert response.status_code == 401


def test_valid_api_key(client):
    response = client.post(
        "/chat", json={"question": "Hello"}, headers={"x-api-key": "test-secret"}
    )
    assert response.status_code == 200
    assert response.text == "Test answer"
    assert response.headers.get("X-Session-ID") is not None


def test_rate_limiting(client):
    headers = {"x-api-key": "test-secret"}
    for _ in range(10):

        response = client.post("/chat", json={"question": "Hello"}, headers=headers)
        assert response.status_code == 200

    response = client.post("/chat", json={"question": "Hello"}, headers=headers)
    assert response.status_code == 429
