import pytest
from fastapi.testclient import TestClient

from task4.app import LLMClient, SessionStore, app, get_llm, get_settings, get_store

HEADERS = {"x-api-key": "week5_secret_key"}
BAD_HEADERS = {"x-api-key": "wrong_key"}


class FakeLLM(LLMClient):
    def __init__(self, should_fail=False):
        self.should_fail = should_fail

    def generate_reply(self, history):
        if self.should_fail:
            raise RuntimeError("Upstream down")
        return f"Mock reply to: {history[-1]['content']}"


@pytest.fixture
def client():
    store = SessionStore()
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_llm] = lambda: FakeLLM()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_is_public(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_missing_api_key_returns_401(client):
    res = client.post("/sessions")
    assert res.status_code == 401
    assert res.json()["error"]["code"] == 401


def test_invalid_api_key_returns_403(client):
    res = client.post("/sessions", headers=BAD_HEADERS)
    assert res.status_code == 403
    assert res.json()["error"]["code"] == 403


def test_create_session_and_chat(client):
    sid = client.post("/sessions", headers=HEADERS).json()["session_id"]
    res = client.post(f"/sessions/{sid}/chat", json={"message": "Hello"}, headers=HEADERS)
    assert res.status_code == 200
    assert res.json()["reply"] == "Mock reply to: Hello"


def test_get_messages_history(client):
    sid = client.post("/sessions", headers=HEADERS).json()["session_id"]
    client.post(f"/sessions/{sid}/chat", json={"message": "Hi"}, headers=HEADERS)
    res = client.get(f"/sessions/{sid}/messages", headers=HEADERS)
    assert res.status_code == 200
    assert len(res.json()["messages"]) == 2


def test_empty_message_returns_422(client):
    sid = client.post("/sessions", headers=HEADERS).json()["session_id"]
    res = client.post(f"/sessions/{sid}/chat", json={"message": ""}, headers=HEADERS)
    assert res.status_code == 422


def test_unknown_session_returns_404(client):
    res = client.get("/sessions/bad_id/messages", headers=HEADERS)
    assert res.status_code == 404
    assert res.json()["error"]["code"] == 404


def test_llm_failure_returns_502(client):
    sid = client.post("/sessions", headers=HEADERS).json()["session_id"]
    app.dependency_overrides[get_llm] = lambda: FakeLLM(should_fail=True)
    res = client.post(f"/sessions/{sid}/chat", json={"message": "Hi"}, headers=HEADERS)
    assert res.status_code == 502
    assert res.json()["error"]["code"] == 502