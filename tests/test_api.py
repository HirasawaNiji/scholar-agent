"""API surface tests with a mocked agent backend (no bge model, no network)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from scholar_agent.agent.state import DocumentState
from scholar_agent.agent.tools import CopilotContext
from scholar_agent.api import sessions as sessions_mod
from scholar_agent.api.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "llm_configured" in body


def test_create_session_without_llm_key_returns_503(monkeypatch, tmp_path):
    from scholar_agent.config import Settings
    from scholar_agent.llm.client import reset_llm_client

    monkeypatch.chdir(tmp_path)
    reset_llm_client()
    monkeypatch.setattr(
        "scholar_agent.llm.client.get_settings",
        lambda: Settings(llm_api_key=""),
    )
    resp = client.post("/api/sessions")
    assert resp.status_code == 503
    assert "LLM_API_KEY" in resp.json()["detail"]
    reset_llm_client()


def test_documents_empty():
    resp = client.get("/api/documents")
    assert resp.status_code == 200
    assert "documents" in resp.json()


def _patch_context(monkeypatch, fake_llm, fake_library):
    def fake_make_context(session_id, work_dir, llm=None, library=None):
        return CopilotContext(
            llm=fake_llm,
            library=fake_library,
            doc_state=DocumentState(session_id=session_id, work_dir=str(work_dir)),
        )

    monkeypatch.setattr(sessions_mod, "make_context", fake_make_context)


def test_session_chat_sse_roundtrip(monkeypatch, tmp_path, fake_llm, fake_library):
    _patch_context(monkeypatch, fake_llm, fake_library)
    monkeypatch.chdir(tmp_path)  # keep lifespan dirs out of the repo

    resp = client.post("/api/sessions")
    assert resp.status_code == 200
    session_id = resp.json()["session_id"]

    with client.stream("POST", f"/api/sessions/{session_id}/chat", json={"message": "hello"}) as stream:
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("text/event-stream")
        body = "".join(stream.iter_text())

    assert '"final"' in body
    assert "ok" in body  # FakeLLM's scripted answer


def test_session_pdf_not_ready(monkeypatch, tmp_path, fake_llm, fake_library):
    _patch_context(monkeypatch, fake_llm, fake_library)
    monkeypatch.chdir(tmp_path)

    session_id = client.post("/api/sessions").json()["session_id"]
    resp = client.get(f"/api/sessions/{session_id}/pdf")
    assert resp.status_code == 404


def test_unknown_session_404():
    assert client.post("/api/sessions/nope/chat", json={"message": "x"}).status_code == 404
