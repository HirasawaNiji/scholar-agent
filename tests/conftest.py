"""Shared fixtures: a deterministic FakeLLM so tests never touch the network."""

from __future__ import annotations

from pathlib import Path

import pytest

from scholar_agent.agent.state import Citation, DocumentState
from scholar_agent.config import Settings


class FakeMessage:
    """Minimal stand-in for an OpenAI assistant message."""

    def __init__(self, content: str = "ok", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class FakeLLM:
    """Scripted async LLM: pops queued responses, records every call."""

    def __init__(self, responses: list[str] | None = None):
        self.responses = list(responses or [])
        self.calls: list[list[dict]] = []
        self.calls_made = 0

    def _next(self) -> str:
        return self.responses.pop(0) if self.responses else "ok"

    async def chat(self, messages, **kwargs):  # noqa: ANN001, ANN003
        self.calls.append(messages)
        self.calls_made += 1
        return self._next()

    async def chat_message(self, messages, **kwargs):  # noqa: ANN001, ANN003
        self.calls.append(messages)
        self.calls_made += 1
        return FakeMessage(self._next())


class FakeLibrary:
    """In-memory library stub: enough surface for the tools to run."""

    def __init__(self):
        self.search_results: list = []
        self.added: list[tuple] = []

    def search(self, query: str, k: int | None = None):
        return self.search_results[: k or 3]

    def add_markdown(self, markdown_path, doc_id: str, source_name: str) -> int:
        self.added.append((doc_id, source_name))
        return 7

    def get_chunk(self, chunk_id: str):
        return None

    def list_documents(self):
        return []


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_library() -> FakeLibrary:
    return FakeLibrary()


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        workspace_dir=tmp_path / "workspace",
    )


@pytest.fixture
def doc_state(tmp_path: Path) -> DocumentState:
    state = DocumentState(session_id="test", work_dir=str(tmp_path / "session"))
    state.register_citation(
        "doc1-0001",
        Citation(
            marker="doc1-0001",
            doc_id="doc1",
            chunk_id="doc1-0001",
            source_name="A Great Paper",
            source_text="The method converges at rate O(1/t).",
        ),
    )
    return state
