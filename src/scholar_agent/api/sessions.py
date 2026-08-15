"""Copilot sessions: manager + SSE chat handler.

The SSE contract (one JSON object per ``data:`` line):
``thought`` / ``tool_call`` / ``tool_result`` / ``parse`` / ``retrieval`` /
``draft`` / ``edit`` / ``compile`` / ``faithfulness`` events stream live from
the ReAct loop via the context's asyncio.Queue; a final ``final`` event
carries the assistant's answer, ``error`` carries a failure.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid

from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage

from ..agent import Copilot, make_context
from ..config import get_settings

logger = logging.getLogger(__name__)


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


class SessionHandler:
    def __init__(self, session_id: str):
        settings = get_settings()
        self.session_id = session_id
        self.work_dir = settings.workspace_dir / "sessions" / session_id
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.ctx = make_context(session_id, self.work_dir)
        self.copilot = Copilot(self.ctx)
        self.history: list[dict] = []  # OpenAI-style {role, content}

    @property
    def document_state(self):
        return self.ctx.doc_state

    # ------------------------------------------------------------------
    async def chat(self, message: str) -> StreamingResponse:
        self.history.append({"role": "user", "content": message})

        async def event_stream():
            task = asyncio.create_task(self._drive())
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(self.ctx.events.get(), timeout=0.4)
                    except TimeoutError:
                        if task.done():
                            # drain leftovers, then stop
                            while not self.ctx.events.empty():
                                yield _sse(self.ctx.events.get_nowait())
                            break
                        continue
                    yield _sse(event)
                final = await task  # _drive never raises; defensive only
                yield _sse({"type": "final", "content": final})
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception("session %s stream failed", self.session_id)
                yield _sse({"type": "error", "content": str(exc)[:400]})
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    async def _drive(self) -> str:
        messages = [
            HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])
            for m in self.history
        ]
        try:
            response = await self.copilot.run(messages)
            content = response.content or "(no final answer produced)"
        except Exception as exc:  # noqa: BLE001 - budget/recursion guardrails land here
            logger.exception("session %s agent run failed", self.session_id)
            content = f"(agent stopped early: {str(exc)[:300]})"
        self.history.append({"role": "assistant", "content": content})
        return content


class SessionManager:
    def __init__(self):
        self._handlers: dict[str, SessionHandler] = {}

    def create(self) -> SessionHandler:
        session_id = uuid.uuid4().hex[:12]
        handler = SessionHandler(session_id)
        self._handlers[session_id] = handler
        return handler

    def get(self, session_id: str) -> SessionHandler | None:
        return self._handlers.get(session_id)

    def list_ids(self) -> list[str]:
        return list(self._handlers)


session_manager = SessionManager()
