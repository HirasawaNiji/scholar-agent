"""FastAPI application: document onboarding, quick-mode generation, sessions.

Run: ``uv run uvicorn scholar_agent.api.main:app --reload``
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from ..config import get_settings
from ..parsing import parse_document
from ..rag import get_library
from .schemas import (
    ChatRequest,
    DocumentInfo,
    DocumentListResponse,
    GenerateRequest,
    GenerateResponse,
    ProgressEvent,
    SessionInfo,
    SessionListResponse,
    TaskStatus,
)
from .tasks import task_manager

logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.workspace_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    yield


app = FastAPI(title="ScholarAgent API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------
# Documents
# ----------------------------------------------------------------------
@app.post("/api/documents", response_model=DocumentInfo)
async def upload_document(file: UploadFile):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "only PDF uploads are supported")

    doc_id = uuid.uuid4().hex[:12]
    dest = settings.uploads_dir / f"{doc_id}-{file.filename}"
    content = await file.read()
    dest.write_bytes(content)

    try:
        parsed = await parse_document(dest, doc_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("parse failed for %s", file.filename)
        raise HTTPException(500, f"parsing failed: {exc}") from exc

    chunks = await asyncio.to_thread(
        get_library().add_markdown, parsed.markdown_path, doc_id, parsed.source_name
    )
    task_manager.register_document(
        doc_id, parsed.markdown_path, parsed.images_dir, parsed.backend, parsed.source_name
    )
    return DocumentInfo(
        doc_id=doc_id,
        source_name=parsed.source_name,
        backend=parsed.backend,
        chunks=chunks,
        markdown_path=str(parsed.markdown_path),
        images_dir=str(parsed.images_dir) if parsed.images_dir else "",
    )


@app.get("/api/documents", response_model=DocumentListResponse)
async def list_documents():
    return DocumentListResponse(
        documents=[DocumentInfo(**d, chunks=0) for d in task_manager.list_documents()]
    )


# ----------------------------------------------------------------------
# Quick-mode generation
# ----------------------------------------------------------------------
@app.post("/api/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    try:
        task_id = task_manager.start_generate(req.doc_id, req.instructions)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    return GenerateResponse(task_id=task_id)


@app.get("/api/tasks/{task_id}", response_model=TaskStatus)
async def task_status(task_id: str):
    task = task_manager.get(task_id)
    if task is None:
        raise HTTPException(404, "unknown task")
    return TaskStatus(
        task_id=task.task_id,
        status=task.status,
        events=[ProgressEvent(**e) for e in task.events],
        result=task.result,
        error=task.error,
    )


@app.get("/api/tasks/{task_id}/pdf")
async def task_pdf(task_id: str):
    task = task_manager.get(task_id)
    if task is None:
        raise HTTPException(404, "unknown task")
    pdf = (task.result or {}).get("pdf_path")
    if not pdf or not Path(pdf).exists():
        raise HTTPException(404, "pdf not ready")
    return FileResponse(pdf, media_type="application/pdf", filename="ScholarAgent_output.pdf")


# ----------------------------------------------------------------------
# Copilot sessions (chat with SSE) - wired in the agent layer
# ----------------------------------------------------------------------
@app.post("/api/sessions", response_model=SessionInfo, tags=["copilot"])
async def create_session():
    from ..llm.client import LLMNotConfiguredError
    from .sessions import session_manager

    try:
        handler = session_manager.create()
    except LLMNotConfiguredError as exc:
        raise HTTPException(503, str(exc)) from exc
    return SessionInfo(session_id=handler.session_id)


@app.get("/api/sessions", response_model=SessionListResponse, tags=["copilot"])
async def list_sessions():
    from .sessions import session_manager

    return SessionListResponse(
        sessions=[SessionInfo(session_id=s, title="") for s in session_manager.list_ids()]
    )


@app.post("/api/sessions/{session_id}/chat", tags=["copilot"])
async def chat(session_id: str, req: ChatRequest):
    from .sessions import session_manager

    handler = session_manager.get(session_id)
    if handler is None:
        raise HTTPException(404, "unknown session")
    return await handler.chat(req.message)


@app.get("/api/sessions/{session_id}/pdf", tags=["copilot"])
async def session_pdf(session_id: str):
    from .sessions import session_manager

    handler = session_manager.get(session_id)
    if handler is None:
        raise HTTPException(404, "unknown session")
    pdf_path = handler.document_state.pdf_path()
    if pdf_path is None or not pdf_path.exists():
        raise HTTPException(404, "pdf not ready")
    return FileResponse(pdf_path, media_type="application/pdf", filename="ScholarAgent_output.pdf")


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model": settings.llm_model,
        "llm_configured": bool(settings.llm_api_key.strip()),
    }
