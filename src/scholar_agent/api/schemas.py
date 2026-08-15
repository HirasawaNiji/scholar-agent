"""API request/response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    doc_id: str
    source_name: str
    backend: str
    chunks: int = 0
    markdown_path: str = ""
    images_dir: str = ""


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


class GenerateRequest(BaseModel):
    doc_id: str
    instructions: str | None = Field(default=None, description="Optional writing brief")


class GenerateResponse(BaseModel):
    task_id: str


class ProgressEvent(BaseModel):
    event: str
    data: dict = {}


class TaskStatus(BaseModel):
    task_id: str
    status: str  # queued | running | success | failed
    events: list[ProgressEvent] = []
    result: dict | None = None
    error: str | None = None


class SessionInfo(BaseModel):
    session_id: str
    title: str = ""


class SessionListResponse(BaseModel):
    sessions: list[SessionInfo]


class ChatRequest(BaseModel):
    message: str
