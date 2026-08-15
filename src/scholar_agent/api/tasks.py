"""In-memory async task registry for the quick-mode pipeline.

Tasks run in the background; progress events accumulate and are served via
polling (``GET /api/tasks/{id}``). Kept deliberately in-memory: this is a
single-node demo service; swapping in Redis/DB-backed storage is a documented
extension point.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..pipeline.graph import FastPipelineResult, run_fast_pipeline

logger = logging.getLogger(__name__)


@dataclass
class Task:
    task_id: str
    status: str = "queued"  # queued | running | success | failed
    events: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None


class TaskManager:
    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._doc_meta: dict[str, dict[str, Any]] = {}  # doc_id -> parsed metadata

    # ------------------------------------------------------------------
    def register_document(
        self, doc_id: str, markdown_path: Path, images_dir: Path | None, backend: str, source_name: str
    ) -> None:
        self._doc_meta[doc_id] = {
            "doc_id": doc_id,
            "markdown_path": str(markdown_path),
            "images_dir": str(images_dir) if images_dir else "",
            "backend": backend,
            "source_name": source_name,
        }

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        return self._doc_meta.get(doc_id)

    def list_documents(self) -> list[dict[str, Any]]:
        return sorted(self._doc_meta.values(), key=lambda d: d["doc_id"])

    # ------------------------------------------------------------------
    async def _progress_hook(self, task: Task, event: str, data: dict[str, Any]) -> None:
        entry = {"event": event, "data": data}
        task.events.append(entry)
        logger.info("task %s: %s %s", task.task_id, event, data)

    async def _run(self, task: Task, markdown_text: str, images_dir: Path | None) -> None:
        task.status = "running"
        try:
            result: FastPipelineResult = await run_fast_pipeline(
                markdown_text,
                images_dir=images_dir,
                progress=lambda e, d, _t=task: self._progress_hook(_t, e, d),
            )
            task.result = {
                "success": result.success,
                "pdf_path": str(result.pdf_path) if result.pdf_path else None,
                "work_dir": str(result.work_dir),
                "chapters": result.chapter_count,
                "revisions": result.revision,
                "compile_summary": result.compile_summary,
            }
            task.status = "success" if result.success else "failed"
            if not result.success:
                task.error = result.compile_summary[:500]
        except Exception as exc:  # noqa: BLE001
            logger.exception("task %s crashed", task.task_id)
            task.status = "failed"
            task.error = str(exc)

    def start_generate(self, doc_id: str, instructions: str | None = None) -> str:
        meta = self._doc_meta.get(doc_id)
        if meta is None:
            raise KeyError(f"unknown doc_id: {doc_id}")
        task = Task(task_id=uuid.uuid4().hex[:12])
        self._tasks[task.task_id] = task

        markdown_text = Path(meta["markdown_path"]).read_text(encoding="utf-8")
        images_dir = Path(meta["images_dir"]) if meta["images_dir"] else None
        asyncio.get_running_loop().create_task(self._run(task, markdown_text, images_dir))
        return task.task_id

    def get(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)


task_manager = TaskManager()
