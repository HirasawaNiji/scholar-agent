"""Quick-mode pipeline: the thesis Map-Reduce + Reflexion flow, modernized.

Graph: planner -> drafter (concurrent Map over chapters) -> compiler
        -> (fixer -> compiler)* -> END

Upgrades over the thesis prototype:
- chapters are drafted concurrently via ``asyncio.gather`` (was: serial loop);
- compile failures first go through a deterministic ghost-pointer purge, then
  a structured-diagnostics LLM repair (was: raw log tail);
- every stage reports progress through an async hook for SSE streaming.

This module intentionally carries NO citation protocol - it reproduces the
thesis pipeline so ``benchmark/reflexion_bench.py`` measures apples to apples.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

from ..config import Settings, get_settings
from ..latex.compiler import (
    CompileResult,
    compile_latex,
    remove_dangling_graphics,
    remove_unresolved_citations,
)
from ..llm.client import LLMClient, get_llm_client
from .chaptering import Chapter, split_markdown_into_chapters
from .filters import DualViewFilter
from .prompts import PLANNER_SYSTEM, QUICK_DRAFTER_SYSTEM, QUICK_MODE_TASK, REFLEXION_FIX_SYSTEM

logger = logging.getLogger(__name__)

ProgressHook = Callable[[str, dict[str, Any]], Awaitable[None]]

_CODE_FENCE_RE = re.compile(r"```[a-zA-Z]*\n|```")
_FILE_BLOCK_RE = re.compile(r"<<<FILE:\s*(.+?)\s*>>>\n(.*?)(?=<<<FILE:|\Z)", re.DOTALL)
_BEGIN_RE = re.compile(r"\\begin\{(\w+)\}")
_END_RE = re.compile(r"\\end\{(\w+)\}")
# "(chapter_2.tex" / "(./main.tex" context markers TeX prints while reading a file
_ERROR_FILE_RE = re.compile(r"\((?:\./)?([\w.-]+\.tex)")


def _envs_balanced(text: str) -> bool:
    """Cheap truncation detector: mismatched \\begin/\\end counts mean the
    LLM output was cut off and must not be written to disk."""
    return Counter(_BEGIN_RE.findall(text)) == Counter(_END_RE.findall(text))


def _suspect_files(log_text: str, tex_names: set[str]) -> set[str]:
    """Attribute log errors to files via TeX's '(file.tex' context stack."""
    suspects = set()
    for line in log_text.splitlines():
        if not (line.startswith("!") or "l." in line):
            continue
        for name in _ERROR_FILE_RE.findall(line):
            if name in tex_names:
                suspects.add(name)
    return suspects


class FastPipelineState(TypedDict, total=False):
    work_dir: str
    chapters: list[dict]
    revision: int
    compile_success: bool
    compile_summary: str
    pdf_path: str


@dataclass
class FastPipelineResult:
    success: bool
    pdf_path: Path | None
    work_dir: Path
    revision: int
    chapter_count: int
    compile_summary: str


class FastPipeline:
    """LangGraph-driven fast mode (one paper in -> one typeset PDF out)."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        settings: Settings | None = None,
        progress: ProgressHook | None = None,
    ):
        self.llm = llm or get_llm_client()
        self.settings = settings or get_settings()
        self.progress = progress
        self.last_compile: CompileResult | None = None

    async def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self.progress is not None:
            await self.progress(event, data)

    # ------------------------------------------------------------------
    async def _planner_node(self, state: FastPipelineState) -> dict:
        work_dir = Path(state["work_dir"])
        total = len(state["chapters"])
        await self._emit("stage", {"node": "planner", "chapters": total})
        inputs = "\n".join(f"\\input{{chapter_{i}}}" for i in range(total))
        raw = await self.llm.chat(
            [
                {"role": "system", "content": PLANNER_SYSTEM},
                {"role": "user", "content": f"Section structure:\n{inputs}"},
            ],
            max_tokens=2000,
        )
        (work_dir / "main.tex").write_text(_CODE_FENCE_RE.sub("", raw).strip(), encoding="utf-8")
        return {}

    async def _drafter_node(self, state: FastPipelineState) -> dict:
        work_dir = Path(state["work_dir"])
        chapters = state["chapters"]
        await self._emit("stage", {"node": "drafter", "chapters": len(chapters)})

        async def draft_one(idx: int, content: str) -> bool:
            try:
                raw = await self.llm.chat(
                    [
                        {"role": "system", "content": QUICK_DRAFTER_SYSTEM},
                        {"role": "user", "content": f"Typeset this section:\n\n{content}"},
                    ],
                )
                (work_dir / f"chapter_{idx}.tex").write_text(
                    _CODE_FENCE_RE.sub("", raw).strip() + "\n", encoding="utf-8"
                )
                return True
            except Exception as exc:  # noqa: BLE001
                logger.warning("chapter %d drafting failed: %s", idx, exc)
                return False

        outcomes = await asyncio.gather(
            *[draft_one(i, c["content"]) for i, c in enumerate(chapters)]
        )
        drafted = sum(outcomes)
        await self._emit(
            "stage", {"node": "drafter_done", "drafted": drafted, "total": len(chapters)}
        )
        return {}

    async def _compiler_node(self, state: FastPipelineState) -> dict:
        work_dir = Path(state["work_dir"])
        await self._emit("stage", {"node": "compiler", "revision": state.get("revision", 0)})
        result = await compile_latex(work_dir, settings=self.settings)
        self.last_compile = result
        return {
            "compile_success": result.success,
            "compile_summary": result.summarize(),
            "pdf_path": str(result.pdf_path) if result.pdf_path else "",
        }

    async def _fixer_node(self, state: FastPipelineState) -> dict:
        work_dir = Path(state["work_dir"])
        await self._emit("stage", {"node": "fixer", "revision": state.get("revision", 0) + 1})
        assert self.last_compile is not None

        # Pass 1: deterministic ghost-pointer purge (no LLM, no cost, no drift)
        remove_dangling_graphics(work_dir)
        remove_unresolved_citations(work_dir)

        # Pass 2: per-file LLM repair. Rewriting the whole corpus in one
        # completion overflows the output budget and truncates mid-file, so
        # we attribute errors to files from the log and repair one file per
        # call (small, bounded output). Falls back to repairing every chapter
        # when the log gives no attribution.
        try:
            files = {p.name: p.read_text(encoding="utf-8") for p in sorted(work_dir.glob("*.tex"))}
            suspects = _suspect_files(self.last_compile.log_text, set(files)) or {
                n for n in files if n.startswith("chapter_")
            }
            diagnostics = self.last_compile.summarize()
            for name in sorted(suspects):
                if name not in files:
                    continue
                raw = await self.llm.chat(
                    [
                        {"role": "system", "content": REFLEXION_FIX_SYSTEM},
                        {
                            "role": "user",
                            "content": f"Compilation diagnostics:\n{diagnostics}\n\n"
                            f"File to fix ({name}):\n{files[name]}",
                        },
                    ],
                )
                clean = _CODE_FENCE_RE.sub("", raw)
                # Drop <<<FILE:>>> wrappers if the model echoed them back.
                blocks = _FILE_BLOCK_RE.findall(clean)
                content = blocks[0][1] if blocks else clean
                content = content.strip() + "\n"
                if not _envs_balanced(content):
                    logger.warning("fixer output for %s looks truncated; keeping old version", name)
                    continue
                (work_dir / name).write_text(content, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logger.warning("reflexion fix round failed: %s", exc)
        return {"revision": state.get("revision", 0) + 1}

    # ------------------------------------------------------------------
    @staticmethod
    def _route_after_compile(state: FastPipelineState) -> str:
        if state.get("compile_success"):
            return END
        if state.get("revision", 0) >= get_settings().max_compile_revisions:
            return END
        return "fixer"

    def build_graph(self):
        builder = StateGraph(FastPipelineState)
        builder.add_node("planner", self._planner_node)
        builder.add_node("drafter", self._drafter_node)
        builder.add_node("compiler", self._compiler_node)
        builder.add_node("fixer", self._fixer_node)
        builder.set_entry_point("planner")
        builder.add_edge("planner", "drafter")
        builder.add_edge("drafter", "compiler")
        builder.add_conditional_edges("compiler", self._route_after_compile, {"fixer": "fixer", END: END})
        builder.add_edge("fixer", "compiler")
        return builder.compile()

    # ------------------------------------------------------------------
    async def run(
        self,
        markdown_text: str,
        images_dir: Path | str | None = None,
        work_dir: Path | str | None = None,
        task_description: str = QUICK_MODE_TASK,
    ) -> FastPipelineResult:
        settings = self.settings
        work_dir = Path(work_dir) if work_dir else settings.workspace_dir / f"quick-{uuid.uuid4().hex[:8]}"
        work_dir.mkdir(parents=True, exist_ok=True)

        if images_dir is not None and Path(images_dir).is_dir():
            shutil.copytree(images_dir, work_dir / "images", dirs_exist_ok=True)

        # Dual-view noise filter, then physical chapter split (Map)
        filt = DualViewFilter(settings=settings)
        images_path = work_dir / "images" if (work_dir / "images").is_dir() else None
        cleaned, removed = filt.clean(markdown_text, images_path)
        chapters: list[Chapter] = split_markdown_into_chapters(cleaned)
        await self._emit("prepared", {"chapters": len(chapters), "noise_removed": len(removed)})

        graph = self.build_graph()
        final_state: FastPipelineState = await graph.ainvoke(
            {
                "work_dir": str(work_dir),
                "chapters": [{"title": c.title, "content": c.content} for c in chapters],
                "revision": 0,
                "compile_success": False,
            }
        )

        pdf_path = Path(final_state.get("pdf_path", "")) if final_state.get("pdf_path") else None
        return FastPipelineResult(
            success=bool(final_state.get("compile_success")),
            pdf_path=pdf_path if (pdf_path and pdf_path.exists()) else None,
            work_dir=work_dir,
            revision=final_state.get("revision", 0),
            chapter_count=len(chapters),
            compile_summary=final_state.get("compile_summary", ""),
        )


async def run_fast_pipeline(
    markdown_text: str,
    images_dir: Path | str | None = None,
    work_dir: Path | str | None = None,
    progress: ProgressHook | None = None,
    llm: LLMClient | None = None,
    settings: Settings | None = None,
) -> FastPipelineResult:
    """Convenience wrapper used by the API layer and benchmarks."""
    pipeline = FastPipeline(llm=llm, settings=settings, progress=progress)
    return await pipeline.run(markdown_text, images_dir=images_dir, work_dir=work_dir)
