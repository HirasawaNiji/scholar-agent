"""The copilot's toolbelt: eight tools spanning retrieval, writing, compilation.

Design principles:
- Mechanics live in tools, judgment lives in the orchestrating LLM (ReAct):
  ``compile_document`` performs only deterministic repairs (citation
  rendering, image staging, ghost-pointer purge) and RETURNS structured
  diagnostics so the LLM decides how to fix the source.
- The citation registry is the single source of provenance:
  ``search_library`` PRE-REGISTERS every context block it hands out, so a
  marker the drafter emits is either traceable or clearly a violation.
- Every write goes through the .tex.src/.tex pair: the raw file keeps
  ``[C:...]`` markers (for review and diffing), the rendered file is
  compile-ready (markers become footnotes, unregistered ones are dropped).
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from langchain_core.tools import BaseTool, tool

from ..config import get_settings
from ..latex import compile_latex, remove_dangling_graphics, remove_unresolved_citations
from ..llm.client import LLMClient, get_llm_client
from ..parsing import parse_document
from ..pipeline.prompts import DRAFTER_SYSTEM, EDIT_SECTION_SYSTEM
from ..rag import get_library
from ..rag.library import Library, RetrievedChunk
from .reviewer import verify_document
from .state import MARKER_RE, Citation, DocumentState, Section, render_citations

logger = logging.getLogger(__name__)

_MAIN_TEX_HEAD = r"""\documentclass{article}
\usepackage[UTF8]{ctex}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx}
\usepackage[export]{adjustbox}
\usepackage{subcaption}
\usepackage{float}
\usepackage{geometry}
\usepackage{booktabs}
\usepackage{array,multirow}
\usepackage[colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue]{hyperref}
\geometry{a4paper,margin=1in}
\newtheorem{theorem}{Theorem}
\newtheorem{lemma}[theorem]{Lemma}
\newtheorem{corollary}[theorem]{Corollary}
\newtheorem{proposition}[theorem]{Proposition}
\theoremstyle{definition}
\newtheorem{definition}[theorem]{Definition}
\newtheorem{assumption}[theorem]{Assumption}
\theoremstyle{remark}
\newtheorem{remark}[theorem]{Remark}
\begin{document}
\maketitle
"""

_MAIN_TEX_TAIL = "\n\\end{document}\n"

_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_ARXIV_ID_RE = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)$", re.IGNORECASE)


@dataclass
class CopilotContext:
    """Everything the tools share: LLM, library, document state, SSE pipe."""

    llm: LLMClient
    library: Library
    doc_state: DocumentState
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    images_dirs: dict[str, Path] = field(default_factory=dict)  # doc_id -> images dir

    async def emit(self, event: str, data: dict) -> None:
        payload = {k: str(v)[:400] for k, v in data.items()}
        await self.events.put({"type": event, **payload})


def make_context(
    session_id: str,
    work_dir: Path | str,
    llm: LLMClient | None = None,
    library: Library | None = None,
) -> CopilotContext:
    """Convenience factory used by the session manager."""
    return CopilotContext(
        llm=llm or get_llm_client(),
        library=library or get_library(),
        doc_state=DocumentState(session_id=session_id, work_dir=str(work_dir)),
    )


def _strip_fences(text: str) -> str:
    return _FENCE_RE.sub("", text.strip())


def _find_section(ctx: CopilotContext, section_id: str) -> Section | None:
    for sec in ctx.doc_state.sections:
        if sec.id == section_id:
            return sec
    return None


async def _search_and_register(ctx: CopilotContext, query: str, k: int) -> tuple[str, list[RetrievedChunk]]:
    """Retrieve, pre-register citations, return labelled context blocks."""
    chunks = await asyncio.to_thread(ctx.library.search, query, k)
    blocks: list[str] = []
    for chunk in chunks:
        if chunk.chunk_id not in ctx.doc_state.citation_registry:
            ctx.doc_state.register_citation(
                chunk.chunk_id,
                Citation(
                    marker=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    source_name=chunk.source_name,
                    source_text=chunk.text,
                ),
            )
        blocks.append(chunk.as_context_block())
    return "\n\n".join(blocks), chunks


def _write_section_files(ctx: CopilotContext, sec: Section, raw_tex: str) -> list[str]:
    """Write the .tex.src/.tex pair; return unregistered markers found in raw."""
    work = ctx.doc_state.work_path()
    (work / (sec.tex_filename + ".src")).write_text(raw_tex, encoding="utf-8")
    (work / sec.tex_filename).write_text(render_citations(raw_tex, ctx.doc_state.citation_registry), encoding="utf-8")
    return [m for m in MARKER_RE.findall(raw_tex) if m not in ctx.doc_state.citation_registry]


def _diff_summary(old: str, new: str) -> str:
    old_markers, new_markers = set(MARKER_RE.findall(old)), set(MARKER_RE.findall(new))
    return (
        f"lines {len(old.splitlines())} -> {len(new.splitlines())}, "
        f"chars {len(old)} -> {len(new)}, "
        f"citations kept {len(old_markers & new_markers)}, "
        f"added {sorted(new_markers - old_markers)}, removed {sorted(old_markers - new_markers)}"
    )


def build_tools(ctx: CopilotContext) -> list[BaseTool]:
    """Closure factory: tools bound to one session's context."""

    @tool
    async def search_library(query: str, k: int = 3) -> str:
        """Search the local paper library (Chroma, hybrid/MMR retrieval).

        Returns context blocks labelled [C:docid-chunkid]; quote these markers
        after any fact you later state. Every block is pre-registered, so the
        markers are guaranteed traceable.
        """
        context, chunks = await _search_and_register(ctx, query, k)
        if not chunks:
            return "(library is empty - onboard a paper first with parse_paper)"
        await ctx.emit("retrieval", {"query": query, "hits": len(chunks)})
        return context + "\n\n(context blocks end; cite them as [C:docid-chunkid])"

    @tool
    async def search_arxiv(query: str, max_results: int = 5) -> str:
        """Search arXiv for papers (titles, authors, abstracts, pdf links).

        Use parse_paper with a pdf link (or bare arXiv id) to onboard a hit.
        """
        params = {"search_query": f"all:{query}", "start": 0, "max_results": max_results}
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
            resp = await client.get("http://export.arxiv.org/api/query", params=params)
        resp.raise_for_status()

        ns = {"a": "http://www.w3.org/2005/Atom"}
        entries = ET.fromstring(resp.text).findall("a:entry", ns)
        if not entries:
            return f"no arXiv results for {query!r}"
        lines = []
        for e in entries:
            title = " ".join((e.findtext("a:title", "", ns) or "").split())
            authors = [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)]
            summary = " ".join((e.findtext("a:summary", "", ns) or "").split())[:300]
            link = e.findtext("a:id", "", ns)
            lines.append(f"- {title}\n  authors: {', '.join(filter(None, authors))}\n  {link}\n  {summary}...")
        await ctx.emit("arxiv", {"query": query, "hits": len(entries)})
        return "\n".join(lines)

    @tool
    async def parse_paper(path_or_url: str) -> str:
        """Parse a PDF into the persistent library and return its doc_id.

        Accepts a local path, an http(s) URL, or a bare arXiv id like
        '2401.12345'. Parsing runs MinerU when available (pypdf fallback).
        """
        settings = get_settings()
        source = path_or_url.strip()

        arxiv_match = _ARXIV_ID_RE.match(source)
        if arxiv_match:
            source = f"https://arxiv.org/pdf/{arxiv_match.group(1)}.pdf"

        if source.startswith(("http://", "https://")):
            doc_id = uuid.uuid4().hex[:12]
            dest = settings.uploads_dir / f"{doc_id}.pdf"
            settings.uploads_dir.mkdir(parents=True, exist_ok=True)
            async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
                async with client.stream("GET", source) as resp:
                    resp.raise_for_status()
                    with dest.open("wb") as fh:
                        async for block in resp.aiter_bytes(65536):
                            fh.write(block)
            pdf_path: Path = dest
        else:
            pdf_path = Path(source)
            if not pdf_path.exists():
                return f"file not found: {source}"

        doc_id = uuid.uuid4().hex[:12]

        def _progress(fraction: float, message: str) -> None:
            ctx.events.put_nowait({"type": "parse", "fraction": round(fraction, 2), "detail": message[:400]})

        parsed = await parse_document(pdf_path, doc_id, progress_callback=_progress)
        chunks = await asyncio.to_thread(ctx.library.add_markdown, parsed.markdown_path, doc_id, parsed.source_name)
        if parsed.images_dir and Path(parsed.images_dir).is_dir():
            ctx.images_dirs[doc_id] = Path(parsed.images_dir)
        await ctx.emit("parsed", {"doc_id": doc_id, "source": parsed.source_name, "chunks": chunks})
        return (
            f"doc_id={doc_id} source={parsed.source_name} backend={parsed.backend} chunks={chunks}. "
            f"It is now searchable via search_library."
        )

    @tool
    async def plan_document(section_titles: list[str], document_title: str = "ScholarAgent Draft") -> str:
        """Create the document skeleton: main.tex + one chapter file per section.

        Deterministic (no LLM): you choose the outline, the tool wires the
        \input{} graph. Draft each section afterwards with draft_section.
        """
        if not section_titles:
            return "section_titles must be a non-empty list."
        ctx.doc_state.sections = [
            Section(id=f"s{i}", title=title, tex_filename=f"chapter_s{i}.tex")
            for i, title in enumerate(section_titles)
        ]
        work = ctx.doc_state.work_path()
        inputs = "\n".join(rf"\input{{chapter_s{i}}}" for i in range(len(section_titles)))
        main_tex = (
            _MAIN_TEX_HEAD
            + f"\\title{{{document_title}}}\n\\date{{}}\n"
            + inputs
            + _MAIN_TEX_TAIL
        )
        (work / "main.tex").write_text(main_tex, encoding="utf-8")
        await ctx.emit("plan", {"sections": len(section_titles)})
        return ctx.doc_state.outline_summary()

    @tool
    async def draft_section(section_id: str, instructions: str) -> str:
        """Draft one section of the planned document.

        Retrieves evidence for (section title + instructions), then the drafter
        writes LaTeX citing [C:docid-chunkid] markers. Files written:
        chapter_sN.tex.src (raw, markers kept) and chapter_sN.tex (rendered).
        """
        sec = _find_section(ctx, section_id)
        if sec is None:
            return f"unknown section_id {section_id!r}. Current outline:\n{ctx.doc_state.outline_summary()}"

        settings = get_settings()
        context, chunks = await _search_and_register(
            ctx, f"{sec.title}. {instructions}", settings.retrieval_k * 2
        )
        user = (
            f"Write section '{sec.title}' of the document.\n"
            f"Author instructions: {instructions}\n\n"
            + (f"Evidence blocks:\n{context}" if chunks else "(library empty - write only from general knowledge and say so)")
        )
        raw = _strip_fences(await ctx.llm.chat(
            [{"role": "system", "content": DRAFTER_SYSTEM}, {"role": "user", "content": user}]
        ))
        unknown = _write_section_files(ctx, sec, raw)
        sec.status = "drafted"
        await ctx.emit("draft", {"section": sec.id, "title": sec.title, "chars": len(raw)})
        note = (
            f" WARNING: {len(unknown)} UNREGISTERED markers {unknown} - they violate "
            "the citation protocol and will be dropped at compile; rewrite them."
            if unknown
            else ""
        )
        return (
            f"drafted {sec.id} '{sec.title}' ({len(raw)} chars, "
            f"{len(MARKER_RE.findall(raw))} citations from {len(chunks)} blocks).{note}"
        )

    @tool
    async def edit_section(section_id: str, instructions: str) -> str:
        """Revise a drafted section per instructions; returns a diff summary.

        Fresh evidence blocks are retrieved and injected so new claims can be
        cited; existing [C:...] markers for unchanged facts must be preserved.
        """
        sec = _find_section(ctx, section_id)
        if sec is None:
            return f"unknown section_id {section_id!r}. Current outline:\n{ctx.doc_state.outline_summary()}"
        src_path = ctx.doc_state.src_path(sec.id)
        if src_path is None or not src_path.exists():
            return f"section {sec.id} has no draft yet - call draft_section first."

        old = src_path.read_text(encoding="utf-8")
        settings = get_settings()
        context, chunks = await _search_and_register(ctx, instructions, settings.retrieval_k)
        user = (
            f"Current source of section '{sec.title}':\n```latex\n{old}\n```\n\n"
            f"Revision instructions: {instructions}\n\n"
            + (f"Fresh evidence blocks:\n{context}" if chunks else "(no fresh evidence)")
        )
        new = _strip_fences(await ctx.llm.chat(
            [{"role": "system", "content": EDIT_SECTION_SYSTEM}, {"role": "user", "content": user}]
        ))
        unknown = _write_section_files(ctx, sec, new)
        sec.status = "revised"
        ctx.doc_state.revision += 1
        await ctx.emit("edit", {"section": sec.id, "title": sec.title})
        summary = _diff_summary(old, new)
        note = f" WARNING: unregistered markers {unknown}." if unknown else ""
        return f"revised {sec.id} '{sec.title}': {summary}.{note}"

    @tool
    async def compile_document() -> str:
        """Compile main.tex (XeLaTeX, two passes) into main.pdf.

        Performs deterministic staging first: renders [C:...] markers to
        footnotes, stages referenced images, purges ghost pointers. If
        compilation still fails you get STRUCTURED diagnostics - reason about
        them and fix the source (typically edit_section), then recompile.
        """
        state = ctx.doc_state
        work = state.work_path()
        if not (work / "main.tex").exists():
            return "no main.tex - call plan_document first."

        for sec in state.sections:
            src = state.src_path(sec.id)
            if src and src.exists():
                rendered = render_citations(src.read_text(encoding="utf-8"), state.citation_registry)
                (work / sec.tex_filename).write_text(rendered, encoding="utf-8")

        staged = 0
        images_dst = work / "images"
        for images_dir in ctx.images_dirs.values():
            for img in Path(images_dir).glob("*.*"):
                images_dst.mkdir(exist_ok=True)
                target = images_dst / img.name
                if not target.exists():
                    shutil.copy2(img, target)
                    staged += 1

        remove_dangling_graphics(work)
        remove_unresolved_citations(work)
        result = await compile_latex(work, "main.tex")
        if not result.success:
            remove_dangling_graphics(work)  # deterministic retry once
            remove_unresolved_citations(work)
            result = await compile_latex(work, "main.tex")

        state.compile_summary = result.summarize()
        await ctx.emit(
            "compile",
            {"success": result.success, "images_staged": staged, "pdf": str(result.pdf_path or "")},
        )
        return result.summarize()

    @tool
    async def verify_citations(section_id: str | None = None) -> str:
        """Audit faithfulness: every [C:...] claim vs its source chunk.

        A strict judge (temperature 0) labels each claim supported/partial/
        unsupported; unsupported claims should be rewritten via edit_section
        (or the sentence removed) before compiling.
        """
        state = ctx.doc_state
        findings, report = await verify_document(state, ctx.llm, section_id)
        for f in findings:
            cite = state.citation_registry.get(f.marker)
            if cite is not None and f.claim[:200] not in cite.claims:
                cite.claims.append(f.claim[:200])
        await ctx.emit("faithfulness", {"section": section_id or "all", "findings": len(findings)})
        return report

    tools = [
        search_library,
        search_arxiv,
        parse_paper,
        plan_document,
        draft_section,
        edit_section,
        compile_document,
        verify_citations,
    ]
    return tools


__all__ = ["CopilotContext", "build_tools", "make_context"]
