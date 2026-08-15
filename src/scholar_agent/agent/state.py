"""DocumentState: the session-scoped spine of the copilot.

It binds together three views of the artifact being written:
- the chapter tree (sections and their .tex files),
- the citation registry (marker -> source chunk provenance),
- compile telemetry (revision count, last diagnostics).

All mutation goes through the agent tools, so the state doubles as an audit
log of what the copilot actually did.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

MARKER_RE = re.compile(r"\[C:([A-Za-z0-9\-_]+)\]")


class Citation(BaseModel):
    marker: str  # e.g. "C:<doc_id>-0007" (without brackets)
    doc_id: str
    chunk_id: str
    source_name: str
    source_text: str
    claims: list[str] = Field(default_factory=list)  # sentences citing this marker


class Section(BaseModel):
    id: str  # "s0", "s1", ...
    title: str
    tex_filename: str  # relative to the session work_dir, e.g. "chapter_s0.tex"
    status: Literal["planned", "drafted", "revised"] = "planned"


class DocumentState(BaseModel):
    session_id: str
    work_dir: str
    sections: list[Section] = Field(default_factory=list)
    revision: int = 0
    compile_summary: str = ""
    citation_registry: dict[str, Citation] = Field(default_factory=dict)  # marker -> Citation

    # ------------------------------------------------------------------
    def work_path(self) -> Path:
        path = Path(self.work_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def section_path(self, section_id: str) -> Path | None:
        for sec in self.sections:
            if sec.id == section_id:
                return self.work_path() / sec.tex_filename
        return None

    def src_path(self, section_id: str) -> Path | None:
        """Raw source file (keeps ``[C:...]`` markers) backing a section."""
        for sec in self.sections:
            if sec.id == section_id:
                return self.work_path() / (sec.tex_filename + ".src")
        return None

    def pdf_path(self) -> Path | None:
        candidate = self.work_path() / "main.pdf"
        return candidate if candidate.exists() else None

    # ------------------------------------------------------------------
    def register_citation(self, marker: str, citation: Citation) -> None:
        self.citation_registry[marker] = citation

    def markers_in_text(self, text: str) -> list[str]:
        return MARKER_RE.findall(text)

    def outline_summary(self) -> str:
        if not self.sections:
            return "(no document planned yet)"
        lines = []
        for sec in self.sections:
            lines.append(f"- {sec.id} '{sec.title}' [{sec.status}] -> {sec.tex_filename}")
        lines.append(f"revision={self.revision}, citations={len(self.citation_registry)}")
        if self.compile_summary:
            lines.append(f"last compile: {self.compile_summary.splitlines()[0]}")
        return "\n".join(lines)


def render_citations(tex_text: str, registry: dict[str, Citation]) -> str:
    """Turn raw ``[C:...]`` markers into visible footnotes for compilation."""

    def _replace(match: re.Match) -> str:
        marker = match.group(1)
        cite = registry.get(marker)
        if cite is None:
            return ""  # unregistered marker: drop rather than leak protocol junk
        return (
            r"\footnote{Source: "
            + _escape(cite.source_name)
            + ", excerpt~"
            + _escape(cite.chunk_id.split("-")[-1])
            + "}"
        )

    return MARKER_RE.sub(_replace, tex_text)


def _escape(text: str) -> str:
    return text.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace(
        "_", r"\_"
    ).replace("#", r"\#").replace("{", r"\{").replace("}", r"\}").replace("~", r"\textasciitilde{}")
