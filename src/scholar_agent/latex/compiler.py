"""XeLaTeX compilation + forensic log parsing.

``parse_latex_log`` turns a raw TeX log into structured diagnostics (fatal
errors with file/line context, overfull warnings, ghost-pointer detection).
Those structured errors - not a raw log tail - are what feeds the Reflexion
repair prompt, which is measurably sharper than the thesis prototype's
"last 1500 characters" heuristic.
"""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings, get_settings

logger = logging.getLogger(__name__)

_FATAL_RE = re.compile(r"^! (?:LaTeX|Package|Module|pdf)?\s*(.*?)$", re.MULTILINE)
_FILE_NOT_FOUND_RE = re.compile(r"! LaTeX Error: File `(.*?)' not found")
_LINE_NO_RE = re.compile(r"^l\.(\d+)", re.MULTILINE)
_OVERFULL_RE = re.compile(r"Overfull \\[hv]box \(([\d.]+)pt too wide\)")
_FIGURE_WITH_IMAGE_RE = re.compile(
    r"\\begin\{figure\}(?:\[[^\]]*\])?(?:(?!\\end\{figure\}).)*?"
    r"\\includegraphics(?:\[[^\]]*\])?\{images/(?P<img>[^}]+)\}"
    r"(?:(?!\\end\{figure\}).)*?\\end\{figure\}",
    re.DOTALL,
)
_BARE_INCLUDE_RE = re.compile(
    r"^[ \t]*\\includegraphics(?:\[[^\]]*\])?\{images/([^}]+)\}[ \t]*$", re.MULTILINE
)


@dataclass
class LatexError:
    category: str  # fatal | file_not_found | overfull
    message: str
    line: int | None = None
    file: str | None = None


@dataclass
class CompileResult:
    success: bool
    returncode: int
    pdf_path: Path | None = None
    log_text: str = ""
    errors: list[LatexError] = field(default_factory=list)

    def summarize(self, max_chars: int = 2000) -> str:
        if self.success:
            return "Compilation succeeded."
        parts = ["Compilation FAILED. Structured diagnostics:"]
        for e in self.errors[:10]:
            loc = f" ({e.file}, line {e.line})" if (e.file or e.line) else ""
            parts.append(f"- [{e.category}]{loc} {e.message}")
        if not self.errors:
            parts.append("(no structured errors extracted; raw log tail follows)")
            parts.append(self.log_text[-max_chars:])
        return "\n".join(parts)


def parse_latex_log(log_text: str) -> list[LatexError]:
    """Extract structured diagnostics from a TeX engine log."""
    errors: list[LatexError] = []

    for match in _FILE_NOT_FOUND_RE.finditer(log_text):
        errors.append(
            LatexError(
                category="file_not_found",
                message=f"File `{match.group(1)}' not found - likely a ghost image pointer "
                f"or a missing asset; remove the reference or fix the path.",
                file=match.group(1),
            )
        )

    seen_fatal: set[str] = set()
    for match in _FATAL_RE.finditer(log_text):
        msg = match.group(1).strip()
        if not msg or msg.startswith("LaTeX Error: File"):
            continue  # already captured above
        if msg in seen_fatal:
            continue
        seen_fatal.add(msg)
        # line context: first "l.NNN" after this match
        rest = log_text[match.end() :]
        line_match = _LINE_NO_RE.search(rest[:2000])
        errors.append(
            LatexError(
                category="fatal",
                message=msg,
                line=int(line_match.group(1)) if line_match else None,
            )
        )

    for match in _OVERFULL_RE.finditer(log_text):
        errors.append(
            LatexError(category="overfull", message=f"Overfull box ({match.group(1)}pt too wide)")
        )

    return errors


def remove_dangling_graphics(work_dir: Path | str) -> int:
    """Delete figure environments / includes referencing non-existent images.

    Deterministic, LLM-free repair for ghost image pointers - the class of
    errors the dual-view filter can miss (e.g. hand-written figures). Returns
    the number of tex files touched.
    """
    work_dir = Path(work_dir)
    images_dir = work_dir / "images"
    existing = {p.name for p in images_dir.glob("*.*")} if images_dir.is_dir() else set()
    touched = 0
    for tex in work_dir.glob("*.tex"):
        text = tex.read_text(encoding="utf-8")
        original = text

        def _drop_figure(match: re.Match) -> str:
            return "" if match.group("img").strip() not in existing else match.group(0)

        text = _FIGURE_WITH_IMAGE_RE.sub(_drop_figure, text)

        def _drop_bare(match: re.Match) -> str:
            return "" if match.group(1).strip() not in existing else match.group(0)

        text = _BARE_INCLUDE_RE.sub(_drop_bare, text)

        if text != original:
            tex.write_text(text, encoding="utf-8")
            touched += 1
    return touched


_CITATION_CMD_RE = re.compile(r"\\cite\w*\s*(?:\[[^\]]*\]){0,2}\{[^}]*\}")


def remove_unresolved_citations(work_dir: Path | str) -> int:
    """Strip ``\\cite``-family commands when no bibliography is present.

    Drafters trained on academic corpora love to emit ``\\citep{key}`` even
    though the generated document has no ``.bib`` - an always-fatal, fully
    mechanical error. Same deterministic-purge philosophy as
    ``remove_dangling_graphics``. Returns the number of tex files touched.
    """
    work_dir = Path(work_dir)
    touched = 0
    has_bib = any(work_dir.glob("*.bib"))
    if has_bib:
        return 0
    for tex in work_dir.glob("*.tex"):
        text = tex.read_text(encoding="utf-8")
        cleaned = _CITATION_CMD_RE.sub("", text)
        if cleaned != text:
            tex.write_text(cleaned, encoding="utf-8")
            touched += 1
    return touched


async def compile_latex(
    work_dir: Path | str,
    main_tex: str = "main.tex",
    settings: Settings | None = None,
) -> CompileResult:
    """Run the engine twice (refs/citations), then parse the log."""
    s = settings or get_settings()
    work_dir = Path(work_dir)
    engine = s.latex_engine
    cmd = [engine, "-interaction=nonstopmode", "-halt-on-error", main_tex]

    def _run() -> subprocess.CompletedProcess:
        subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True, timeout=s.compile_timeout)
        return subprocess.run(
            cmd, cwd=work_dir, capture_output=True, text=True, timeout=s.compile_timeout
        )

    try:
        result = await asyncio.to_thread(_run)
    except FileNotFoundError:
        return CompileResult(
            success=False,
            returncode=-1,
            log_text=f"LaTeX engine '{engine}' not found on PATH. Install MiKTeX/TeX Live.",
            errors=[LatexError(category="fatal", message=f"engine {engine!r} missing")],
        )
    except subprocess.TimeoutExpired:
        return CompileResult(
            success=False,
            returncode=-2,
            log_text="Compilation timed out.",
            errors=[LatexError(category="fatal", message="compilation timeout")],
        )

    log_path = work_dir / Path(main_tex).with_suffix(".log").name
    log_text = ""
    if result.stdout:
        log_text = result.stdout
    if log_path.exists():
        try:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass

    pdf_path = work_dir / Path(main_tex).with_suffix(".pdf").name
    success = result.returncode == 0 and pdf_path.exists()
    return CompileResult(
        success=success,
        returncode=result.returncode,
        pdf_path=pdf_path if pdf_path.exists() else None,
        log_text=log_text,
        errors=[] if success else parse_latex_log(log_text),
    )
