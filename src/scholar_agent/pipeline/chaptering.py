"""Physical chapter splitting for long Markdown (the Map of Map-Reduce).

Splits on H1/H2 headings so each chapter becomes an independent generation
unit - this is what lets the Drafter fan out with ``asyncio.gather`` and
retry chapters in isolation, instead of streaming one monolithic prompt.

When the source has no headings (e.g. the pypdf fallback backend), an
oversized single chapter would overflow the drafter's token budget and get
truncated mid-environment - so chapters above ``max_chapter_chars`` are
sub-split on blank-line boundaries as a deterministic fallback.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^#{1,2}\s+")

# Character budget per chapter; sized so one chapter stays well inside the
# drafter's output token limit even for formula-heavy text.
MAX_CHAPTER_CHARS = 12000


@dataclass
class Chapter:
    title: str
    content: str


def _subsplit(content: str, limit: int) -> list[str]:
    """Split oversized content on blank lines, packing paragraphs greedily."""
    parts: list[str] = []
    buf = ""
    for para in re.split(r"\n\s*\n", content):
        if buf and len(buf) + len(para) > limit:
            parts.append(buf)
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        parts.append(buf)
    return parts or [content]


def split_markdown_into_chapters(
    markdown_text: str, max_chapter_chars: int = MAX_CHAPTER_CHARS
) -> list[Chapter]:
    chapters: list[Chapter] = []
    current_title = "Preamble"
    current_lines: list[str] = []

    for line in markdown_text.splitlines(keepends=True):
        if _HEADING_RE.match(line):
            if current_lines:
                chapters.append(Chapter(title=current_title, content="".join(current_lines)))
            current_title = line.lstrip("#").strip() or "Untitled"
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        chapters.append(Chapter(title=current_title, content="".join(current_lines)))

    # Fallback: heading-less sources produce one giant chapter; sub-split it
    # so the drafter never sees a chapter it cannot finish in one call.
    expanded: list[Chapter] = []
    for ch in chapters:
        if len(ch.content) <= max_chapter_chars:
            expanded.append(ch)
            continue
        for i, part in enumerate(_subsplit(ch.content, max_chapter_chars)):
            expanded.append(Chapter(title=f"{ch.title} (part {i + 1})", content=part))

    logger.info("split markdown into %d chapters", len(expanded))
    return expanded


def split_markdown_file(md_path: Path | str) -> list[Chapter]:
    return split_markdown_into_chapters(Path(md_path).read_text(encoding="utf-8"))
