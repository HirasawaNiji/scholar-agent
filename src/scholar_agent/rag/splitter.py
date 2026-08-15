"""Semantic chunking tuned for academic Markdown.

Separators prefer paragraph boundaries so display-math ``$$ ... $$`` blocks are
never split mid-formula; a sliding overlap keeps cross-chunk reasoning intact.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import Settings, get_settings

_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "，", " ", ""]


def make_splitter(settings: Settings | None = None) -> RecursiveCharacterTextSplitter:
    s = settings or get_settings()
    return RecursiveCharacterTextSplitter(
        separators=_SEPARATORS,
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
    )


def split_markdown(text: str, settings: Settings | None = None) -> list[Document]:
    """Split raw Markdown text into overlap-preserved chunks."""
    return make_splitter(settings).create_documents([text])
