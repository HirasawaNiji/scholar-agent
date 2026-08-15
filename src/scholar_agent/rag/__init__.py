"""RAG layer: chunking, retriever strategies and the persistent library."""

from .library import Library, RetrievedChunk, get_library, reset_library
from .retriever import STRATEGIES, build_retriever
from .splitter import make_splitter, split_markdown

__all__ = [
    "Library",
    "RetrievedChunk",
    "get_library",
    "reset_library",
    "STRATEGIES",
    "build_retriever",
    "make_splitter",
    "split_markdown",
]
