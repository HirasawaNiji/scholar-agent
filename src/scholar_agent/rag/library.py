"""Persistent multi-document paper library (Chroma + bge embeddings).

Each chunk carries ``doc_id`` / ``source`` / ``chunk_index`` metadata so every
cited passage can be traced back to its paper - the substrate of the citation
tracing protocol.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from ..config import Settings, get_settings
from .splitter import split_markdown

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    doc_id: str
    chunk_id: str
    source_name: str
    text: str

    def as_context_block(self) -> str:
        return f"[C:{self.chunk_id}] (source: {self.source_name})\n{self.text}"


@lru_cache
def _load_embeddings(model_name: str, device: str):
    """Lazy singleton - the first call downloads/loads the bge model."""
    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info("loading embedding model %s on %s ...", model_name, device)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


class Library:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._embeddings = _load_embeddings(self.settings.embedding_model, self.settings.embedding_device)
        self._store = Chroma(
            collection_name="scholar_library",
            embedding_function=self._embeddings,
            persist_directory=str(self.settings.chroma_dir),
        )
        self._corpus_docs: list[Document] | None = None  # BM25 corpus cache

    # ------------------------------------------------------------------
    def add_markdown(self, markdown_path: Path | str, doc_id: str, source_name: str) -> int:
        """Chunk one Markdown file and index it. Returns the chunk count."""
        text = Path(markdown_path).read_text(encoding="utf-8")
        chunks = split_markdown(text, self.settings)
        for i, doc in enumerate(chunks):
            doc.metadata = {
                "doc_id": doc_id,
                "source": source_name,
                "chunk_index": i,
                "chunk_id": f"{doc_id}-{i:04d}",
            }
        ids = [d.metadata["chunk_id"] for d in chunks]
        # delete-then-add = idempotent upsert (deleting absent ids is a no-op)
        self._store.delete(ids=ids)
        self._store.add_documents(chunks, ids=ids)
        self._corpus_docs = None  # invalidate BM25 corpus
        logger.info("indexed %d chunks for doc %s (%s)", len(chunks), doc_id, source_name)
        return len(chunks)

    def _load_corpus(self) -> list[Document]:
        """Fetch the full corpus once for the BM25 half of hybrid retrieval."""
        got = self._store.get(limit=100_000)
        return [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(got["documents"], got["metadatas"], strict=False)
        ]

    def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        k = k or self.settings.retrieval_k
        if not self._store.get()["ids"]:
            return []
        from .retriever import build_retriever

        if self._corpus_docs is None:
            self._corpus_docs = self._load_corpus()
        retriever = build_retriever(
            self._store,
            strategy=self.settings.retriever_strategy,
            corpus_docs=self._corpus_docs,
            settings=self.settings,
        )
        docs = retriever.invoke(query)
        seen: set[str] = set()
        results: list[RetrievedChunk] = []
        for d in docs:
            cid = d.metadata.get("chunk_id", str(uuid.uuid4()))
            if cid in seen:
                continue
            seen.add(cid)
            results.append(
                RetrievedChunk(
                    doc_id=d.metadata.get("doc_id", "unknown"),
                    chunk_id=cid,
                    source_name=d.metadata.get("source", "unknown"),
                    text=d.page_content,
                )
            )
            if len(results) >= k:
                break
        return results

    def get_chunk(self, chunk_id: str) -> RetrievedChunk | None:
        got = self._store.get(ids=[chunk_id])
        if not got["ids"]:
            return None
        return RetrievedChunk(
            doc_id=got["metadatas"][0].get("doc_id", "unknown"),
            chunk_id=chunk_id,
            source_name=got["metadatas"][0].get("source", "unknown"),
            text=got["documents"][0],
        )

    def list_documents(self) -> list[dict]:
        metas = self._store.get(limit=100000)["metadatas"]
        by_doc: dict[str, dict] = {}
        for m in metas:
            entry = by_doc.setdefault(
                m["doc_id"], {"doc_id": m["doc_id"], "source": m["source"], "chunks": 0}
            )
            entry["chunks"] += 1
        return sorted(by_doc.values(), key=lambda e: e["doc_id"])


# ------------------------------------------------------------------
_library: Library | None = None


def get_library() -> Library:
    global _library
    if _library is None:
        _library = Library()
    return _library


def reset_library() -> None:
    global _library
    _library = None
