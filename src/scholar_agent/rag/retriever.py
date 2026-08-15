"""Retriever strategies behind one factory (dense / mmr / hybrid).

``hybrid`` fuses BM25 lexical retrieval with dense vector retrieval through
``EnsembleRetriever`` - a classic precision/recall trade-off knob and a
frequent interview topic.
"""

from __future__ import annotations

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from ..config import Settings, get_settings

STRATEGIES = ("dense", "mmr", "hybrid")


def build_retriever(
    vectorstore,
    strategy: str | None = None,
    corpus_docs: list[Document] | None = None,
    settings: Settings | None = None,
) -> BaseRetriever:
    s = settings or get_settings()
    strategy = (strategy or s.retriever_strategy).lower()
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown retriever strategy: {strategy!r} (choose from {STRATEGIES})")

    if strategy == "dense":
        return vectorstore.as_retriever(search_kwargs={"k": s.retrieval_k})

    if strategy == "mmr":
        # fetch_k candidates -> diversity-penalized top-k (filters near-duplicate
        # chunks such as repeated reference lists)
        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": s.retrieval_k,
                "fetch_k": s.retrieval_fetch_k,
                "lambda_mult": s.retrieval_lambda_mult,
            },
        )

    # hybrid: BM25 (lexical) + dense vectors, equal weights
    if not corpus_docs:
        raise ValueError("hybrid strategy requires corpus_docs for the BM25 index")
    from langchain_community.retrievers import EnsembleRetriever

    bm25 = BM25Retriever.from_documents(corpus_docs, k=s.retrieval_k)
    dense = vectorstore.as_retriever(search_kwargs={"k": s.retrieval_k})
    return EnsembleRetriever(retrievers=[bm25, dense], weights=[0.5, 0.5])
