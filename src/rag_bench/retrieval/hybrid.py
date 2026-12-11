"""Hybrid retrieval: BM25 + dense fused with reciprocal rank fusion (EnsembleRetriever)."""

from __future__ import annotations

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.retrievers import BaseRetriever


def build_hybrid(
    bm25: BaseRetriever, dense: BaseRetriever, weights: tuple[float, float]
) -> EnsembleRetriever:
    return EnsembleRetriever(retrievers=[bm25, dense], weights=list(weights), id_key="chunk_id")
