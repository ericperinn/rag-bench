"""Dense retrieval: sentence-transformers embeddings + exact cosine search.

The corpus is small (a few thousand chunks), so exact search over a numpy matrix is fast
and keeps approximate-nearest-neighbour error out of the comparison. Embeddings are
cached on disk per (chunking, model) because they are the slow part on CPU.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document as LCDocument
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import ConfigDict

from rag_bench.config import EmbeddingSpec


class Embedder:
    """Wraps a LangChain embedding model with the model's query/passage prefixes."""

    def __init__(self, spec: EmbeddingSpec, batch_size: int = 32):
        self.spec = spec
        self.model = HuggingFaceEmbeddings(
            model_name=spec.model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": batch_size},
        )

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        texts = [self.spec.passage_prefix + t for t in texts]
        return np.asarray(self.model.embed_documents(texts), dtype=np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        # embed_documents batches; embed_query would loop one by one.
        texts = [self.spec.query_prefix + t for t in texts]
        return np.asarray(self.model.embed_documents(texts), dtype=np.float32)


def fingerprint(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def cached_embeddings(path: Path, texts: list[str], compute) -> np.ndarray:
    """Load embeddings from path if they were computed for exactly these texts."""
    key = fingerprint(texts)
    file = path.with_name(f"{path.stem}-{key}.npy")
    if file.exists():
        return np.load(file)
    vectors = compute(texts)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.save(file, vectors)
    return vectors


class DenseRetriever(BaseRetriever):
    """LangChain retriever over a precomputed, L2-normalised embedding matrix."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    docs: list[LCDocument]
    matrix: np.ndarray
    embedder: Embedder
    k: int = 20
    query_vectors: dict[str, np.ndarray] = {}

    def precompute_queries(self, queries: list[str]) -> None:
        missing = [q for q in dict.fromkeys(queries) if q not in self.query_vectors]
        if missing:
            for q, v in zip(missing, self.embedder.embed_queries(missing), strict=True):
                self.query_vectors[q] = v

    def _vector(self, query: str) -> np.ndarray:
        if query not in self.query_vectors:
            self.precompute_queries([query])
        return self.query_vectors[query]

    def search(self, query: str, k: int | None = None) -> list[tuple[int, float]]:
        scores = self.matrix @ self._vector(query)
        k = min(k or self.k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[LCDocument]:
        return [self.docs[i] for i, _ in self.search(query)]
