"""Cross-encoder re-ranking with a per-(query, chunk) score cache.

The same chunk shows up in the candidate lists of many configurations (dense, BM25 and
hybrid often agree), so scores are cached and each pair is scored once.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document as LCDocument


class CachedReranker:
    def __init__(self, model_name: str, cache_file: Path | None = None):
        self.model = HuggingFaceCrossEncoder(model_name=model_name, model_kwargs={"device": "cpu"})
        self.cache_file = cache_file
        self.scores: dict[tuple[str, str], float] = {}
        self.seconds_per_pair: list[float] = []
        if cache_file and cache_file.exists():
            self.scores = pickle.loads(cache_file.read_bytes())

    def score(self, query: str, docs: list[LCDocument]) -> list[float]:
        keys = [(query, d.metadata["chunk_id"]) for d in docs]
        todo = [(k, d) for k, d in zip(keys, docs, strict=True) if k not in self.scores]
        if todo:
            t0 = time.perf_counter()
            values = self.model.score([(query, d.page_content) for _, d in todo])
            self.seconds_per_pair.append((time.perf_counter() - t0) / len(todo))
            for (k, _), v in zip(todo, values, strict=True):
                self.scores[k] = float(v)
        return [self.scores[k] for k in keys]

    def rerank(self, query: str, docs: list[LCDocument]) -> list[LCDocument]:
        scored = sorted(zip(self.score(query, docs), docs, strict=True), key=lambda x: -x[0])
        return [d for _, d in scored]

    def save(self) -> None:
        if self.cache_file:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_bytes(pickle.dumps(self.scores))
