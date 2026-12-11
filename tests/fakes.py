"""Deterministic stand-ins for the heavy models, so tests run offline in seconds."""

import zlib

import numpy as np

from rag_bench.retrieval.bm25 import tokenize
from rag_bench.retrieval.dense import Embedder
from rag_bench.retrieval.rerank import CachedReranker

DIM = 64


def bag_of_words(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for tok in tokenize(text):
        v[zlib.crc32(tok.encode()) % DIM] += 1
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeEmbedder(Embedder):
    def __init__(self, spec):
        self.spec = spec

    def embed_passages(self, texts):
        return np.stack([bag_of_words(t) for t in texts])

    embed_queries = embed_passages


class FakeCrossEncoder:
    def score(self, pairs):
        return [float(len(set(tokenize(q)) & set(tokenize(d)))) for q, d in pairs]


class FakeReranker(CachedReranker):
    def __init__(self, spec, chunk_size):
        self.model = FakeCrossEncoder()
        self.cache_file = None
        self.scores = {}
        self.seconds_per_pair = []
