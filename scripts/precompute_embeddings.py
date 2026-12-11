"""Warm the embedding cache for every (chunk size, model) in the grid. Local, no API cost."""

import time

from rag_bench.chunking import split_documents
from rag_bench.config import load_grid
from rag_bench.paths import CACHE, CORPUS_FILE
from rag_bench.retrieval.dense import Embedder, cached_embeddings
from rag_bench.schema import load_documents

grid = load_grid()
docs = load_documents(CORPUS_FILE)
for spec in grid.embeddings:
    embedder = Embedder(spec)
    for size in grid.chunk_sizes:
        texts = [c.text for c in split_documents(docs, size, grid.chunk_overlap)]
        t0 = time.perf_counter()
        m = cached_embeddings(CACHE / "embeddings" / str(size) / f"{spec.name}.npy", texts,
                              embedder.embed_passages)  # fmt: skip
        print(f"{spec.name:10} c{size:<5} {m.shape} {time.perf_counter() - t0:6.1f}s", flush=True)
