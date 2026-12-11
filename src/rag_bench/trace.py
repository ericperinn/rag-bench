"""Run one RAG configuration step by step and record what every step did.

Used by the dashboard's "Ask" page. It reuses the benchmark's components (the same
chunking, BM25, embeddings, cross-encoders and prompts), but runs the stages one at a time
so each can be shown with its inputs, outputs, scores and duration.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from rag_bench.chunking import split_documents, to_langchain
from rag_bench.config import GridConfig
from rag_bench.experiment import NO_RERANKER, RetrievalConfig
from rag_bench.llm import prompts as P
from rag_bench.llm.cache import ResponseCache
from rag_bench.llm.client import CachedBackend, LLMRequest, provider_of, routing_sender
from rag_bench.paths import CACHE, CORPUS_FILE
from rag_bench.retrieval.bm25 import build_bm25, tokenize
from rag_bench.retrieval.dense import DenseRetriever, Embedder, cached_embeddings
from rag_bench.retrieval.rerank import CachedReranker
from rag_bench.schema import load_documents

RRF_C = 60  # same constant as LangChain's EnsembleRetriever


@dataclass
class Step:
    name: str
    tool: str  # the component that ran, as named in the code
    detail: str  # one line on what it did
    ms: float
    data: dict = field(default_factory=dict)


@dataclass
class Candidate:
    chunk_id: str
    doc_id: str
    text: str
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    fused_score: float = 0.0
    first_stage_rank: int = 0
    rerank_score: float | None = None
    final_rank: int | None = None  # 1..k when sent to the LLM
    attribution: float = 0.0  # share of the answer's words found in this chunk


class Index:
    """Everything a configuration needs that is slow to build; build once, reuse."""

    def __init__(self, cfg: RetrievalConfig, grid: GridConfig):
        self.cfg = cfg
        chunks = split_documents(load_documents(CORPUS_FILE), cfg.chunk_size, grid.chunk_overlap)
        self.docs = to_langchain(chunks)
        self.bm25 = build_bm25(self.docs, k=grid.candidates) if cfg.retriever != "dense" else None
        self.dense = None
        if cfg.retriever != "bm25":
            spec = grid.embedding(cfg.embedding)
            embedder = Embedder(spec)
            matrix = cached_embeddings(
                CACHE / "embeddings" / str(cfg.chunk_size) / f"{spec.name}.npy",
                [c.text for c in chunks],
                embedder.embed_passages,
            )
            self.dense = DenseRetriever(docs=self.docs, matrix=matrix, embedder=embedder)
        self.reranker = None
        if cfg.reranker != NO_RERANKER:
            spec = grid.reranker(cfg.reranker)
            self.reranker = CachedReranker(
                spec.model, CACHE / "rerank" / f"{cfg.chunk_size}-{spec.name}.pkl"
            )


def _overlap_share(answer: str, text: str) -> float:
    words = {w for w in tokenize(answer) if len(w) > 2}
    if not words:
        return 0.0
    return len(words & set(tokenize(text))) / len(words)


def run_traced(
    question: str, index: Index, grid: GridConfig, generator: str | None = None
) -> Iterator[Step]:
    """Yield one Step per stage as soon as it finishes; the last step carries the answer."""
    cfg, depth = index.cfg, grid.candidates
    cands: dict[str, Candidate] = {}

    def cand(i: int) -> Candidate:
        d = index.docs[i]
        cid = d.metadata["chunk_id"]
        if cid not in cands:
            cands[cid] = Candidate(cid, d.metadata["doc_id"], d.page_content)
        return cands[cid]

    if index.bm25 is not None:
        t0 = time.perf_counter()
        scores = index.bm25.vectorizer.get_scores(tokenize(question))
        top = np.argsort(-scores)[:depth]
        for rank, i in enumerate(top, start=1):
            c = cand(int(i))
            c.bm25_rank, c.bm25_score = rank, float(scores[i])
        yield Step(
            "Keyword search",
            "BM25Retriever (langchain_community, Okapi BM25)",
            f"query terms {tokenize(question)} scored against {len(index.docs)} chunks; "
            f"kept the top {depth}",
            (time.perf_counter() - t0) * 1000,
            {"top": [(index.docs[i].metadata["chunk_id"], float(scores[i])) for i in top[:5]]},
        )

    if index.dense is not None:
        t0 = time.perf_counter()
        hits = index.dense.search(question, depth)
        for rank, (i, score) in enumerate(hits, start=1):
            c = cand(i)
            c.dense_rank, c.dense_score = rank, score
        spec = index.dense.embedder.spec
        yield Step(
            "Vector search",
            f"HuggingFaceEmbeddings ({spec.model}) + cosine similarity",
            f"embedded the question, compared it with {len(index.docs)} chunk vectors, "
            f"kept the top {depth}",
            (time.perf_counter() - t0) * 1000,
            {"top": [(index.docs[i].metadata["chunk_id"], s) for i, s in hits[:5]]},
        )

    t0 = time.perf_counter()
    if cfg.retriever == "hybrid":
        w_bm25, w_dense = grid.hybrid_weights
        for c in cands.values():
            c.fused_score = (w_bm25 / (RRF_C + c.bm25_rank) if c.bm25_rank else 0.0) + (
                w_dense / (RRF_C + c.dense_rank) if c.dense_rank else 0.0
            )
        detail = (
            f"reciprocal rank fusion of both lists (weights BM25 {w_bm25}, dense {w_dense}, "
            f"c={RRF_C}): {len(cands)} distinct chunks"
        )
        tool = "EnsembleRetriever (langchain_classic, weighted RRF)"
    else:
        for c in cands.values():
            c.fused_score = c.bm25_score if cfg.retriever == "bm25" else c.dense_score
        detail, tool = f"single retriever ({cfg.retriever}): no fusion needed", "none"
    ranked = sorted(cands.values(), key=lambda c: -c.fused_score)[:depth]
    for r, c in enumerate(ranked, start=1):
        c.first_stage_rank = r
    yield Step("Fusion", tool, detail, (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    if index.reranker is not None:
        docs = [next(d for d in index.docs if d.metadata["chunk_id"] == c.chunk_id) for c in ranked]
        scores = index.reranker.score(question, docs)
        for c, s in zip(ranked, scores, strict=True):
            c.rerank_score = s
        final = sorted(ranked, key=lambda c: -c.rerank_score)[: cfg.top_k]
        yield Step(
            "Re-ranking",
            f"HuggingFaceCrossEncoder ({index.reranker.model.model_name})",
            f"read each of the {len(ranked)} (question, chunk) pairs together and re-scored them",
            (time.perf_counter() - t0) * 1000,
        )
    else:
        final = ranked[: cfg.top_k]
    for r, c in enumerate(final, start=1):
        c.final_rank = r
    moved = sum(1 for c in final if c.first_stage_rank > cfg.top_k)
    yield Step(
        "Select context",
        "top-k cut",
        f"kept the best {cfg.top_k} chunks"
        + (f"; {moved} of them were promoted by the re-ranker" if index.reranker else ""),
        0.0,
    )

    model = generator or grid.llm.generator
    user = P.generation_prompt(question, [c.text for c in final])
    request = LLMRequest(
        tag="ask", model=model, system=P.GENERATION_SYSTEM, user=user,
        effort=grid.llm.generator_effort,
    )  # fmt: skip
    t0 = time.perf_counter()
    backend = CachedBackend(
        ResponseCache(CACHE / "llm.sqlite"),
        routing_sender("sync", rpm=grid.llm.rpm, log=lambda _: None),
    )
    result = backend.run([request])[0]
    answer = result.error and f"(LLM error: {result.error})" or result.text.strip()
    for c in cands.values():
        c.attribution = _overlap_share(answer, c.text) if c.final_rank else 0.0
    yield Step(
        "Generate answer",
        f"{provider_of(model)} · {model}",
        f"{result.input_tokens} prompt tokens -> {result.output_tokens} answer tokens"
        + (" (cached)" if result.from_cache else ""),
        (time.perf_counter() - t0) * 1000,
        {
            "answer": answer,
            "prompt": P.GENERATION_SYSTEM + "\n\n" + user,
            "candidates": sorted(cands.values(), key=lambda c: c.first_stage_rank or 999),
            "error": result.error,
        },
    )
