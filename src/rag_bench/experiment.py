"""Retrieval stage of the benchmark: run every configuration of the grid, score it.

Work is layered so that nothing is computed twice:
  chunking -> (BM25 | embeddings per model) -> first-stage candidates (top `candidates`)
  -> re-ranking (scores cached per query/chunk) -> top-k is just a slice.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import tiktoken

from rag_bench.chunking import split_documents, to_langchain
from rag_bench.config import EmbeddingSpec, GridConfig, RerankerSpec
from rag_bench.metrics.retrieval import all_metrics
from rag_bench.paths import CACHE
from rag_bench.relevance import covered_spans
from rag_bench.retrieval.bm25 import build_bm25
from rag_bench.retrieval.dense import DenseRetriever, Embedder, cached_embeddings
from rag_bench.retrieval.hybrid import build_hybrid
from rag_bench.retrieval.rerank import CachedReranker
from rag_bench.schema import Chunk, Document, Question

NO_EMBEDDING = "none"
NO_RERANKER = "none"

EmbedderFactory = Callable[[EmbeddingSpec], Embedder]
RerankerFactory = Callable[[RerankerSpec, int], CachedReranker]


@dataclass(frozen=True)
class RetrievalConfig:
    chunk_size: int
    embedding: str
    retriever: str
    reranker: str
    top_k: int

    @property
    def config_id(self) -> str:
        return f"c{self.chunk_size}|{self.embedding}|{self.retriever}|{self.reranker}|k{self.top_k}"

    @classmethod
    def from_id(cls, config_id: str) -> RetrievalConfig:
        size, emb, retr, rerank, k = config_id.split("|")
        return cls(int(size[1:]), emb, retr, rerank, int(k[1:]))


def default_embedder(spec: EmbeddingSpec) -> Embedder:
    return Embedder(spec)


def default_reranker(spec: RerankerSpec, chunk_size: int) -> CachedReranker:
    return CachedReranker(spec.model, CACHE / "rerank" / f"{chunk_size}-{spec.name}.pkl")


def first_stage_plan(grid: GridConfig) -> list[tuple[str, str]]:
    """(retriever, embedding) pairs; BM25 does not use an embedding model."""
    plan = []
    for retriever in grid.retrievers:
        if retriever == "bm25":
            plan.append(("bm25", NO_EMBEDDING))
        else:
            plan.extend((retriever, e.name) for e in grid.embeddings)
    return plan


def run_retrieval(
    grid: GridConfig,
    docs: list[Document],
    questions: list[Question],
    run_dir: Path,
    embedder_factory: EmbedderFactory = default_embedder,
    reranker_factory: RerankerFactory = default_reranker,
    cache_dir: Path = CACHE,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Rank chunks for every question under every config; write and return per-query rows."""
    run_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("cl100k_base")
    max_k = max(grid.top_k)
    texts = [q.question for q in questions]
    ranking_rows: list[dict] = []
    chunk_frames: list[pd.DataFrame] = []

    for size in grid.chunk_sizes:
        chunks = split_documents(docs, size, grid.chunk_overlap)
        lc_docs = to_langchain(chunks)
        log(f"[chunk {size}] {len(chunks)} chunks")
        chunk_frames.append(
            pd.DataFrame(
                {
                    "chunk_size": size,
                    "chunk_id": [c.chunk_id for c in chunks],
                    "doc_id": [c.doc_id for c in chunks],
                    "start": [c.start for c in chunks],
                    "end": [c.end for c in chunks],
                    "tokens": [len(enc.encode(c.text)) for c in chunks],
                    "text": [c.text for c in chunks],
                }
            )
        )

        bm25 = build_bm25(lc_docs, k=grid.candidates)
        candidates: dict[tuple[str, str], tuple[list[list[str]], float]] = {}
        candidates[("bm25", NO_EMBEDDING)] = _timed_invoke(bm25, texts, grid.candidates)

        for spec in grid.embeddings:
            needs = {r for r, e in first_stage_plan(grid) if e == spec.name}
            if not needs:
                continue
            log(f"[chunk {size}] embedding with {spec.name}")
            embedder = embedder_factory(spec)
            matrix = cached_embeddings(
                cache_dir / "embeddings" / str(size) / f"{spec.name}.npy",
                [c.text for c in chunks],
                embedder.embed_passages,
            )
            dense = DenseRetriever(
                docs=lc_docs, matrix=matrix, embedder=embedder, k=grid.candidates
            )
            t0 = time.perf_counter()
            dense.precompute_queries(texts)
            query_ms = (time.perf_counter() - t0) * 1000 / max(len(texts), 1)
            if "dense" in needs:
                ids, ms = _timed_invoke(dense, texts, grid.candidates)
                candidates[("dense", spec.name)] = (ids, ms + query_ms)
            if "hybrid" in needs:
                hybrid = build_hybrid(bm25, dense, grid.hybrid_weights)
                ids, ms = _timed_invoke(hybrid, texts, grid.candidates)
                candidates[("hybrid", spec.name)] = (ids, ms + query_ms)

        by_id = {d.metadata["chunk_id"]: d for d in lc_docs}
        for rspec in grid.rerankers:
            reranker = None if rspec.name == NO_RERANKER else reranker_factory(rspec, size)
            if reranker:
                log(f"[chunk {size}] re-ranking with {rspec.name}")
            for (retriever, emb), (id_lists, stage_ms) in candidates.items():
                for q, ids in zip(questions, id_lists, strict=True):
                    if reranker:
                        ranked = [
                            d.metadata["chunk_id"]
                            for d in reranker.rerank(q.question, [by_id[i] for i in ids])
                        ]
                    else:
                        ranked = ids
                    ranking_rows.append(
                        {
                            "chunk_size": size,
                            "embedding": emb,
                            "retriever": retriever,
                            "reranker": rspec.name,
                            "qid": q.qid,
                            "ranked": ranked[:max_k],
                            "first_stage_ms": stage_ms,
                        }
                    )
            if reranker:
                reranker.save()
                per_pair = (
                    sum(reranker.seconds_per_pair) / len(reranker.seconds_per_pair)
                    if reranker.seconds_per_pair
                    else 0.0
                )
                for row in ranking_rows:
                    if row["chunk_size"] == size and row["reranker"] == rspec.name:
                        row["rerank_ms"] = per_pair * grid.candidates * 1000

    rankings = pd.DataFrame(ranking_rows)
    rankings["rerank_ms"] = rankings.get("rerank_ms", 0.0)
    rankings["rerank_ms"] = rankings["rerank_ms"].fillna(0.0)
    chunk_table = pd.concat(chunk_frames, ignore_index=True)
    rankings.to_parquet(run_dir / "rankings.parquet")
    chunk_table.to_parquet(run_dir / "chunks.parquet")

    per_query = score_rankings(rankings, chunk_table, questions, grid.top_k)
    per_query.to_parquet(run_dir / "retrieval_per_query.parquet")
    return per_query


def _timed_invoke(retriever, texts: list[str], depth: int) -> tuple[list[list[str]], float]:
    t0 = time.perf_counter()
    ids = [[d.metadata["chunk_id"] for d in retriever.invoke(t)][:depth] for t in texts]
    ms = (time.perf_counter() - t0) * 1000 / max(len(texts), 1)
    return ids, ms


def score_rankings(
    rankings: pd.DataFrame, chunk_table: pd.DataFrame, questions: list[Question], top_ks: list[int]
) -> pd.DataFrame:
    """Expand each ranking into one row per top_k with all retrieval metrics."""
    qmap = {q.qid: q for q in questions}
    chunks = {
        r.chunk_id: Chunk(r.chunk_id, r.doc_id, r.start, r.end, "")
        for r in chunk_table.itertuples()
    }
    tokens = dict(zip(chunk_table["chunk_id"], chunk_table["tokens"], strict=True))
    rows = []
    for r in rankings.itertuples():
        q = qmap[r.qid]
        coverage = [covered_spans(chunks[c], q.gold_spans) for c in r.ranked]
        for k in top_ks:
            cfg = RetrievalConfig(r.chunk_size, r.embedding, r.retriever, r.reranker, k)
            row = {
                "config_id": cfg.config_id,
                "chunk_size": r.chunk_size,
                "embedding": r.embedding,
                "retriever": r.retriever,
                "reranker": r.reranker,
                "top_k": k,
                "qid": q.qid,
                "qtype": q.qtype,
                "split": q.split,
                "answerable": q.answerable,
                "context_tokens": sum(tokens[c] for c in r.ranked[:k]),
                "latency_ms": r.first_stage_ms + r.rerank_ms,
                "retrieved": list(r.ranked[:k]),
            }
            if q.answerable:
                row.update(all_metrics(coverage, len(q.gold_spans), k))
            rows.append(row)
    return pd.DataFrame(rows)
