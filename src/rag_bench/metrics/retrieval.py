"""Retrieval metrics computed from span coverage.

Input for one question: for each retrieved chunk, in rank order, the set of gold-span
indices it covers (empty set = irrelevant chunk), plus the number of gold spans.

Recall and nDCG are span-level: a gold span counts once, at the rank of the first chunk
that covers it. That keeps them comparable across chunk sizes (with small chunks a span
may be covered by two overlapping chunks; counting both would reward redundancy).
Precision is chunk-level: the share of the k chunks sent to the LLM that are relevant.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Coverage = Sequence[frozenset[int]]


def hit_at_k(coverage: Coverage, k: int) -> float:
    return float(any(coverage[:k]))


def recall_at_k(coverage: Coverage, n_spans: int, k: int) -> float:
    if n_spans == 0:
        return 0.0
    found: set[int] = set().union(*coverage[:k]) if coverage[:k] else set()
    return len(found) / n_spans


def precision_at_k(coverage: Coverage, k: int) -> float:
    return sum(1 for c in coverage[:k] if c) / k


def mrr_at_k(coverage: Coverage, k: int) -> float:
    for rank, c in enumerate(coverage[:k], start=1):
        if c:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(coverage: Coverage, n_spans: int, k: int) -> float:
    if n_spans == 0:
        return 0.0
    seen: set[int] = set()
    dcg = 0.0
    for rank, c in enumerate(coverage[:k], start=1):
        new = c - seen
        if new:
            dcg += len(new) / math.log2(rank + 1)
            seen |= new
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(k, n_spans) + 1))
    # A single chunk can cover several spans at once; cap so the score stays in [0, 1].
    return min(1.0, dcg / ideal)


def all_metrics(coverage: Coverage, n_spans: int, k: int) -> dict[str, float]:
    return {
        "hit": hit_at_k(coverage, k),
        "recall": recall_at_k(coverage, n_spans, k),
        "precision": precision_at_k(coverage, k),
        "mrr": mrr_at_k(coverage, k),
        "ndcg": ndcg_at_k(coverage, n_spans, k),
    }
