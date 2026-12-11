"""Relevance by span overlap.

Each answerable question carries gold evidence spans (character offsets in the corpus).
A chunk is relevant to a span when it covers at least half of the span, or when at least
half of the chunk lies inside the span. Because the test only uses offsets, the same
labels work for any chunk size: no per-configuration annotation is needed.
"""

from __future__ import annotations

from rag_bench.schema import Chunk, Span

MIN_FRACTION = 0.5


def overlap(chunk: Chunk, span: Span) -> int:
    if chunk.doc_id != span.doc_id:
        return 0
    return max(0, min(chunk.end, span.end) - max(chunk.start, span.start))


def covers(chunk: Chunk, span: Span, min_fraction: float = MIN_FRACTION) -> bool:
    ov = overlap(chunk, span)
    if ov == 0:
        return False
    return ov >= min_fraction * span.length or ov >= min_fraction * (chunk.end - chunk.start)


def covered_spans(chunk: Chunk, spans: list[Span]) -> frozenset[int]:
    """Indices of the gold spans this chunk covers."""
    return frozenset(i for i, s in enumerate(spans) if covers(chunk, s))
