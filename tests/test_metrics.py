import math

import pytest

from rag_bench.metrics.retrieval import (
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rag_bench.metrics.stats import bootstrap_mean, cohen_kappa, paired_bootstrap_diff

E = frozenset()
S0 = frozenset({0})
S1 = frozenset({1})


def test_single_span_relevant_at_rank_two():
    cov = [E, S0, E]
    assert hit_at_k(cov, 1) == 0
    assert hit_at_k(cov, 3) == 1
    assert recall_at_k(cov, 1, 3) == 1
    assert precision_at_k(cov, 3) == pytest.approx(1 / 3)
    assert mrr_at_k(cov, 3) == 0.5
    assert ndcg_at_k(cov, 1, 3) == pytest.approx(1 / math.log2(3))


def test_span_counted_once_even_if_two_chunks_cover_it():
    cov = [S0, S0, E]
    assert ndcg_at_k(cov, 1, 3) == 1.0
    assert precision_at_k(cov, 3) == pytest.approx(2 / 3)


def test_multi_hop_partial_recall_and_ndcg():
    cov = [S0, E, E, S1]
    assert recall_at_k(cov, 2, 3) == 0.5
    assert recall_at_k(cov, 2, 4) == 1.0
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(cov, 2, 4) == pytest.approx((1 + 1 / math.log2(5)) / ideal)


def test_one_chunk_covering_two_spans_is_capped():
    assert ndcg_at_k([frozenset({0, 1})], 2, 1) == 1.0


def test_nothing_relevant():
    cov = [E, E]
    assert ndcg_at_k(cov, 1, 2) == mrr_at_k(cov, 2) == recall_at_k(cov, 1, 2) == 0


def test_bootstrap_is_reproducible_and_brackets_mean():
    values = [0, 1, 1, 0, 1, 1, 1, 0]
    a = bootstrap_mean(values, seed=1)
    assert a == bootstrap_mean(values, seed=1)
    assert a.low <= a.mean <= a.high


def test_paired_diff_detects_consistent_gain():
    base = [0.2, 0.4, 0.5, 0.1, 0.3] * 10
    better = [x + 0.1 for x in base]
    est = paired_bootstrap_diff(better, base)
    assert est.mean == pytest.approx(0.1)
    assert est.excludes_zero


def test_cohen_kappa():
    assert cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
