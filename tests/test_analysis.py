import pandas as pd

from rag_bench.analysis import (
    compare_to_baseline,
    factor_effects,
    pareto_front,
    pick_finalists,
    retrieval_summary,
)
from rag_bench.config import load_grid


def fake_per_query():
    rows = []
    for size in (500, 1000):
        for k in (3, 5):
            cid = f"c{size}|minilm|dense|none|k{k}"
            for i in range(20):
                rows.append(
                    {
                        "config_id": cid,
                        "chunk_size": size,
                        "embedding": "minilm",
                        "retriever": "dense",
                        "reranker": "none",
                        "top_k": k,
                        "qid": f"q{i}",
                        "split": "dev",
                        "answerable": True,
                        "hit": float(i % 2 or size == 500),
                        "recall": 0.5,
                        "precision": 0.2,
                        "mrr": 0.4,
                        "ndcg": 0.9 if size == 500 else 0.3,
                        "context_tokens": size * k / 4,
                        "latency_ms": 5.0,
                    }
                )
    return pd.DataFrame(rows)


def test_summary_ranks_best_config_first():
    s = retrieval_summary(fake_per_query())
    assert s.iloc[0]["chunk_size"] == 500
    assert s.iloc[0]["ndcg_low"] <= s.iloc[0]["ndcg"] <= s.iloc[0]["ndcg_high"]


def test_factor_effects_and_baseline_comparison():
    pq = fake_per_query()
    eff = factor_effects(pq, "ndcg")
    sizes = eff[eff.factor == "chunk_size"].set_index("level")["mean"]
    assert sizes["500"] > sizes["1000"]
    cmp = compare_to_baseline(pq, "c1000|minilm|dense|none|k5", "ndcg", "dev")
    top = cmp.iloc[0]
    assert top["diff"] > 0 and top["significant"]


def test_finalists_include_baselines():
    s = retrieval_summary(fake_per_query())
    finalists = pick_finalists(s, load_grid())
    assert "c1000|minilm|dense|none|k5" in finalists
    assert "c1000|none|bm25|none|k5" in finalists


def test_pareto_front():
    s = pd.DataFrame({"q": [0.9, 0.8, 0.7], "c": [10, 5, 6]})
    assert pareto_front(s, "q", "c").tolist() == [True, True, False]


def test_bm25_is_not_an_embedding_level():
    pq = fake_per_query()
    bm25 = pq[pq.config_id == "c500|minilm|dense|none|k3"].assign(
        config_id="c500|none|bm25|none|k3", embedding="none", retriever="bm25"
    )
    eff = factor_effects(pd.concat([pq, bm25]), "ndcg")
    assert set(eff[eff.factor == "embedding"]["level"]) == {"minilm"}
    assert "bm25" in set(eff[eff.factor == "retriever"]["level"])
