"""Turn per-query rows into the tables the dashboard and the conclusions read."""

from __future__ import annotations

import pandas as pd

from rag_bench.config import GridConfig
from rag_bench.experiment import RetrievalConfig
from rag_bench.metrics.stats import bootstrap_mean, paired_bootstrap_diff

RETRIEVAL_METRICS = ["hit", "recall", "precision", "mrr", "ndcg"]
FACTORS = ["chunk_size", "embedding", "retriever", "reranker", "top_k"]
CONFIG_COLS = ["config_id", *FACTORS]


def summarize(
    per_query: pd.DataFrame, metrics: list[str], cost_cols: tuple[str, ...] = (), seed: int = 0
) -> pd.DataFrame:
    """Mean and 95% bootstrap CI of each metric, per config and split."""
    rows = []
    for (split, *key), group in per_query.groupby(["split", *CONFIG_COLS], sort=False):
        row = dict(zip(CONFIG_COLS, key, strict=True), split=split, n=len(group))
        for m in metrics:
            est = bootstrap_mean(group[m].dropna(), seed=seed)
            row[m], row[f"{m}_low"], row[f"{m}_high"] = est.mean, est.low, est.high
        for c in cost_cols:
            row[c] = group[c].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def retrieval_summary(per_query: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    answerable = per_query[per_query["answerable"]]
    summary = summarize(answerable, RETRIEVAL_METRICS, ("context_tokens", "latency_ms"), seed)
    return summary.sort_values(["split", "ndcg"], ascending=[True, False], ignore_index=True)


def factor_effects(per_query: pd.DataFrame, metric: str, split: str = "dev") -> pd.DataFrame:
    """Marginal effect of each factor level: mean over all configs sharing that level.

    Questions are averaged per config first, so every config weighs the same. BM25 configs
    have no embedding model; they show up under the retriever factor, not as embedding "none".
    """
    df = per_query[(per_query["split"] == split) & per_query[metric].notna()]
    per_config = df.groupby(CONFIG_COLS, as_index=False)[metric].mean()
    rows = []
    for factor in FACTORS:
        for level, group in per_config.groupby(factor):
            if factor == "embedding" and level == "none":
                continue
            est = bootstrap_mean(group[metric])
            rows.append(
                {
                    "factor": factor,
                    "level": str(level),
                    "mean": est.mean,
                    "low": est.low,
                    "high": est.high,
                    "configs": len(group),
                }
            )
    return pd.DataFrame(rows)


def compare_to_baseline(
    per_query: pd.DataFrame, baseline_id: str, metric: str, split: str
) -> pd.DataFrame:
    """Paired bootstrap difference of every config vs the baseline, on the same questions."""
    df = per_query[(per_query["split"] == split) & per_query[metric].notna()]
    wide = df.pivot_table(index="qid", columns="config_id", values=metric)
    base = wide[baseline_id]
    rows = []
    for config_id in wide.columns:
        est = paired_bootstrap_diff(wide[config_id], base)
        rows.append(
            {
                "config_id": config_id,
                "diff": est.mean,
                "low": est.low,
                "high": est.high,
                "significant": est.excludes_zero,
            }
        )
    return pd.DataFrame(rows).sort_values("diff", ascending=False, ignore_index=True)


def baseline_ids(grid: GridConfig) -> dict[str, str]:
    return {name: RetrievalConfig(**cfg).config_id for name, cfg in grid.baselines.items()}


def pick_finalists(summary: pd.DataFrame, grid: GridConfig, metric: str = "ndcg") -> list[str]:
    """Best configs on the dev split, plus the deliberate baselines. Never looks at test."""
    dev = summary[summary["split"] == "dev"].sort_values(metric, ascending=False)
    best = dev["config_id"].head(grid.finalists).tolist()
    for cid in baseline_ids(grid).values():
        if cid not in best:
            best.append(cid)
    return best


def pareto_front(summary: pd.DataFrame, quality: str, cost: str) -> pd.Series:
    """True for configs that no other config beats on both quality (higher) and cost (lower)."""
    q = summary[quality].to_numpy()
    c = summary[cost].to_numpy()
    flags = []
    for i in range(len(summary)):
        dominated = ((q >= q[i]) & (c <= c[i]) & ((q > q[i]) | (c < c[i]))).any()
        flags.append(not dominated)
    return pd.Series(flags, index=summary.index)
