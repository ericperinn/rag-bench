"""Shared data loading, palette and chart styling for the dashboard pages."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Reference palette (validated light-mode categorical order; see dataviz skill palette.md).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#9c9c9c"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

METRIC_LABELS = {
    "ndcg": "nDCG@k",
    "recall": "Recall@k",
    "hit": "Hit@k",
    "mrr": "MRR@k",
    "precision": "Precision@k",
    "correctness_score": "Answer correctness",
    "faithfulness": "Faithfulness",
    "relevance": "Answer relevance (1-3)",
    "token_f1": "Token F1",
}
FACTOR_LABELS = {
    "chunk_size": "Chunk size (chars)",
    "embedding": "Embedding model",
    "retriever": "Retriever",
    "reranker": "Re-ranker",
    "top_k": "Top-k",
}
ERROR_LABELS = {
    "correct": "Correct",
    "retrieval_miss": "Retrieval miss",
    "generation_error": "Generation error",
    "hallucination": "Hallucination",
    "false_abstention": "False abstention",
    "missed_abstention": "Missed abstention",
}
# "Correct" is the neutral background; each failure mode keeps a fixed hue.
ERROR_COLORS = {"correct": "#d9d9d9", **dict(zip(list(ERROR_LABELS)[1:], SERIES, strict=False))}


def run_dirs() -> list[str]:
    return sorted(
        p.name for p in RESULTS.iterdir() if (p / "retrieval_summary.parquet").exists()
    ) if RESULTS.exists() else []  # fmt: skip


def pick_run() -> Path | None:
    runs = run_dirs()
    if not runs:
        st.error("No results yet. Run `uv run rag-bench run-retrieval` first.")
        return None
    default = (
        runs.index("main")
        if "main" in runs
        else runs.index("published")
        if "published" in runs
        else 0
    )
    run = st.sidebar.selectbox("Results run", runs, index=default)
    return RESULTS / run


@st.cache_data
def load(run_dir: str, name: str) -> pd.DataFrame | None:
    path = Path(run_dir) / name
    return pd.read_parquet(path) if path.exists() else None


@st.cache_data
def finalists(run_dir: str) -> list[str]:
    path = Path(run_dir) / "finalists.json"
    return json.loads(path.read_text()) if path.exists() else []


def short(config_id: str) -> str:
    size, emb, retr, rr, k = config_id.split("|")
    parts = [size, retr] + ([emb] if emb != "none" else []) + ([rr] if rr != "none" else []) + [k]
    return " · ".join(parts)


def style(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color=TEXT, size=13),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=TEXT_2)),
        hoverlabel=dict(bgcolor="#ffffff", font_color=TEXT, bordercolor=GRID),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT_2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=TEXT_2))
    return fig


def dot_ci(df: pd.DataFrame, y: str, mean: str, low: str, high: str, color: str = SERIES[0],
           hover: str | None = None) -> go.Figure:  # fmt: skip
    """Horizontal dot + 95% CI whisker per row: the honest way to compare means."""
    fig = go.Figure(
        go.Scatter(
            x=df[mean], y=df[y], mode="markers",
            marker=dict(size=10, color=color, line=dict(color="#ffffff", width=2)),
            error_x=dict(type="data", symmetric=False, array=df[high] - df[mean],
                         arrayminus=df[mean] - df[low], color=color, thickness=2, width=0),
            customdata=df[[low, high]].to_numpy(),
            hovertemplate=(hover or "%{y}") + "<br>mean %{x:.3f}<br>95% CI %{customdata[0]:.3f}"
            "–%{customdata[1]:.3f}<extra></extra>",
        )
    )  # fmt: skip
    fig.update_yaxes(autorange="reversed")
    return fig
