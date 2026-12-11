"""Retrieval: effect of each factor, interactions, and the quality/cost frontier."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from common import (
    FACTOR_LABELS,
    METRIC_LABELS,
    SEQUENTIAL,
    SERIES,
    dot_ci,
    load,
    pick_run,
    short,
    style,
)

from rag_bench.analysis import FACTORS, RETRIEVAL_METRICS, factor_effects, pareto_front

st.set_page_config(page_title="Retrieval · rag-bench", layout="wide")
st.title("Retrieval")
run_dir = pick_run()
if run_dir is None:
    st.stop()
per_query = load(str(run_dir), "retrieval_per_query.parquet")

f1, f2, f3 = st.columns(3)
metric = f1.selectbox(
    "Metric",
    RETRIEVAL_METRICS,
    index=RETRIEVAL_METRICS.index("ndcg"),
    format_func=METRIC_LABELS.get,
)
split = f2.radio("Split", ["dev", "test"], horizontal=True)
qtypes = f3.multiselect("Question types", ["factual", "multi_hop"], ["factual", "multi_hop"])

df = per_query[per_query.answerable & per_query.qtype.isin(qtypes)]
if df.empty:
    st.warning("No questions match the filters.")
    st.stop()

# ------------------------------------------------------------------ factor effects
st.subheader("Effect of each factor")
st.caption(
    "Each dot is the mean over every config that shares that level (all other factors "
    "varied), with a 95% bootstrap CI across configs. Overlapping intervals = no clear winner."
)
effects = factor_effects(df, metric, split)
grid_cols = st.columns(3) + st.columns(3)
for col, factor in zip(grid_cols, FACTORS, strict=False):
    sub = effects[effects.factor == factor]
    if factor in ("chunk_size", "top_k"):
        sub = sub.sort_values("level", key=lambda s: s.astype(int))
    fig = dot_ci(sub, "level", "mean", "low", "high", hover=FACTOR_LABELS[factor] + " %{y}")
    fig.update_layout(title=dict(text=FACTOR_LABELS[factor], font=dict(size=14)))
    fig.update_xaxes(title=METRIC_LABELS[metric])
    fig.update_yaxes(type="category")
    col.plotly_chart(style(fig, height=70 + 55 * len(sub), legend=False), width="stretch")

# ------------------------------------------------------------------ interactions
per_config = (
    df[df.split == split]
    .groupby(["config_id", *FACTORS], as_index=False)
    .agg(value=(metric, "mean"), tokens=("context_tokens", "mean"), latency=("latency_ms", "mean"))
)

left, right = st.columns(2)
with left:
    st.subheader("Chunk size × embedding")
    st.caption("Dense and hybrid configs, averaged over retriever, re-ranker and top-k.")
    heat = (
        per_config[per_config.embedding != "none"]
        .pivot_table(index="embedding", columns="chunk_size", values="value", aggfunc="mean")
        .sort_index()
    )
    fig = go.Figure(
        go.Heatmap(
            z=heat.to_numpy(),
            x=[str(c) for c in heat.columns],
            y=heat.index,
            colorscale=[[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)],
            xgap=2,
            ygap=2,
            text=heat.round(3).to_numpy(),
            texttemplate="%{text}",
            hovertemplate="%{y} · %{x} chars<br>%{z:.3f}<extra></extra>",
            colorbar=dict(title=dict(text=METRIC_LABELS[metric], side="right"), thickness=12),
        )
    )
    fig.update_xaxes(title="Chunk size (chars)", type="category")
    st.plotly_chart(style(fig, legend=False), width="stretch")

with right:
    st.subheader("Re-ranker × top-k")
    st.caption("Does a re-ranker matter more when you can only send a few chunks?")
    inter = per_config.groupby(["reranker", "top_k"], as_index=False)["value"].mean()
    fig = go.Figure()
    for i, rr in enumerate(sorted(inter.reranker.unique(), key=lambda r: (r != "none", r))):
        s = inter[inter.reranker == rr].sort_values("top_k")
        fig.add_trace(
            go.Scatter(
                x=s.top_k, y=s.value, name=rr, mode="lines+markers",
                line=dict(color=SERIES[i], width=2), marker=dict(size=9),
                hovertemplate=f"{rr}<br>k=%{{x}}<br>%{{y:.3f}}<extra></extra>",
            )
        )  # fmt: skip
    fig.update_xaxes(title="Top-k", tickvals=sorted(inter.top_k.unique()))
    fig.update_yaxes(title=METRIC_LABELS[metric])
    st.plotly_chart(style(fig), width="stretch")

# ------------------------------------------------------------------ pareto
st.subheader("Quality vs cost")
cost = st.radio(
    "Cost axis", ["tokens", "latency"], horizontal=True,
    format_func={"tokens": "Context tokens sent to the LLM",
                 "latency": "Retrieval latency (ms)"}.get,
)  # fmt: skip
front = pareto_front(per_config, "value", cost)
fig = go.Figure()
for i, retr in enumerate(["dense", "bm25", "hybrid"]):
    s = per_config[per_config.retriever == retr]
    fig.add_trace(
        go.Scatter(
            x=s[cost], y=s.value, mode="markers", name=retr,
            marker=dict(size=8, color=SERIES[i], opacity=0.75, line=dict(color="#fff", width=1)),
            text=[short(c) for c in s.config_id],
            hovertemplate="%{text}<br>%{y:.3f}<br>%{x:.0f}<extra></extra>",
        )
    )  # fmt: skip
f = per_config[front].sort_values(cost)
fig.add_trace(
    go.Scatter(
        x=f[cost], y=f.value, mode="lines", name="Pareto front",
        line=dict(color="#191919", width=1.5, dash="dot"), hoverinfo="skip",
    )
)  # fmt: skip
fig.update_xaxes(title="Context tokens" if cost == "tokens" else "Latency (ms)", type="log")
fig.update_yaxes(title=METRIC_LABELS[metric])
st.plotly_chart(style(fig, height=440), width="stretch")
st.caption(
    "Configs on the dotted line are not beaten on both axes by any other config: these are "
    "the only sensible choices for a given budget."
)
st.dataframe(
    f.assign(config=[short(c) for c in f.config_id])[["config", "value", "tokens", "latency"]]
    .rename(columns={"value": METRIC_LABELS[metric]}),
    hide_index=True, width="stretch",
)  # fmt: skip

with st.expander("All configs (table view)"):
    st.dataframe(
        per_config.sort_values("value", ascending=False).rename(columns={"value": metric}),
        hide_index=True, width="stretch",
    )  # fmt: skip
