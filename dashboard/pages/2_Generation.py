"""Generation: does better retrieval turn into better answers?"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import METRIC_LABELS, SERIES, dot_ci, load, pick_run, short, style

from rag_bench.metrics.stats import bootstrap_mean

st.set_page_config(page_title="Generation · rag-bench", layout="wide")
st.title("Generation")
run_dir = pick_run()
if run_dir is None:
    st.stop()
gen = load(str(run_dir), "generation_per_query.parquet")
if gen is None:
    st.info("No generation results yet. Run `uv run rag-bench run-generation`.")
    st.stop()
gen = gen[gen.judge_error.isna()]

split = st.radio("Split", ["dev", "test"], horizontal=True, index=1)
df = gen[gen.split == split]


def ci_table(frame, column):
    rows = []
    for cid, g in frame.groupby("config_id"):
        e = bootstrap_mean(g[column].dropna())
        rows.append({"config": short(cid), "mean": e.mean, "low": e.low, "high": e.high})
    return sorted(rows, key=lambda r: -r["mean"])


left, right = st.columns(2)
for col, metric, sub, note in [
    (left, "correctness_score", df[df.answerable],
     "Judge grade vs the reference answer (correct = 1, partial = 0.5)."),
    (right, "faithfulness", df[df.answerable & ~df.abstained],
     "Share of the answer's claims supported by the retrieved context."),
]:  # fmt: skip
    t = pd.DataFrame(ci_table(sub, metric))
    fig = dot_ci(t, "config", "mean", "low", "high", color=SERIES[0])
    fig.update_xaxes(title=METRIC_LABELS[metric], range=[0, 1.02])
    col.subheader(METRIC_LABELS[metric])
    col.caption(note)
    col.plotly_chart(style(fig, height=60 + 34 * len(t), legend=False), width="stretch")

st.subheader("Abstention")
st.caption(
    "On unanswerable questions the right move is to say so; on answerable ones, abstaining "
    "is a miss. A good system is high on the first and low on the second."
)
abst = (
    df.groupby("config_id")
    .apply(
        lambda g: pd.Series(
            {
                "correct abstention (unanswerable)": g[~g.answerable].abstained.mean(),
                "abstained when answerable": g[g.answerable].abstained.mean(),
            }
        ),
        include_groups=False,
    )
    .reset_index()
)
abst["config"] = abst.config_id.map(short)
st.dataframe(
    abst.drop(columns="config_id").set_index("config").style.format("{:.0%}"),
    width="stretch",
)

st.subheader("Retrieval quality vs answer quality")
st.caption("One dot per finalist config. If they line up, retrieval is the bottleneck.")
per_cfg = (
    df[df.answerable]
    .groupby("config_id", as_index=False)
    .agg(ndcg=("ndcg", "mean"), recall=("recall", "mean"), correct=("correctness_score", "mean"))
)
x_metric = st.radio("Retrieval metric", ["ndcg", "recall"], horizontal=True,
                    format_func=METRIC_LABELS.get)  # fmt: skip
fig = go.Figure(
    go.Scatter(
        x=per_cfg[x_metric], y=per_cfg.correct, mode="markers+text",
        text=[short(c) for c in per_cfg.config_id], textposition="top center",
        textfont=dict(size=10, color="#666666"),
        marker=dict(size=11, color=SERIES[0], line=dict(color="#fff", width=2)),
        hovertemplate="%{text}<br>retrieval %{x:.3f}<br>correctness %{y:.3f}<extra></extra>",
    )
)  # fmt: skip
fig.update_xaxes(title=METRIC_LABELS[x_metric])
fig.update_yaxes(title="Answer correctness")
st.plotly_chart(style(fig, height=440, legend=False), width="stretch")

tokens = df.groupby("config_id", as_index=False)[["gen_input_tokens", "gen_output_tokens"]].mean()
tokens["config"] = tokens.config_id.map(short)
with st.expander("Token usage per answer (mean)"):
    st.dataframe(tokens.drop(columns="config_id"), hide_index=True, width="stretch")
