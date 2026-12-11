"""Judge validation: can we trust the LLM judge's grades?"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from common import ROOT, SEQUENTIAL, load, pick_run, short, style

from rag_bench.metrics.stats import cohen_kappa
from rag_bench.schema import read_jsonl

st.set_page_config(page_title="Judge · rag-bench", layout="wide")
st.title("Judge validation")
st.caption(
    "The generation metrics come from an LLM judge. Before trusting them, a person graded a "
    "random sample of answers blind (`uv run python scripts/review.py answers`). Cohen's kappa "
    "measures agreement beyond chance: above ~0.6 is substantial, above ~0.8 near-perfect."
)
run_dir = pick_run()
if run_dir is None:
    st.stop()
gen = load(str(run_dir), "generation_per_query.parquet")
labels_file = ROOT / "data" / "testset" / "human_labels.jsonl"
if gen is None or not labels_file.exists():
    st.info("No human labels yet. Run `uv run python scripts/review.py answers`.")
    st.stop()

human = {(r["config_id"], r["qid"]): r["label"] for r in read_jsonl(labels_file)}
judged = gen[gen.judge_error.isna()].set_index(["config_id", "qid"])
pairs = [(k, h, judged.loc[k, "correctness"]) for k, h in human.items() if k in judged.index]
if len(pairs) < 5:
    st.info(f"Only {len(pairs)} labelled answers match this run; label a few more.")
    st.stop()

h = [p[1] for p in pairs]
j = [p[2] for p in pairs]
c1, c2, c3 = st.columns(3)
c1.metric("Labelled answers", len(pairs))
c2.metric("Exact agreement", f"{sum(a == b for a, b in zip(h, j, strict=True)) / len(h):.0%}")
c3.metric("Cohen's kappa", f"{cohen_kappa(h, j):.2f}")

levels = ["correct", "partial", "incorrect"]
z = [[sum(1 for a, b in zip(h, j, strict=True) if a == hl and b == jl) for jl in levels]
     for hl in levels]  # fmt: skip
fig = go.Figure(
    go.Heatmap(
        z=z, x=levels, y=levels, xgap=2, ygap=2, text=z, texttemplate="%{text}",
        colorscale=[[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)],
        hovertemplate="human %{y} · judge %{x}<br>%{z} answers<extra></extra>", showscale=False,
    )
)  # fmt: skip
fig.update_xaxes(title="Judge", side="top")
fig.update_yaxes(title="Human", autorange="reversed")
left, right = st.columns([1, 2])
left.plotly_chart(style(fig, height=320, legend=False), width="stretch")

right.subheader("Disagreements")
dis = [
    {"config": short(k[0]), "qid": k[1], "human": hh, "judge": jj,
     "answer": judged.loc[k, "answer"], "judge rationale": judged.loc[k, "rationale"]}
    for (k, hh, jj) in pairs if hh != jj
]  # fmt: skip
right.dataframe(dis, hide_index=True, width="stretch")
