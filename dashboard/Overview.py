"""rag-bench dashboard: `uv run streamlit run dashboard/Overview.py`."""

from __future__ import annotations

import streamlit as st
from common import FACTOR_LABELS, ROOT, finalists, load, pick_run, short

from rag_bench.analysis import baseline_ids, factor_effects
from rag_bench.config import load_grid

st.set_page_config(page_title="rag-bench", layout="wide")
st.title("rag-bench: which RAG configuration actually works?")
st.caption(
    "Every combination of chunk size, embedding model, retriever (dense, BM25, hybrid), "
    "re-ranker and top-k, measured on the same questions. Configs are chosen on the **dev** "
    "split and reported on the held-out **test** split. Intervals are 95% bootstrap CIs."
)

run_dir = pick_run()
if run_dir is None:
    st.stop()
summary = load(str(run_dir), "retrieval_summary.parquet")
per_query = load(str(run_dir), "retrieval_per_query.parquet")
gen = load(str(run_dir), "generation_summary.parquet")
grid = load_grid()
baselines = {v: k for k, v in baseline_ids(grid).items()}

dev = summary[summary.split == "dev"].sort_values("ndcg", ascending=False)
test = summary[summary.split == "test"].set_index("config_id")
best = dev.iloc[0]["config_id"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Retrieval configs tested", f"{summary.config_id.nunique()}")
c2.metric(
    "Questions (dev / test)",
    f"{per_query[per_query.split == 'dev'].qid.nunique()} / "
    f"{per_query[per_query.split == 'test'].qid.nunique()}",
)
if best in test.index:
    t = test.loc[best]
    naive = next((c for c, n in baselines.items() if n == "naive-rag"), None)
    delta = t["ndcg"] - test.loc[naive, "ndcg"] if naive in test.index else None
    c3.metric(
        "Best config, test nDCG@k",
        f"{t['ndcg']:.3f}",
        f"{delta:+.3f} vs naive RAG" if delta is not None else None,
        help=f"95% CI {t['ndcg_low']:.3f}–{t['ndcg_high']:.3f}",
    )
if gen is not None:
    gtest = gen[gen.split == "test"].sort_values("correctness_score", ascending=False)
    if len(gtest):
        g = gtest.iloc[0]
        c4.metric(
            "Best answer correctness (test)",
            f"{g['correctness_score']:.1%}",
            help=f"{short(g['config_id'])}; 95% CI {g['correctness_score_low']:.1%}–"
            f"{g['correctness_score_high']:.1%}",
        )

st.markdown(f"**Best retrieval config on dev:** `{short(best)}`")

st.subheader("What moved retrieval quality (dev, nDCG@k)")
effects = factor_effects(per_query, "ndcg", "dev")
bullets = []
for factor, group in effects.groupby("factor", sort=False):
    g = group.sort_values("mean", ascending=False)
    top, bottom = g.iloc[0], g.iloc[-1]
    bullets.append(
        (
            top["mean"] - bottom["mean"],
            f"- **{FACTOR_LABELS[factor]}**: best `{top['level']}` ({top['mean']:.3f}) vs worst "
            f"`{bottom['level']}` ({bottom['mean']:.3f}), a spread of "
            f"**{top['mean'] - bottom['mean']:.3f}** averaged over all other settings.",
        )
    )
st.markdown("\n".join(b for _, b in sorted(bullets, reverse=True)))
st.caption("Sorted by spread: the factors at the top matter most. Details on the Retrieval page.")

st.subheader("Finalists vs baselines (test split)")
rows = []
for cid in finalists(str(run_dir)):
    r = test.loc[cid] if cid in test.index else None
    gr = gen[(gen.split == "test") & (gen.config_id == cid)] if gen is not None else None
    rows.append(
        {
            "config": short(cid),
            "role": baselines.get(cid, "top on dev"),
            "nDCG@k": None if r is None else round(r["ndcg"], 3),
            "Recall@k": None if r is None else round(r["recall"], 3),
            "context tokens": None if r is None else int(r["context_tokens"]),
            "latency ms": None if r is None else round(r["latency_ms"], 1),
            "correctness": None
            if gr is None or gr.empty
            else round(gr.iloc[0]["correctness_score"], 3),
            "faithfulness": None
            if gr is None or gr.empty
            else round(gr.iloc[0]["faithfulness"], 3),
        }
    )
st.dataframe(rows, hide_index=True, width="stretch")

conclusions = ROOT / "CONCLUSIONS.md"
if conclusions.exists():
    st.subheader("Conclusions")
    text = conclusions.read_text(encoding="utf-8")
    body = text.split("\n", 1)[1] if text.startswith("# ") else text  # the subheader replaces it
    with st.expander("Full write-up (CONCLUSIONS.md)"):
        st.markdown(body)
