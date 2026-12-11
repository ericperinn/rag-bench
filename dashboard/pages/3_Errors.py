"""Errors: what goes wrong, per config, down to the single question."""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st
from common import ERROR_COLORS, ERROR_LABELS, ROOT, load, pick_run, short, style

from rag_bench.metrics.generation import ERROR_TYPES
from rag_bench.schema import load_questions

st.set_page_config(page_title="Errors · rag-bench", layout="wide")
st.title("Error analysis")
run_dir = pick_run()
if run_dir is None:
    st.stop()
gen = load(str(run_dir), "generation_per_query.parquet")
chunks = load(str(run_dir), "chunks.parquet")
if gen is None:
    st.info("No generation results yet. Run `uv run rag-bench run-generation`.")
    st.stop()
gen = gen[gen.judge_error.isna()]
split = st.radio("Split", ["dev", "test"], horizontal=True)
df = gen[gen.split == split]

st.caption(
    "Each answer gets one root cause. **Retrieval miss**: the evidence was not in the context. "
    "**Generation error**: the evidence was there, the answer was still wrong. "
    "**Hallucination**: wrong and contains claims the context does not support. "
    "**False abstention**: said 'I don't know' although the evidence was retrieved. "
    "**Missed abstention**: answered a question the corpus cannot answer."
)

share = df.groupby("config_id").error_type.value_counts(normalize=True).unstack(fill_value=0)
share = share.reindex(columns=ERROR_TYPES, fill_value=0).sort_values("correct")
fig = go.Figure()
for et in ERROR_TYPES:
    fig.add_trace(
        go.Bar(
            y=[short(c) for c in share.index], x=share[et], name=ERROR_LABELS[et],
            orientation="h", marker=dict(color=ERROR_COLORS[et], line=dict(color="#fff", width=2)),
            hovertemplate=f"{ERROR_LABELS[et]}<br>%{{y}}<br>%{{x:.0%}}<extra></extra>",
        )
    )  # fmt: skip
fig.update_layout(barmode="stack", bargap=0.35, legend_traceorder="normal")
fig.update_xaxes(tickformat=".0%", range=[0, 1])
st.plotly_chart(style(fig, height=80 + 36 * len(share)), width="stretch")
with st.expander("Table view"):
    st.dataframe(
        share.rename(index=short, columns=ERROR_LABELS).style.format("{:.0%}"),
        width="stretch",
    )

# ------------------------------------------------------------------ drill-down
st.subheader("Inspect single answers")
c1, c2 = st.columns(2)
config = c1.selectbox("Config", sorted(df.config_id.unique()), format_func=short)
kinds = c2.multiselect(
    "Error types", ERROR_TYPES, [e for e in ERROR_TYPES if e != "correct"],
    format_func=ERROR_LABELS.get,
)  # fmt: skip
rows = df[(df.config_id == config) & df.error_type.isin(kinds)]
if rows.empty:
    st.success("No answers of these types for this config.")
    st.stop()

questions = {q.qid: q for q in load_questions(ROOT / "data" / "testset" / "questions.jsonl")}
qid = st.selectbox(
    f"Question ({len(rows)})", rows.qid.tolist(),
    format_func=lambda q: f"{q} · {ERROR_LABELS[rows.set_index('qid').loc[q, 'error_type']]} · "
    f"{questions[q].question[:90]}",
)  # fmt: skip
row = rows.set_index("qid").loc[qid]
q = questions[qid]

a, b = st.columns(2)
a.markdown(f"**Question** ({q.qtype})  \n{q.question}")
a.markdown(f"**Reference answer**  \n{q.answer or '_(not in corpus)_'}")
b.markdown(f"**System answer**  \n{row.answer}")
b.markdown(
    f"**Judge**: {row.correctness}, faithfulness {row.faithfulness:.2f}  \n_{row.rationale}_"
)
if len(row.claims):
    b.markdown("\n".join(f"- {'✅' if c['supported'] else '❌'} {c['claim']}" for c in row.claims))

st.markdown("**Retrieved context** (gold evidence highlighted)")
by_id = chunks.set_index("chunk_id") if chunks is not None else None
for rank, cid in enumerate(row.retrieved, start=1):
    if by_id is None or cid not in by_id.index:
        st.write(f"[{rank}] {cid}")
        continue
    ch = by_id.loc[cid]
    text = ch.text
    marks = sorted(
        (max(s.start, ch.start) - ch.start, min(s.end, ch.end) - ch.start)
        for s in q.gold_spans
        if s.doc_id == ch.doc_id and s.start < ch.end and s.end > ch.start
    )
    out, pos = [], 0
    for s, e in marks:
        out += [html.escape(text[pos:s]), "<mark>", html.escape(text[s:e]), "</mark>"]
        pos = e
    out.append(html.escape(text[pos:]))
    flag = "🟢 contains gold evidence" if marks else "⚪"
    with st.expander(f"[{rank}] {cid} {flag}", expanded=bool(marks)):
        st.markdown(
            f"<div style='white-space:pre-wrap;font-size:0.9rem'>{''.join(out)}</div>",
            unsafe_allow_html=True,
        )
if not q.gold_spans:
    st.caption("Unanswerable question: no chunk can contain the answer.")
elif not any(
    s.doc_id == by_id.loc[c].doc_id
    for c in row.retrieved
    if by_id is not None and c in by_id.index
    for s in q.gold_spans
):
    st.caption("None of the retrieved chunks even comes from the right article.")
