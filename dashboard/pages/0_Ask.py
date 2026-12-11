"""Ask the RAG: watch every step run, then see what produced the answer."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import NEUTRAL, RESULTS, SERIES, load, run_dirs, style

from rag_bench.config import load_grid
from rag_bench.experiment import NO_EMBEDDING, RetrievalConfig
from rag_bench.trace import Index, run_traced

st.set_page_config(page_title="Ask · rag-bench", layout="wide")
st.title("Ask the RAG")
st.caption(
    "Type a question about space exploration. Each step of the pipeline is shown as it runs: "
    "which component was called, what it did and how long it took. Below the answer, the "
    "provenance graph shows how the chunks flowed from the search steps into the answer."
)

grid = load_grid()


def best_config() -> str:
    for run in ["main", "published", "demo"]:
        if run in run_dirs():
            s = load(str(RESULTS / run), "retrieval_summary.parquet")
            dev = s[s.split == "dev"].sort_values("ndcg", ascending=False)
            if len(dev):
                return dev.iloc[0]["config_id"]
    return "c500|minilm|hybrid|bge-reranker|k5"


default = RetrievalConfig.from_id(best_config())
with st.sidebar:
    st.subheader("Configuration")
    st.caption("Defaults to the best config found by the benchmark.")
    kinds = ["hybrid", "dense", "bm25"]
    retriever = st.selectbox("Retriever", kinds, index=kinds.index(default.retriever))
    size = st.selectbox("Chunk size", grid.chunk_sizes,
                        index=grid.chunk_sizes.index(default.chunk_size))  # fmt: skip
    names = [e.name for e in grid.embeddings]
    embedding = (
        NO_EMBEDDING if retriever == "bm25"
        else st.selectbox("Embedding", names,
                          index=names.index(default.embedding) if default.embedding in names else 0)
    )  # fmt: skip
    rr_names = [r.name for r in grid.rerankers]
    reranker = st.selectbox("Re-ranker", rr_names, index=rr_names.index(default.reranker))
    top_k = st.selectbox("Top-k", grid.top_k, index=grid.top_k.index(default.top_k))
    generator = st.text_input("Generator model", grid.llm.generator)
cfg = RetrievalConfig(size, embedding, retriever, reranker, top_k)


@st.cache_resource(show_spinner="Loading the index for this configuration...")
def get_index(config_id: str) -> Index:
    return Index(RetrievalConfig.from_id(config_id), grid)


# ------------------------------------------------------------------ charts


def provenance_figure(cands, cfg: RetrievalConfig) -> go.Figure:
    """Sankey: question -> search steps -> candidate chunks -> answer (or discarded)."""
    shown = [c for c in cands if c.first_stage_rank and c.first_stage_rank <= 12]
    labels, colors = ["Question"], ["#191919"]
    links: list[tuple[int, int, float, str, str]] = []  # source, target, value, color, hover

    def node(label: str, color: str) -> int:
        labels.append(label)
        colors.append(color)
        return len(labels) - 1

    retr_nodes = {}
    if cfg.retriever in ("bm25", "hybrid"):
        retr_nodes["bm25"] = node("Keyword search (BM25)", SERIES[1])
    if cfg.retriever in ("dense", "hybrid"):
        retr_nodes["dense"] = node(f"Vector search ({cfg.embedding})", SERIES[0])
    answer = node("Answer", SERIES[2])
    discarded = node("Not sent to the LLM", NEUTRAL)
    for n in retr_nodes.values():
        links.append((0, n, 1.0, "rgba(25,25,25,0.15)", f"question sent to {labels[n]}"))

    link_color = {"bm25": "rgba(244,114,48,0.35)", "dense": "rgba(37,125,224,0.35)"}
    for c in shown:
        chosen = c.final_rank is not None
        tag = f"[{c.final_rank}] " if chosen else ""
        n = node(f"{tag}{c.doc_id} · #{c.first_stage_rank}", SERIES[2] if chosen else NEUTRAL)
        inflow = 0.0
        for kind, rn in retr_nodes.items():
            rank = c.bm25_rank if kind == "bm25" else c.dense_rank
            if rank:
                weight = 1.0 / (10 + rank)
                inflow += weight
                links.append((rn, n, weight, link_color[kind], f"{labels[rn]} rank {rank}"))
        if chosen:
            why = (
                f"sent as passage [{c.final_rank}]; "
                f"{c.attribution:.0%} of the answer's words appear here"
            )
        else:
            why = "dropped" + (" by the re-ranker" if c.rerank_score is not None else "")
        if c.rerank_score is not None:
            why += f"; re-ranker score {c.rerank_score:.2f}"
        target, color = (answer, "rgba(0,184,148,0.45)") if chosen else (
            discarded, "rgba(156,156,156,0.25)")  # fmt: skip
        links.append((n, target, inflow or 0.01, color, why))

    src, dst, val, link_colors, hover = (list(x) for x in zip(*links, strict=True))
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(label=labels, color=colors, pad=14, thickness=14,
                      line=dict(color="#ffffff", width=1)),
            link=dict(source=src, target=dst, value=val, color=link_colors,
                      customdata=hover, hovertemplate="%{customdata}<extra></extra>"),
        )
    )  # fmt: skip
    return style(fig, height=max(380, 34 * len(shown) + 80), legend=False)


def timeline_figure(steps) -> go.Figure:
    names = [s.name for s in steps]
    fig = go.Figure(
        go.Bar(
            x=[max(s.ms, 0.5) for s in steps], y=names, orientation="h",
            marker=dict(color=SERIES[0]), text=[f"{s.ms:,.0f} ms" for s in steps],
            textposition="outside", customdata=[s.tool for s in steps],
            hovertemplate="%{y}<br>%{customdata}<br>%{x:,.0f} ms<extra></extra>",
        )
    )  # fmt: skip
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="milliseconds (log scale)", type="log")
    return style(fig, height=60 + 40 * len(steps), legend=False)


def score_table(cands) -> pd.DataFrame:
    rows = []
    for c in cands:
        rows.append({
            "sent as": f"[{c.final_rank}]" if c.final_rank else "",
            "chunk": c.chunk_id,
            "BM25 rank": c.bm25_rank,
            "vector rank": c.dense_rank,
            "after fusion": c.first_stage_rank or None,
            "re-ranker score": None if c.rerank_score is None else round(c.rerank_score, 3),
            "answer overlap": f"{c.attribution:.0%}" if c.final_rank else "",
            "text": c.text[:160] + "...",
        })  # fmt: skip
    return pd.DataFrame(rows)


def show_result(item: dict) -> None:
    steps = item["steps"]
    last = steps[-1].data
    st.markdown(last["answer"])
    tabs = st.tabs(["Provenance graph", "Timeline", "Chunks and scores", "Prompt sent"])
    with tabs[0]:
        st.plotly_chart(provenance_figure(last["candidates"], item["cfg"]), width="stretch")
        st.caption(
            "Left to right: the question goes to each search step; the thickness of a link "
            "grows with the chunk's rank there. Green chunks were sent to the LLM as numbered "
            "passages; grey ones were found but cut (by fusion, the re-ranker or top-k). "
            "Hover a link for the scores."
        )
    with tabs[1]:
        st.plotly_chart(timeline_figure(steps), width="stretch")
    with tabs[2]:
        st.dataframe(score_table(last["candidates"]), hide_index=True, width="stretch")
    with tabs[3]:
        st.code(last["prompt"], language="text", wrap_lines=True)


# ------------------------------------------------------------------ chat

if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.caption(f"config `{item['cfg'].config_id}` · generator `{item['generator']}`")
        show_result(item)

question = st.chat_input("e.g. Why was the Apollo 13 landing aborted?")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        index = get_index(cfg.config_id)
        steps = []
        with st.status("Running the pipeline...", expanded=True) as status:
            for step in run_traced(question, index, grid, generator=generator):
                steps.append(step)
                status.update(label=f"{step.name}...")
                st.markdown(f"**{step.name}** · `{step.tool}` · {step.ms:,.0f} ms  \n{step.detail}")
                if "top" in step.data:
                    st.caption(
                        "top results: "
                        + ", ".join(f"{cid} ({score:.2f})" for cid, score in step.data["top"])
                    )
            failed = steps[-1].data.get("error")
            status.update(
                label="Done" if not failed else "The LLM call failed",
                state="complete" if not failed else "error",
                expanded=False,
            )
        item = {"question": question, "cfg": cfg, "generator": generator, "steps": steps}
        show_result(item)
        st.session_state.history.append(item)
