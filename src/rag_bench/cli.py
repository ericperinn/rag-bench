"""Command line entry point: `uv run rag-bench --help`."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import typer

from rag_bench import analysis
from rag_bench.config import load_grid
from rag_bench.llm.cache import ResponseCache
from rag_bench.llm.client import CachedBackend, LLMRequest, estimate_cost, routing_sender
from rag_bench.paths import CACHE, CORPUS_FILE, RESULTS, TESTSET_DIR, TESTSET_FILE
from rag_bench.schema import load_documents, load_questions, write_jsonl

app = typer.Typer(no_args_is_help=True, add_completion=False)

RunOpt = typer.Option("main", "--run", help="Results folder under results/.")
ModeOpt = typer.Option(
    "", help="'batch' (half price, paid accounts) or 'sync'. Default: llm.mode in grid.yaml."
)
YesOpt = typer.Option(False, "--yes", "-y", help="Skip the cost confirmation.")


def _backend(mode: str, grid, yes: bool) -> CachedBackend:
    """A cached backend whose sender asks before spending money."""
    mode = mode or grid.llm.mode
    prices = grid.llm.prices
    send = routing_sender(mode, rpm=grid.llm.rpm)

    def confirmed_send(requests: list[LLMRequest]) -> dict[str, dict]:
        cost = estimate_cost(requests, prices, batch=mode == "batch")
        free = " (free tier: $0, paced by rpm)" if grid.llm.free_tier else ""
        typer.echo(
            f"{len(requests)} uncached requests, list price ~${cost:.2f} ({mode} mode){free}"
        )
        if not yes and not typer.confirm("Send them?"):
            raise typer.Abort()
        return send(requests)

    # Batch mode sends everything at once; sync mode caches every few calls.
    slice_size = None if mode == "batch" else 8
    return CachedBackend(ResponseCache(CACHE / "llm.sqlite"), confirmed_send, slice_size)


@app.command()
def fetch_corpus() -> None:
    """Download the Wikipedia articles in configs/topics.yaml into data/corpus/."""
    from rag_bench.corpus import fetch_corpus as fetch

    docs = fetch()
    typer.echo(f"{len(docs)} documents, {sum(len(d.text) for d in docs):,} characters")


@app.command()
def build_testset(mode: str = ModeOpt, yes: bool = YesOpt) -> None:
    """Generate, audit and split the synthetic questions into data/testset/."""
    from rag_bench.chunking import split_documents, to_langchain
    from rag_bench.retrieval.bm25 import build_bm25
    from rag_bench.retrieval.dense import DenseRetriever, Embedder, cached_embeddings
    from rag_bench.testset import build_testset as build

    grid = load_grid()
    docs = load_documents(CORPUS_FILE)

    # Unanswerable candidates are checked against what a decent retriever finds.
    chunks = split_documents(docs, 1000, grid.chunk_overlap)
    lc_docs = to_langchain(chunks)
    bm25 = build_bm25(lc_docs, k=8)
    spec = grid.embedding("bge-small")
    embedder = Embedder(spec)
    matrix = cached_embeddings(
        CACHE / "embeddings" / "1000" / f"{spec.name}.npy",
        [c.text for c in chunks],
        embedder.embed_passages,
    )
    dense = DenseRetriever(docs=lc_docs, matrix=matrix, embedder=embedder, k=8)

    def retrieve(question: str) -> list[str]:
        found = {d.metadata["chunk_id"]: d.page_content for d in bm25.invoke(question)}
        found.update({d.metadata["chunk_id"]: d.page_content for d in dense.invoke(question)})
        return list(found.values())

    questions, audit = build(docs, grid, _backend(mode, grid, yes), retrieve)
    write_jsonl(TESTSET_FILE, (q.to_dict() for q in questions))
    write_jsonl(TESTSET_DIR / "audit.jsonl", audit)
    counts = pd.DataFrame([{"qtype": q.qtype, "split": q.split} for q in questions])
    typer.echo(counts.value_counts().sort_index().to_string())
    statuses = pd.Series([a["status"].split(":")[0] for a in audit]).value_counts()
    typer.echo(statuses.to_string())


def _questions(path: Path = TESTSET_FILE) -> list:
    """The testset minus questions rejected during human review."""
    questions = load_questions(path)
    review = TESTSET_DIR / "review.jsonl"
    if review.exists():
        from rag_bench.schema import read_jsonl

        rejected = {r["qid"] for r in read_jsonl(review) if r["verdict"] == "reject"}
        questions = [q for q in questions if q.qid not in rejected]
    return questions


@app.command()
def run_retrieval(
    run: str = RunOpt,
    limit: int = typer.Option(0, help="Only N questions."),
    testset: Path = typer.Option(TESTSET_FILE, help="Questions file (JSONL)."),
    embeddings: str = typer.Option("", help="Comma-separated subset of embedding names."),
) -> None:
    """Run every retrieval config (local models only, no API cost)."""
    from dataclasses import replace

    from rag_bench.experiment import run_retrieval as run_grid

    grid = load_grid()
    if embeddings:
        keep = set(embeddings.split(","))
        grid = replace(grid, embeddings=[e for e in grid.embeddings if e.name in keep])
    questions = _questions(testset)
    if limit:
        questions = questions[:limit]
    run_dir = RESULTS / run
    run_dir.mkdir(parents=True, exist_ok=True)
    # Each run keeps the exact questions it was scored on (the dashboard reads them).
    write_jsonl(run_dir / "questions.jsonl", (q.to_dict() for q in questions))
    per_query = run_grid(grid, load_documents(CORPUS_FILE), questions, run_dir)
    summary = analysis.retrieval_summary(per_query, seed=grid.seed)
    summary.to_parquet(run_dir / "retrieval_summary.parquet")
    finalists = analysis.pick_finalists(summary, grid)
    (run_dir / "finalists.json").write_text(json.dumps(finalists, indent=2))
    dev = summary[summary["split"] == "dev"]
    cols = ["config_id", "ndcg", "recall", "mrr", "context_tokens", "latency_ms"]
    typer.echo(dev[cols].head(10).to_string(index=False))
    typer.echo(f"\nfinalists for generation: {len(finalists)} (results/{run}/finalists.json)")


@app.command()
def run_generation(run: str = RunOpt, mode: str = ModeOpt, yes: bool = YesOpt) -> None:
    """Answer with every finalist config and grade the answers (uses the API)."""
    from rag_bench.generation import finalist_rows, run_judge
    from rag_bench.generation import run_generation as generate

    grid = load_grid()
    run_dir = RESULTS / run
    per_query = pd.read_parquet(run_dir / "retrieval_per_query.parquet")
    chunks = pd.read_parquet(run_dir / "chunks.parquet", columns=["chunk_id", "text"])
    texts = dict(zip(chunks["chunk_id"], chunks["text"], strict=True))
    finalists = json.loads((run_dir / "finalists.json").read_text())
    questions = load_questions(run_dir / "questions.jsonl")
    backend = _backend(mode, grid, yes)

    rows = finalist_rows(per_query, finalists)
    typer.echo(f"generating answers: {len(finalists)} configs x {rows['qid'].nunique()} questions")
    answers = generate(rows, texts, questions, grid, backend)
    typer.echo("judging answers")
    judged = run_judge(answers, texts, questions, grid, backend)
    judged.to_parquet(run_dir / "generation_per_query.parquet")

    ok = judged[judged["judge_error"].isna()]
    summary = analysis.summarize(
        ok, ["correctness_score", "faithfulness", "relevance"],
        ("gen_input_tokens", "gen_output_tokens"), seed=grid.seed,
    )  # fmt: skip
    summary.to_parquet(run_dir / "generation_summary.parquet")
    failures = judged["judge_error"].notna().sum()
    dev = summary[summary["split"] == "dev"].sort_values("correctness_score", ascending=False)
    typer.echo(dev[["config_id", "correctness_score", "faithfulness"]].to_string(index=False))
    if failures:
        typer.echo(f"warning: {failures} answers could not be generated or judged")


@app.command()
def publish(run: str = RunOpt) -> None:
    """Copy a run's small result tables to results/published/ so the dashboard ships with data."""
    src, dst = RESULTS / run, RESULTS / "published"
    dst.mkdir(parents=True, exist_ok=True)
    for name in [
        "retrieval_summary.parquet",
        "retrieval_per_query.parquet",
        "generation_per_query.parquet",
        "generation_summary.parquet",
        "finalists.json",
        "questions.jsonl",
    ]:
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    # Only the chunks that some finalist retrieved: enough for the error drill-down.
    if (src / "generation_per_query.parquet").exists():
        gen = pd.read_parquet(src / "generation_per_query.parquet", columns=["retrieved"])
        used = {c for ids in gen["retrieved"] for c in ids}
        chunks = pd.read_parquet(src / "chunks.parquet")
        chunks[chunks["chunk_id"].isin(used)].to_parquet(dst / "chunks.parquet")
    typer.echo(f"published to {dst}")


@app.command()
def ask(
    question: str,
    config_id: str = typer.Option("c1000|bge-small|hybrid|bge-reranker|k5", "--config"),
) -> None:
    """Answer one question with one config, end to end, using LangChain retrievers."""
    from rag_bench.pipeline import answer

    result = answer(question, config_id)
    for i, doc in enumerate(result["documents"], start=1):
        typer.echo(f"[{i}] {doc.metadata['chunk_id']}: {doc.page_content[:120]!r}...")
    typer.echo(f"\n{result['answer']}")


if __name__ == "__main__":
    app()
