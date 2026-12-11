from dataclasses import replace

from fakes import FakeEmbedder, FakeReranker

from rag_bench.config import EmbeddingSpec, RerankerSpec, load_grid
from rag_bench.experiment import RetrievalConfig, run_retrieval
from rag_bench.schema import Question, Span


def tiny_grid():
    grid = load_grid()
    return replace(
        grid,
        chunk_sizes=[200, 400],
        embeddings=[EmbeddingSpec("fake", "fake/model")],
        rerankers=[RerankerSpec("none"), RerankerSpec("fake-ce", "fake/ce")],
        candidates=5,
        top_k=[1, 3],
    )


def questions(docs):
    text = docs[1].text
    start = text.index("The lunar module")
    return [
        Question(
            "q1",
            "What name did the crew give the lunar module?",
            "Eagle",
            "factual",
            [Span("apollo-11", start, len(text))],
        ),
        Question("q2", "What colour was the launch pad cafeteria?", "", "unanswerable", []),
    ]


def test_retrieval_grid_end_to_end(docs, tmp_path):
    grid = tiny_grid()
    qs = questions(docs)
    df = run_retrieval(
        grid,
        docs,
        qs,
        tmp_path / "run",
        embedder_factory=FakeEmbedder,
        reranker_factory=FakeReranker,
        cache_dir=tmp_path / "cache",
        log=lambda _: None,
    )
    # 2 sizes x (dense, bm25, hybrid) x 2 rerankers x 2 k x 2 questions
    assert len(df) == 2 * 3 * 2 * 2 * 2
    assert (tmp_path / "run" / "rankings.parquet").exists()
    answerable = df[df.answerable]
    assert answerable["hit"].between(0, 1).all()
    # Only one chunk holds the unique sentence; BM25 must rank it in the top 3.
    bm25 = answerable[(answerable.retriever == "bm25") & (answerable.top_k == 3)]
    assert (bm25["hit"] == 1).all()
    assert df[~df.answerable]["ndcg"].isna().all()
    assert (df["context_tokens"] > 0).all()


def test_config_id_roundtrip():
    cfg = RetrievalConfig(500, "bge-small", "hybrid", "bge-reranker", 5)
    assert RetrievalConfig.from_id(cfg.config_id) == cfg
