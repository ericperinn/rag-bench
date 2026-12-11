import json

from fakes import FakeEmbedder, FakeReranker
from test_experiment import questions, tiny_grid

from rag_bench.experiment import run_retrieval
from rag_bench.generation import finalist_rows, run_generation, run_judge
from rag_bench.llm.cache import ResponseCache
from rag_bench.llm.client import CachedBackend
from rag_bench.llm.prompts import ABSTAIN


def fake_claude(requests):
    out = {}
    for r in requests:
        user = r.params["messages"][0]["content"]
        if "system_answer" in user:  # judge
            abstained = ABSTAIN in user
            text = json.dumps({
                "correctness": "correct" if ("Eagle" in user.split("<system_answer>")[1]
                                             or abstained and "unanswerable" in user)
                else "incorrect",
                "is_abstention": abstained,
                "claims": [] if abstained else [{"claim": "x", "supported": True}],
                "relevance": 3,
                "rationale": "ok",
            })  # fmt: skip
        else:  # generator: answers only when the context has the fact
            text = "The module was named Eagle." if "named Eagle" in user else ABSTAIN
        out[r.key] = {"text": text, "input_tokens": 10, "output_tokens": 5,
                      "stop_reason": "end_turn"}  # fmt: skip
    return out


def test_generation_and_judge_pipeline(docs, tmp_path):
    grid = tiny_grid()
    qs = questions(docs)
    per_query = run_retrieval(
        grid, docs, qs, tmp_path / "run", FakeEmbedder, FakeReranker,
        cache_dir=tmp_path / "cache", log=lambda _: None,
    )  # fmt: skip
    import pandas as pd

    chunks = pd.read_parquet(tmp_path / "run" / "chunks.parquet")
    texts = dict(zip(chunks["chunk_id"], chunks["text"], strict=True))
    finalists = ["c200|none|bm25|none|k3", "c200|fake|dense|none|k1"]
    rows = finalist_rows(per_query, finalists)
    backend = CachedBackend(ResponseCache(tmp_path / "llm.sqlite"), fake_claude)
    judged = run_judge(run_generation(rows, texts, qs, grid, backend), texts, qs, grid, backend)

    assert len(judged) == 4 and judged["judge_error"].isna().all()
    unanswerable = judged[judged.qid == "q2"]
    assert (unanswerable["error_type"] == "correct").all()
    bm25 = judged[(judged.qid == "q1") & (judged.retriever == "bm25")].iloc[0]
    assert bm25["error_type"] == "correct"
    # When the fact is missing from the context the root cause must be retrieval.
    for row in judged[(judged.qid == "q1") & (judged.correctness != "correct")].itertuples():
        assert row.error_type == "retrieval_miss"
