"""Human review in the terminal.

  uv run python scripts/review.py questions   # accept / reject a sample of testset questions
  uv run python scripts/review.py answers     # grade answers blind (judge check)

Progress is saved after every item; run again to continue where you stopped.
"""

from __future__ import annotations

import json
import random
import sys
import textwrap

import pandas as pd

from rag_bench.paths import CORPUS_FILE, HUMAN_LABELS_FILE, RESULTS, TESTSET_DIR, TESTSET_FILE
from rag_bench.schema import load_documents, load_questions, read_jsonl

SAMPLE = 40


def ask(prompt: str, options: dict[str, str]) -> str | None:
    keys = "/".join(options)
    while True:
        choice = input(f"{prompt} [{keys}, q=quit] ").strip().lower()
        if choice == "q":
            return None
        if choice in options:
            return options[choice]


def append(path, row) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def wrap(text: str) -> str:
    return textwrap.fill(text, 100, initial_indent="  ", subsequent_indent="  ")


def review_questions() -> None:
    out = TESTSET_DIR / "review.jsonl"
    done = {r["qid"] for r in read_jsonl(out)} if out.exists() else set()
    docs = {d.doc_id: d for d in load_documents(CORPUS_FILE)}
    questions = load_questions(TESTSET_FILE)
    random.Random(0).shuffle(questions)
    todo = [q for q in questions[:SAMPLE] if q.qid not in done]
    for i, q in enumerate(todo, start=1):
        print(f"\n--- {i}/{len(todo)}  {q.qid} ({q.qtype}) ---")
        print(f"Q: {q.question}\nA: {q.answer or '(unanswerable)'}")
        for s in q.gold_spans:
            print(
                f"Evidence [{docs[s.doc_id].title}]:\n{wrap(docs[s.doc_id].text[s.start : s.end])}"
            )
        verdict = ask("Keep this question?", {"a": "accept", "r": "reject"})
        if verdict is None:
            return
        append(out, {"qid": q.qid, "verdict": verdict})


def review_answers(run: str = "main") -> None:
    gen = pd.read_parquet(RESULTS / run / "generation_per_query.parquet")
    gen = gen[gen.judge_error.isna()]
    done = (
        {(r["config_id"], r["qid"]) for r in read_jsonl(HUMAN_LABELS_FILE)}
        if HUMAN_LABELS_FILE.exists()
        else set()
    )
    # Over-sample answers that are not plainly correct, where the judge is likelier to err.
    hard = gen[gen.correctness != "correct"].sample(frac=1, random_state=0)
    easy = gen[gen.correctness == "correct"].sample(frac=1, random_state=0)
    sample = pd.concat([hard.head(SAMPLE // 2), easy.head(SAMPLE - min(len(hard), SAMPLE // 2))])
    questions = {q.qid: q for q in load_questions(TESTSET_FILE)}
    todo = [r for r in sample.sample(frac=1, random_state=1).itertuples()
            if (r.config_id, r.qid) not in done]  # fmt: skip
    for i, r in enumerate(todo, start=1):
        q = questions[r.qid]
        print(f"\n--- {i}/{len(todo)} ---")
        print(f"Q: {q.question}\nReference: {q.answer or '(unanswerable: should abstain)'}")
        print(f"System answer:\n{wrap(r.answer)}")
        label = ask("Grade", {"c": "correct", "p": "partial", "i": "incorrect"})
        if label is None:
            return
        append(HUMAN_LABELS_FILE, {"config_id": r.config_id, "qid": r.qid, "label": label})


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "questions":
        review_questions()
    elif mode == "answers":
        review_answers(*sys.argv[2:])
    else:
        print(__doc__)
