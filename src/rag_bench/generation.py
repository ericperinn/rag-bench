"""Generation and judging stage: answer each question with each finalist config's context,
then grade the answers with an LLM judge."""

from __future__ import annotations

import pandas as pd

from rag_bench.config import GridConfig
from rag_bench.llm import prompts as P
from rag_bench.llm.client import Backend, LLMRequest, structured
from rag_bench.metrics.generation import (
    CORRECTNESS_SCORE,
    classify_error,
    faithfulness,
    is_abstention_text,
    token_f1,
)
from rag_bench.schema import Question


def _passages(row, texts: dict[str, str]) -> list[str]:
    return [texts[c] for c in row.retrieved]


def generation_requests(
    finalist_rows: pd.DataFrame, texts: dict[str, str], qmap: dict[str, Question], grid: GridConfig
) -> list[LLMRequest]:
    reqs = []
    for row in finalist_rows.itertuples():
        q = qmap[row.qid]
        reqs.append(
            LLMRequest(
                tag=f"gen|{row.config_id}|{row.qid}",
                params={
                    "model": grid.llm.generator,
                    "max_tokens": 4000,
                    "system": P.GENERATION_SYSTEM,
                    "messages": [
                        {
                            "role": "user",
                            "content": P.generation_prompt(q.question, _passages(row, texts)),
                        }
                    ],
                    "output_config": {"effort": grid.llm.generator_effort},
                },
                expected_output_tokens=300,
            )
        )
    return reqs


def judge_requests(
    answers: pd.DataFrame, texts: dict[str, str], qmap: dict[str, Question], grid: GridConfig
) -> list[LLMRequest]:
    reqs = []
    for row in answers.itertuples():
        if row.error:
            continue
        q = qmap[row.qid]
        user = P.judge_prompt(q.question, q.answer, q.answerable, _passages(row, texts), row.answer)
        reqs.append(
            LLMRequest(
                tag=f"judge|{row.config_id}|{row.qid}",
                params={
                    "model": grid.llm.judge,
                    "max_tokens": 6000,
                    "system": P.JUDGE_SYSTEM,
                    "messages": [{"role": "user", "content": user}],
                    "output_config": {**structured(P.Verdict), "effort": grid.llm.judge_effort},
                },
                expected_output_tokens=500,
            )
        )
    return reqs


def finalist_rows(per_query: pd.DataFrame, finalists: list[str]) -> pd.DataFrame:
    return per_query[per_query["config_id"].isin(finalists)].reset_index(drop=True)


def run_generation(
    rows: pd.DataFrame, texts: dict[str, str], questions: list[Question], grid: GridConfig,
    backend: Backend,
) -> pd.DataFrame:  # fmt: skip
    qmap = {q.qid: q for q in questions}
    results = {r.tag: r for r in backend.run(generation_requests(rows, texts, qmap, grid))}
    out = rows.copy()
    res = [results[f"gen|{r.config_id}|{r.qid}"] for r in rows.itertuples()]
    out["answer"] = [r.text for r in res]
    out["gen_input_tokens"] = [r.input_tokens for r in res]
    out["gen_output_tokens"] = [r.output_tokens for r in res]
    out["error"] = [r.error for r in res]
    return out


def run_judge(
    answers: pd.DataFrame, texts: dict[str, str], questions: list[Question], grid: GridConfig,
    backend: Backend,
) -> pd.DataFrame:  # fmt: skip
    qmap = {q.qid: q for q in questions}
    verdicts = {r.tag: r for r in backend.run(judge_requests(answers, texts, qmap, grid))}
    rows = []
    for row in answers.to_dict("records"):
        q = qmap[row["qid"]]
        v = verdicts.get(f"judge|{row['config_id']}|{row['qid']}")
        parsed = v.parsed if v and not v.error else None
        if parsed is None:
            rows.append({**row, "judge_error": (v.error if v else row["error"]) or "missing"})
            continue
        abstained = parsed["is_abstention"] or is_abstention_text(row["answer"])
        faithful = faithfulness(parsed["claims"])
        context_complete = bool(q.answerable and row.get("recall", 0) == 1.0)
        rows.append(
            {
                **row,
                "judge_error": None,
                "correctness": parsed["correctness"],
                "correctness_score": CORRECTNESS_SCORE[parsed["correctness"]],
                "abstained": abstained,
                "faithfulness": faithful,
                "n_claims": len(parsed["claims"]),
                "claims": parsed["claims"],
                "relevance": min(3, max(1, int(parsed["relevance"]))),
                "rationale": parsed["rationale"],
                "token_f1": token_f1(row["answer"], q.answer) if q.answerable else None,
                "error_type": classify_error(
                    q.answerable, abstained, parsed["correctness"], faithful, context_complete
                ),
            }
        )
    return pd.DataFrame(rows)
