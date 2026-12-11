"""Answer-level metrics: lexical F1, abstention, faithfulness, error taxonomy."""

from __future__ import annotations

import re
from collections import Counter

from rag_bench.llm.prompts import ABSTAIN

CORRECTNESS_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
ERROR_TYPES = [
    "correct",
    "retrieval_miss",
    "generation_error",
    "hallucination",
    "false_abstention",
    "missed_abstention",
]

_WORD = re.compile(r"[a-z0-9]+")
_ARTICLES = {"a", "an", "the"}


def _tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _ARTICLES]


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token overlap F1. A cheap, judge-free sanity signal."""
    pred, ref = _tokens(prediction), _tokens(reference)
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def is_abstention_text(answer: str) -> bool:
    return ABSTAIN.lower().rstrip(".") in answer.lower()


def faithfulness(claims: list[dict]) -> float:
    """Share of the answer's claims that the context supports (1.0 when there are none)."""
    if not claims:
        return 1.0
    return sum(bool(c["supported"]) for c in claims) / len(claims)


def classify_error(
    answerable: bool, abstained: bool, correctness: str, faithful: float, context_complete: bool
) -> str:
    """Root cause of one answer. Retrieval is blamed first: a generator cannot use what
    it never saw, so a wrong answer with incomplete context is a retrieval miss."""
    if not answerable:
        return "correct" if abstained else "missed_abstention"
    if correctness == "correct":
        return "correct"
    if abstained:
        return "false_abstention" if context_complete else "retrieval_miss"
    if not context_complete:
        return "retrieval_miss"
    return "hallucination" if faithful < 1.0 else "generation_error"
