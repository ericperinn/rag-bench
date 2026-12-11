import pytest

from rag_bench.llm.prompts import ABSTAIN
from rag_bench.metrics.generation import (
    classify_error,
    faithfulness,
    is_abstention_text,
    token_f1,
)


def test_token_f1():
    assert token_f1("Neil Armstrong", "Neil Armstrong") == 1.0
    assert token_f1("The answer is Neil Armstrong.", "Neil Armstrong") == pytest.approx(2 / 3)
    assert token_f1("Buzz", "Neil Armstrong") == 0.0


def test_abstention_and_faithfulness():
    assert is_abstention_text(ABSTAIN)
    assert not is_abstention_text("It was 1969.")
    assert faithfulness([]) == 1.0
    assert faithfulness([{"supported": True}, {"supported": False}]) == 0.5


@pytest.mark.parametrize(
    ("answerable", "abstained", "correctness", "faithful", "complete", "expected"),
    [
        (True, False, "correct", 1.0, True, "correct"),
        (True, False, "incorrect", 1.0, False, "retrieval_miss"),
        (True, False, "incorrect", 1.0, True, "generation_error"),
        (True, False, "partial", 0.5, True, "hallucination"),
        (True, True, "incorrect", 1.0, True, "false_abstention"),
        (True, True, "incorrect", 1.0, False, "retrieval_miss"),
        (False, True, "correct", 1.0, False, "correct"),
        (False, False, "incorrect", 0.0, False, "missed_abstention"),
    ],
)
def test_error_taxonomy(answerable, abstained, correctness, faithful, complete, expected):
    assert classify_error(answerable, abstained, correctness, faithful, complete) == expected
