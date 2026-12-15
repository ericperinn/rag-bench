"""All prompts and response schemas in one place, so they are easy to audit."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ABSTAIN = "I don't know based on the provided context."

# ---------------------------------------------------------------- testset generation

TESTSET_SYSTEM = """You write evaluation questions for a retrieval-augmented question answering \
benchmark over English Wikipedia articles about space exploration.

A good question:
- is self-contained: it names the mission, spacecraft or person it is about, and never refers \
to "the passage", "the text" or "this article";
- has one short, unambiguous answer (a name, number, date or short phrase, at most one sentence);
- is phrased the way a curious person would ask it, not by copying the sentence it comes from.

The evidence quote must be copied verbatim, character for character, from the passage: one or \
two consecutive sentences, at most 300 characters, that contain the answer. If the passage has \
nothing that makes a good question (lists, captions, pure references), set usable to false."""


class FactualItem(BaseModel):
    usable: bool
    question: str
    answer: str
    evidence_quote: str


class MultiHopItem(BaseModel):
    usable: bool
    question: str
    answer: str
    evidence_quote_1: str = Field(description="verbatim quote from passage 1")
    evidence_quote_2: str = Field(description="verbatim quote from passage 2")


class UnanswerableItem(BaseModel):
    usable: bool
    question: str


def factual_prompt(title: str, passage: str) -> str:
    return f"Article: {title}\n\n<passage>\n{passage}\n</passage>\n\nWrite one question."


def multi_hop_prompt(title: str, passage_1: str, passage_2: str) -> str:
    return (
        f"Article: {title}\n\n<passage_1>\n{passage_1}\n</passage_1>\n\n"
        f"<passage_2>\n{passage_2}\n</passage_2>\n\n"
        "Write one question whose answer needs a fact from passage 1 AND a fact from passage 2 "
        "(for example a comparison, a difference between two dates or numbers, or a fact about "
        "something introduced in the other passage). Give one verbatim evidence quote from each "
        "passage. If the two passages cannot be combined naturally, set usable to false."
    )


def unanswerable_prompt(title: str, passage: str) -> str:
    return (
        f"Article: {title}\n\n<passage>\n{passage}\n</passage>\n\n"
        "Write one question that sounds like it belongs to this topic but that Wikipedia would "
        "almost certainly NOT answer: a very specific, plausible detail (an exact minor quantity, "
        "a private conversation, an unrecorded name). It must not be answerable from the passage. "
        "Self-contained, no reference to 'the passage'. Set usable to true unless the passage is "
        "off-topic boilerplate (lists, captions, pure references)."
    )


CHECK_SYSTEM = """You audit candidate questions for a question answering benchmark. Be strict: \
reject anything ambiguous, anything that only makes sense with the passage in view, and any \
answer the evidence does not fully support."""


# "analysis" comes first so a small local model reasons before giving verdicts. Ollama's
# constrained decoding emits keys in alphabetical order, and "analysis" sorts before the rest.
class QuestionCheck(BaseModel):
    analysis: str = Field(
        description="check each criterion in turn: standalone (does it name its subject? a "
        "pronoun such as 'it' or 'the mission' with no name fails), answer_supported, unambiguous"
    )
    standalone: bool = Field(description="understandable without seeing the passage")
    answer_supported: bool = Field(description="the evidence fully supports the answer")
    unambiguous: bool = Field(description="exactly one correct answer")


def check_prompt(question: str, answer: str, evidence: list[str]) -> str:
    quotes = "\n".join(f"<evidence>{e}</evidence>" for e in evidence)
    return f"<question>{question}</question>\n<answer>{answer}</answer>\n{quotes}"


class AnswerableCheck(BaseModel):
    analysis: str = Field(description="one or two sentences on whether the passages answer it")
    answerable: bool = Field(description="the passages contain the answer to the question")


def answerable_prompt(question: str, passages: list[str]) -> str:
    joined = "\n\n".join(f"<passage>{p}</passage>" for p in passages)
    return (
        f"{joined}\n\n<question>{question}</question>\n\n"
        "Do these passages contain the answer to the question?"
    )


# ---------------------------------------------------------------- answer generation

GENERATION_SYSTEM = f"""You answer questions about space exploration using only the numbered \
context passages provided. Answer in one or two short sentences. Do not add facts that are not \
in the context. If the context does not contain the answer, reply exactly: {ABSTAIN}"""


def generation_prompt(question: str, passages: list[str]) -> str:
    ctx = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
    return f"<context>\n{ctx}\n</context>\n\nQuestion: {question}"


# ---------------------------------------------------------------- judging

JUDGE_SYSTEM = """You grade answers produced by a retrieval-augmented QA system.

correctness, against the reference answer:
- "correct": states the reference answer (paraphrases, extra correct detail and different but \
equivalent units are fine);
- "partial": gets part of it (one of two facts, a right number with a wrong unit, an incomplete \
name);
- "incorrect": wrong, contradicts the reference, or abstains.
For questions marked unanswerable, the reference is empty: correctness is "correct" only when the \
system abstains.

is_abstention: the system declined to answer because it lacked information.

claims: split the answer into its atomic factual claims (skip pure abstentions) and mark each one \
supported only if the CONTEXT (not your own knowledge, not the reference) states it.

relevance: 1 = does not address the question, 2 = partly, 3 = directly answers what was asked."""


class Claim(BaseModel):
    claim: str
    supported: bool


class Verdict(BaseModel):
    correctness: Literal["correct", "partial", "incorrect"]
    is_abstention: bool
    claims: list[Claim]
    relevance: int = Field(description="1, 2 or 3")
    rationale: str = Field(description="one sentence")


def judge_prompt(
    question: str, reference: str, answerable: bool, passages: list[str], answer: str
) -> str:
    ctx = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
    ref = reference if answerable else "(unanswerable: the corpus does not contain the answer)"
    return (
        f"<context>\n{ctx}\n</context>\n\n<question>{question}</question>\n"
        f"<reference_answer>{ref}</reference_answer>\n<system_answer>{answer}</system_answer>"
    )
