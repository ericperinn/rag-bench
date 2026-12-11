"""Core records shared by every stage, plus JSONL helpers."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

QuestionType = Literal["factual", "multi_hop", "unanswerable"]


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    url: str
    text: str


@dataclass(frozen=True)
class Span:
    """Character range [start, end) inside one document."""

    doc_id: str
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    start: int
    end: int
    text: str


@dataclass
class Question:
    qid: str
    question: str
    answer: str
    qtype: QuestionType
    gold_spans: list[Span] = field(default_factory=list)
    split: str = "dev"

    @property
    def answerable(self) -> bool:
        return self.qtype != "unanswerable"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Question:
        return cls(
            qid=d["qid"],
            question=d["question"],
            answer=d["answer"],
            qtype=d["qtype"],
            gold_spans=[Span(**s) for s in d.get("gold_spans", [])],
            split=d.get("split", "dev"),
        )


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_documents(path: Path) -> list[Document]:
    return [Document(**row) for row in read_jsonl(path)]


def load_questions(path: Path) -> list[Question]:
    return [Question.from_dict(row) for row in read_jsonl(path)]
