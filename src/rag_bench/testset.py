"""Build the synthetic testset: questions with gold evidence spans.

1. Sample passages (runs of whole paragraphs) from the corpus.
2. Ask Claude for a question, answer and verbatim evidence quote per passage
   (factual, multi-hop across two passages of one article, or unanswerable).
3. Locate each quote in the document -> character span. No exact match, no question.
4. Audit: a second model checks answerable questions are standalone, supported and
   unambiguous; unanswerable ones are dropped if retrieval finds passages that answer them.
5. Balance the types and split into dev / test, stratified by type.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass

from rag_bench.config import GridConfig
from rag_bench.llm import prompts as P
from rag_bench.llm.client import Backend, LLMRequest
from rag_bench.schema import Document, Question, Span

# Sized for a local model (one full run overnight); raise them with a faster or paid model.
TARGETS = {"factual": 60, "multi_hop": 25, "unanswerable": 15}
DEV_FRACTION = 2 / 3
MIN_PASSAGE, MAX_PASSAGE = 1200, 2400


@dataclass(frozen=True)
class Passage:
    doc: Document
    start: int
    end: int

    @property
    def text(self) -> str:
        return self.doc.text[self.start : self.end]


def passages(doc: Document) -> list[Passage]:
    """Group consecutive paragraphs into windows of MIN..MAX characters."""
    paras = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", doc.text)]
    out: list[Passage] = []
    start: int | None = None
    for s, e in paras:
        if start is not None and e - start > MAX_PASSAGE:
            start = None  # grew past MAX without reaching MIN at a paragraph edge: restart
        if start is None:
            start = s
        if e - start >= MIN_PASSAGE:
            out.append(Passage(doc, start, e))
            start = None
    # Headings are short lines; a window that is mostly headings makes poor questions.
    return [p for p in out if sum(len(line) > 80 for line in p.text.splitlines()) >= 2]


# ---------------------------------------------------------------- quote location

_TRANSLATE = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"',
                            "–": "-", "—": "-", " ": " "})  # fmt: skip


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Lowercase, unify quotes/dashes, collapse whitespace; keep a map to original offsets."""
    chars, index = [], []
    prev_space = False
    for i, ch in enumerate(text.translate(_TRANSLATE).lower()):
        if ch.isspace():
            if prev_space:
                continue
            ch, prev_space = " ", True
        else:
            prev_space = False
        chars.append(ch)
        index.append(i)
    return "".join(chars), index


def locate_quote(text: str, quote: str, hint: int = 0) -> tuple[int, int] | None:
    quote = quote.strip().strip('"').strip()
    if len(quote) < 15:
        return None
    exact = text.find(quote, hint)
    if exact < 0:
        exact = text.find(quote)
    if exact >= 0:
        return exact, exact + len(quote)
    norm_text, index = _normalize_with_map(text)
    norm_quote, _ = _normalize_with_map(quote)
    found = norm_text.find(norm_quote.strip())
    if found < 0:
        return None
    end = found + len(norm_quote.strip()) - 1
    return index[found], index[end] + 1


# ---------------------------------------------------------------- pipeline


def _request(tag: str, model: str, system: str, user: str, schema, effort: str) -> LLMRequest:
    return LLMRequest(
        tag=tag, model=model, system=system, user=user, schema=schema,
        max_tokens=8000, effort=effort, expected_output_tokens=600,
    )  # fmt: skip


def candidate_requests(docs: list[Document], grid: GridConfig) -> tuple[list[LLMRequest], dict]:
    rng = random.Random(grid.seed)
    model = grid.llm.testset_model
    reqs, meta = [], {}
    for doc in docs:
        windows = passages(doc)
        if len(windows) < 4:
            continue
        picks = rng.sample(windows, 4)
        for j, p in enumerate(picks[:2]):
            tag = f"factual:{doc.doc_id}:{j}"
            meta[tag] = ("factual", [p])
            reqs.append(
                _request(
                    tag,
                    model,
                    P.TESTSET_SYSTEM,
                    P.factual_prompt(doc.title, p.text),
                    P.FactualItem,
                    "medium",
                )  # fmt: skip
            )
        a, b = sorted(picks[2:4], key=lambda p: p.start)
        tag = f"multi_hop:{doc.doc_id}"
        meta[tag] = ("multi_hop", [a, b])
        reqs.append(
            _request(
                tag,
                model,
                P.TESTSET_SYSTEM,
                P.multi_hop_prompt(doc.title, a.text, b.text),
                P.MultiHopItem,
                "medium",
            )  # fmt: skip
        )
    for doc in rng.sample(docs, min(len(docs), 32)):
        p = rng.choice(passages(doc) or [Passage(doc, 0, min(len(doc.text), MAX_PASSAGE))])
        tag = f"unanswerable:{doc.doc_id}"
        meta[tag] = ("unanswerable", [p])
        reqs.append(
            _request(
                tag,
                model,
                P.TESTSET_SYSTEM,
                P.unanswerable_prompt(doc.title, p.text),
                P.UnanswerableItem,
                "low",
            )  # fmt: skip
        )
    return reqs, meta


def build_testset(
    docs: list[Document],
    grid: GridConfig,
    backend: Backend,
    retrieve_for_check: Callable[[str], list[str]],
    log: Callable[[str], None] = print,
) -> tuple[list[Question], list[dict]]:
    """Return the final questions and an audit log of every candidate (kept or why dropped)."""
    reqs, meta = candidate_requests(docs, grid)
    log(f"generating {len(reqs)} candidates")
    audit: list[dict] = []
    drafts: list[tuple[str, Question, list[str]]] = []
    for res in backend.run(reqs):
        qtype, psgs = meta[res.tag]
        row = {"tag": res.tag, "qtype": qtype}
        item = res.parsed
        if res.error or not item:
            audit.append({**row, "status": f"error:{res.error}"})
            continue
        # Unanswerable candidates skip the flag: small models set usable=false because the
        # passage does not answer the question, which is the point. The retrieval check
        # below is what filters them.
        if qtype != "unanswerable" and not item["usable"]:
            audit.append({**row, "status": "unusable"})
            continue
        row["question"] = item["question"]
        quotes = (
            [item["evidence_quote"]] if qtype == "factual"
            else [item["evidence_quote_1"], item["evidence_quote_2"]] if qtype == "multi_hop"
            else []
        )  # fmt: skip
        spans = []
        for quote, p in zip(quotes, psgs, strict=False):
            loc = locate_quote(p.doc.text, quote, hint=p.start)
            if loc:
                spans.append(Span(p.doc.doc_id, *loc))
        if len(spans) != len(quotes):
            audit.append({**row, "status": "quote_not_found"})
            continue
        q = Question(
            qid=res.tag, question=item["question"], answer=item.get("answer", ""),
            qtype=qtype, gold_spans=spans,
        )  # fmt: skip
        drafts.append((res.tag, q, quotes))

    checks = []
    for tag, q, quotes in drafts:
        if q.answerable:
            user = P.check_prompt(q.question, q.answer, quotes)
            checks.append(
                _request(
                    tag,
                    grid.llm.judge,
                    P.CHECK_SYSTEM,
                    user,
                    P.QuestionCheck,
                    grid.llm.judge_effort,
                )
            )
        else:
            user = P.answerable_prompt(q.question, retrieve_for_check(q.question))
            checks.append(
                _request(
                    tag,
                    grid.llm.judge,
                    P.CHECK_SYSTEM,
                    user,
                    P.AnswerableCheck,
                    grid.llm.judge_effort,
                )
            )
    log(f"auditing {len(checks)} candidates")
    verdicts = {r.tag: r for r in backend.run(checks)}

    kept: dict[str, list[Question]] = {t: [] for t in TARGETS}
    for tag, q, _ in drafts:
        v = verdicts[tag]
        row = {"tag": tag, "qtype": q.qtype, "question": q.question}
        if v.error or not v.parsed:
            audit.append({**row, "status": f"check_error:{v.error}"})
            continue
        verdict = {k: val for k, val in v.parsed.items() if isinstance(val, bool)}
        if q.answerable:
            failed = [k for k, val in verdict.items() if not val]
        else:
            failed = ["answerable"] if verdict.get("answerable") else []
        if failed:
            audit.append({**row, "status": "rejected:" + ",".join(failed)})
            continue
        audit.append({**row, "status": "kept"})
        kept[q.qtype].append(q)

    return balance_and_split(kept, grid.seed), audit


def balance_and_split(kept: dict[str, list[Question]], seed: int) -> list[Question]:
    rng = random.Random(seed)
    final: list[Question] = []
    for qtype, items in kept.items():
        items = sorted(items, key=lambda q: q.qid)
        rng.shuffle(items)
        items = items[: TARGETS.get(qtype, len(items))]
        n_dev = round(len(items) * DEV_FRACTION)
        for i, q in enumerate(items):
            q.split = "dev" if i < n_dev else "test"
            q.qid = f"{qtype[0]}{i:03d}"
            final.append(q)
    return final
