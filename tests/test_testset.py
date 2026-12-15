from dataclasses import replace

from rag_bench.config import load_grid
from rag_bench.llm.cache import ResponseCache
from rag_bench.llm.client import CachedBackend
from rag_bench.testset import build_testset, locate_quote, passages


def test_locate_quote_exact_and_normalized():
    text = "Armstrong said: “That’s one small step for man.”  Then  he walked."
    assert locate_quote(text, "Then  he walked.") == (text.index("Then"), len(text))
    start, end = locate_quote(text, '"That\'s one small step for man."')
    assert text[start:end].startswith("That")
    assert locate_quote(text, "a sentence that is not there at all") is None


def test_passages_are_paragraph_aligned(docs):
    for p in passages(docs[0]):
        assert len(p.text) >= 1200
        assert p.text == docs[0].text[p.start : p.end]


def fake_sender(requests):
    """Answer every testset prompt with a well-formed item quoting the passage."""
    import json
    import re

    out = {}
    for r in requests:
        user = r.user
        system = r.system
        if "audit" in system:
            body = (
                {"answerable": False}
                if "Do these passages" in user
                else {"standalone": True, "answer_supported": True, "unambiguous": True}
            )
        else:
            bodies = re.findall(r"<passage(?:_\d)?>(.*?)</passage", user, re.S)
            sentences = [re.findall(r"[A-Z][^.\n]{20,200}\.", b)[0] for b in bodies]
            body = {
                "usable": True,
                "question": "What is it?",
                "answer": "It.",
                "evidence_quote": sentences[0],
                "evidence_quote_1": sentences[0],
                "evidence_quote_2": sentences[-1],
            }
        out[r.key] = {"text": json.dumps(body), "input_tokens": 1, "output_tokens": 1,
                      "stop_reason": "end_turn"}  # fmt: skip
    return out


def test_build_testset_with_fake_llm(docs, tmp_path):
    grid = replace(load_grid(), seed=1)
    big_docs = [replace(d, text=d.text * 4) for d in docs]  # need 4+ passages per doc
    backend = CachedBackend(ResponseCache(tmp_path / "llm.sqlite"), fake_sender)
    questions, audit = build_testset(
        big_docs, grid, backend, retrieve_for_check=lambda q: ["x"], log=lambda _: None
    )
    assert questions
    assert {q.qtype for q in questions} == {"factual", "multi_hop", "unanswerable"}
    for q in questions:
        for span in q.gold_spans:
            doc = next(d for d in big_docs if d.doc_id == span.doc_id)
            assert len(doc.text[span.start : span.end]) > 15
    assert any(a["status"] == "kept" for a in audit)
    assert {q.split for q in questions} == {"dev", "test"}


def test_rejection_names_the_failed_criteria(docs, tmp_path):
    import json

    def sender(requests):
        out = fake_sender(requests)
        for r in requests:
            if "audit" in r.system and "Do these passages" not in r.user:
                body = {"analysis": "Two answers fit.", "standalone": True,
                        "answer_supported": True, "unambiguous": False}  # fmt: skip
                out[r.key]["text"] = json.dumps(body)
        return out

    grid = replace(load_grid(), seed=1)
    big_docs = [replace(d, text=d.text * 4) for d in docs]
    backend = CachedBackend(ResponseCache(tmp_path / "llm.sqlite"), sender)
    questions, audit = build_testset(
        big_docs, grid, backend, retrieve_for_check=lambda q: ["x"], log=lambda _: None
    )
    statuses = {a["status"] for a in audit if a["qtype"] != "unanswerable"}
    assert statuses == {"rejected:unambiguous"}
    assert {q.qtype for q in questions} == {"unanswerable"}


def test_unanswerable_ignores_usable_flag(docs, tmp_path):
    import json

    def sender(requests):
        out = fake_sender(requests)
        for r in requests:
            if "NOT answer" in r.user:
                out[r.key]["text"] = json.dumps({"usable": False, "question": "What?"})
        return out

    grid = replace(load_grid(), seed=1)
    big_docs = [replace(d, text=d.text * 4) for d in docs]
    backend = CachedBackend(ResponseCache(tmp_path / "llm.sqlite"), sender)
    questions, _ = build_testset(
        big_docs, grid, backend, retrieve_for_check=lambda q: ["x"], log=lambda _: None
    )
    assert any(q.qtype == "unanswerable" for q in questions)
