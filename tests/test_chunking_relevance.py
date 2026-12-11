from rag_bench.chunking import split_documents
from rag_bench.relevance import covered_spans, covers
from rag_bench.schema import Chunk, Document, Span


def test_chunk_offsets_match_source_text(docs):
    for size in (200, 500):
        chunks = split_documents(docs, size, 0.15)
        by_id = {d.doc_id: d for d in docs}
        assert chunks
        for c in chunks:
            assert by_id[c.doc_id].text[c.start : c.end] == c.text
            assert len(c.text) <= size


def test_chunks_overlap_when_a_paragraph_is_cut():
    # The splitter only carries overlap when it has to cut inside a paragraph.
    long_paragraph = Document("p", "P", "u", " ".join(f"word{i}" for i in range(400)))
    chunks = split_documents([long_paragraph], 300, 0.3)
    assert any(b.start < a.end for a, b in zip(chunks, chunks[1:], strict=False))


def chunk(start, end, doc="d"):
    return Chunk(f"{doc}:{start}", doc, start, end, "x" * (end - start))


def test_covers_requires_half_of_span():
    span = Span("d", 100, 200)
    assert covers(chunk(0, 150), span)  # 50 of 100
    assert not covers(chunk(0, 149), span)  # 49 of 100, chunk mostly outside
    assert covers(chunk(90, 300), span)


def test_small_chunk_inside_long_span_is_relevant():
    span = Span("d", 0, 1000)
    assert covers(chunk(400, 500), span)


def test_other_document_never_covers():
    assert not covers(chunk(0, 500, doc="other"), Span("d", 0, 500))


def test_covered_spans_multi_hop():
    spans = [Span("d", 0, 100), Span("d", 900, 1000), Span("e", 0, 100)]
    assert covered_spans(chunk(0, 1000), spans) == frozenset({0, 1})
