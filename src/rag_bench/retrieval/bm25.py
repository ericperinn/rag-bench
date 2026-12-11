"""Sparse retrieval with LangChain's BM25Retriever (rank_bm25 Okapi BM25)."""

from __future__ import annotations

import re

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document as LCDocument

TOKEN = re.compile(r"[a-z0-9]+")
# A short English stopword list. The default preprocessing is str.split, which keeps
# case and punctuation ("Moon," != "moon") and would make BM25 look worse than it is.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "how",
        "did",
        "do",
        "does",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def build_bm25(docs: list[LCDocument], k: int) -> BM25Retriever:
    return BM25Retriever.from_documents(docs, k=k, preprocess_func=tokenize)
