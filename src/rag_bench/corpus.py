"""Download the Wikipedia articles listed in configs/topics.yaml and freeze them as JSONL.

The snapshot is committed to the repo so every run of the benchmark sees the same text:
the gold evidence spans in the testset are character offsets into these documents.
"""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import yaml

from rag_bench.paths import CONFIGS, CORPUS_FILE
from rag_bench.schema import Document, write_jsonl

USER_AGENT = "rag-bench/0.1 (research benchmark; https://www.mediawiki.org/wiki/API:Etiquette)"
TRAILING_SECTIONS = {
    "see also",
    "notes",
    "references",
    "citations",
    "sources",
    "bibliography",
    "further reading",
    "external links",
    "footnotes",
    "works cited",
}
HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$", re.MULTILINE)


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def clean_extract(text: str) -> str:
    """Cut reference-style trailing sections, turn wiki headings into plain lines."""
    for match in HEADING.finditer(text):
        if match.group(2).strip().lower() in TRAILING_SECTIONS:
            text = text[: match.start()]
            break
    text = HEADING.sub(lambda m: m.group(2), text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_article(client: httpx.Client, api: str, title: str) -> Document:
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "prop": "extracts|info",
        "inprop": "url",
        "explaintext": "1",
        "exsectionformat": "wiki",
        "redirects": "1",
        "titles": title,
    }
    resp = client.get(api, params=params)
    resp.raise_for_status()
    page = resp.json()["query"]["pages"][0]
    if page.get("missing"):
        raise ValueError(f"Wikipedia page not found: {title!r}")
    return Document(
        doc_id=slugify(page["title"]),
        title=page["title"],
        url=page["fullurl"],
        text=clean_extract(page["extract"]),
    )


def fetch_corpus(topics_file: Path | None = None, out: Path = CORPUS_FILE) -> list[Document]:
    topics = yaml.safe_load((topics_file or CONFIGS / "topics.yaml").read_text(encoding="utf-8"))
    docs: list[Document] = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30) as client:
        for title in topics["titles"]:
            doc = fetch_article(client, topics["source"], title)
            if len(doc.text) < topics.get("min_chars", 0):
                print(f"skip (too short, {len(doc.text)} chars): {title}")
                continue
            docs.append(doc)
            print(f"ok  {len(doc.text):>7} chars  {doc.title}")
    write_jsonl(out, (d.__dict__ for d in docs))
    return docs
