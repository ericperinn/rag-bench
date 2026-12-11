"""Filesystem layout, rooted at the project directory (or RAG_BENCH_ROOT)."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("RAG_BENCH_ROOT", Path(__file__).resolve().parents[2]))
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
CORPUS_FILE = DATA / "corpus" / "documents.jsonl"
TESTSET_DIR = DATA / "testset"
TESTSET_FILE = TESTSET_DIR / "questions.jsonl"
HUMAN_LABELS_FILE = TESTSET_DIR / "human_labels.jsonl"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
