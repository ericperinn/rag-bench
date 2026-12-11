"""Typed view of configs/grid.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from rag_bench.paths import CONFIGS


@dataclass(frozen=True)
class EmbeddingSpec:
    name: str
    model: str
    query_prefix: str = ""
    passage_prefix: str = ""


@dataclass(frozen=True)
class RerankerSpec:
    name: str
    model: str | None = None


@dataclass(frozen=True)
class LLMSettings:
    generator: str
    generator_effort: str
    judge: str
    judge_effort: str
    testset_model: str
    testset_effort: str
    prices: dict[str, tuple[float, float]]
    mode: str = "batch"
    free_tier: bool = False
    rpm: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class GridConfig:
    chunk_sizes: list[int]
    chunk_overlap: float
    embeddings: list[EmbeddingSpec]
    retrievers: list[str]
    hybrid_weights: tuple[float, float]
    rerankers: list[RerankerSpec]
    candidates: int
    top_k: list[int]
    baselines: dict[str, dict]
    finalists: int
    llm: LLMSettings
    seed: int = 13
    raw: dict = field(default_factory=dict, repr=False)

    def embedding(self, name: str) -> EmbeddingSpec:
        return next(e for e in self.embeddings if e.name == name)

    def reranker(self, name: str) -> RerankerSpec:
        return next(r for r in self.rerankers if r.name == name)


def load_grid(path: Path | None = None) -> GridConfig:
    raw = yaml.safe_load((path or CONFIGS / "grid.yaml").read_text(encoding="utf-8"))
    llm = raw["llm"]
    return GridConfig(
        chunk_sizes=list(raw["chunking"]["sizes"]),
        chunk_overlap=float(raw["chunking"]["overlap"]),
        embeddings=[EmbeddingSpec(**e) for e in raw["embeddings"]],
        retrievers=list(raw["retrievers"]),
        hybrid_weights=tuple(raw["hybrid_weights"]),
        rerankers=[RerankerSpec(**r) for r in raw["rerankers"]],
        candidates=int(raw["candidates"]),
        top_k=list(raw["top_k"]),
        baselines=dict(raw.get("baselines", {})),
        finalists=int(raw.get("finalists", 8)),
        llm=LLMSettings(
            generator=llm["generator"],
            generator_effort=llm.get("generator_effort", ""),
            judge=llm["judge"],
            judge_effort=llm.get("judge_effort", ""),
            testset_model=llm["testset_model"],
            testset_effort=llm.get("testset_effort", ""),
            prices={k: tuple(v) for k, v in llm["prices"].items()},
            mode=llm.get("mode", "batch"),
            free_tier=bool(llm.get("free_tier", False)),
            rpm={k: float(v) for k, v in (llm.get("rpm") or {}).items()},
        ),
        seed=int(raw.get("seed", 13)),
        raw=raw,
    )
