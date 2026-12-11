"""One configuration as a plain LangChain RAG pipeline, for interactive use (`rag-bench ask`).

The benchmark itself runs the same components in experiment.py, with caching layered on top.
"""

from __future__ import annotations

from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.retrievers import BaseRetriever

from rag_bench.chunking import split_documents, to_langchain
from rag_bench.config import GridConfig, load_grid
from rag_bench.experiment import NO_RERANKER, RetrievalConfig
from rag_bench.llm import prompts as P
from rag_bench.llm.cache import ResponseCache
from rag_bench.llm.client import CachedBackend, LLMRequest, anthropic_sender
from rag_bench.paths import CACHE, CORPUS_FILE
from rag_bench.retrieval.bm25 import build_bm25
from rag_bench.retrieval.dense import DenseRetriever, Embedder, cached_embeddings
from rag_bench.retrieval.hybrid import build_hybrid
from rag_bench.schema import load_documents


def build_retriever(cfg: RetrievalConfig, grid: GridConfig) -> BaseRetriever:
    chunks = split_documents(load_documents(CORPUS_FILE), cfg.chunk_size, grid.chunk_overlap)
    lc_docs = to_langchain(chunks)
    depth = grid.candidates if cfg.reranker != NO_RERANKER else cfg.top_k
    retriever: BaseRetriever
    if cfg.retriever == "bm25":
        retriever = build_bm25(lc_docs, k=depth)
    else:
        spec = grid.embedding(cfg.embedding)
        embedder = Embedder(spec)
        matrix = cached_embeddings(
            CACHE / "embeddings" / str(cfg.chunk_size) / f"{spec.name}.npy",
            [c.text for c in chunks],
            embedder.embed_passages,
        )
        retriever = DenseRetriever(docs=lc_docs, matrix=matrix, embedder=embedder, k=depth)
        if cfg.retriever == "hybrid":
            retriever = build_hybrid(build_bm25(lc_docs, k=depth), retriever, grid.hybrid_weights)
    if cfg.reranker != NO_RERANKER:
        model = HuggingFaceCrossEncoder(model_name=grid.reranker(cfg.reranker).model)
        retriever = ContextualCompressionRetriever(
            base_compressor=CrossEncoderReranker(model=model, top_n=cfg.top_k),
            base_retriever=retriever,
        )
    return retriever


def answer(question: str, config_id: str) -> dict:
    grid = load_grid()
    cfg = RetrievalConfig.from_id(config_id)
    docs = build_retriever(cfg, grid).invoke(question)[: cfg.top_k]
    request = LLMRequest(
        tag="ask",
        params={
            "model": grid.llm.generator,
            "max_tokens": 4000,
            "system": P.GENERATION_SYSTEM,
            "messages": [
                {
                    "role": "user",
                    "content": P.generation_prompt(question, [d.page_content for d in docs]),
                }
            ],
            "output_config": {"effort": grid.llm.generator_effort},
        },
    )
    backend = CachedBackend(ResponseCache(CACHE / "llm.sqlite"), anthropic_sender("sync"))
    result = backend.run([request])[0]
    return {"documents": docs, "answer": result.error or result.text}
