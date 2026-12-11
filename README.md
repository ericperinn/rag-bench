# rag-bench

**Which RAG configuration actually works, and why do the others fail?**

rag-bench runs every combination of five retrieval design choices on the same corpus and
questions, measures retrieval, generation and final answer quality, and explains its failures
in a Streamlit dashboard.

| Axis | Levels |
|---|---|
| Chunk size | 500 / 1000 / 2000 characters (15% overlap, `RecursiveCharacterTextSplitter`) |
| Embedding model | all-MiniLM-L6-v2, bge-small-en-v1.5, bge-base-en-v1.5, e5-base-v2 |
| Retriever | dense, BM25, hybrid (reciprocal rank fusion via `EnsembleRetriever`) |
| Re-ranker | none, ms-marco-MiniLM-L-6-v2, bge-reranker-base (over the top-20 candidates) |
| Top-k | 3 / 5 / 10 |

That makes about 240 retrieval configurations. All of them are scored for free with local models. The best
ones on the dev split, plus two deliberate baselines ("naive RAG" and "BM25 only"), go on to
answer generation and grading by an LLM judge (Gemini free tier by default; Claude also supported).

## Method

**Corpus.** 58 long English Wikipedia articles on space exploration, frozen in
`data/corpus/documents.jsonl`. They're long because chunk size can only matter when documents are longer
than a chunk. They share one theme on purpose: Apollo 11 and Apollo 13 share most of their vocabulary,
which gives the retrievers realistic distractors.

**Testset.** About 150 synthetic questions written by an LLM (gemini-3.8-flash by default) from sampled passages:
factual (~60%), multi-hop across two passages (~25%) and unanswerable (~15%, to test whether
the system knows when to say "I don't know"). Each answerable question has **gold evidence
spans**: character offsets of a verbatim quote, located in the source text. A candidate whose
quote cannot be found is dropped. A second model audits every candidate (is it standalone,
supported, unambiguous?). An unanswerable candidate is dropped when retrieval finds passages
that answer it. `scripts/review.py questions` lets a person reject more. Every decision is logged in
`data/testset/audit.jsonl`.

**Relevance without per-config labels.** A chunk is relevant when it covers at least half of
a gold span (or at least half of the chunk lies inside one). Chunks keep their character offsets, so the same
labels work for any chunk size.

**Retrieval metrics.** Hit@k, Recall@k, Precision@k, MRR@k and nDCG@k. Recall and nDCG count
each gold span once, at the first chunk that covers it. Otherwise small overlapping chunks would get
credit for redundancy. Also tracked: context tokens sent to the LLM, and latency.

**Generation metrics.** An LLM judge (gemini-3.8-flash by default, structured outputs) grades each
answer against the reference (correct / partial / incorrect). It splits the answer into claims
and checks each claim against the retrieved context (faithfulness), detects abstentions and
rates relevance. Token F1 is a judge-free sanity check. Before you trust the judge, compare it
with blind human grades (`scripts/review.py answers`). The dashboard reports Cohen's kappa.

**Error taxonomy.** Each answer gets one root cause:

| Type | Meaning |
|---|---|
| `retrieval_miss` | the gold evidence was not in the context |
| `generation_error` | the evidence was there, the answer was still wrong |
| `hallucination` | wrong, with claims the context does not support |
| `false_abstention` | "I don't know" although the evidence was retrieved |
| `missed_abstention` | answered a question the corpus cannot answer |

**Statistics.** Configs are chosen on the **dev** split (2/3) and reported on the held-out
**test** split (1/3), so the headline number is not overfit to the benchmark. Every mean comes
with a 95% bootstrap CI, and comparisons against baselines use a paired bootstrap on the same
questions.

## Reproduce

```bash
uv sync
uv run pytest                                  # offline, about 10 s

uv run rag-bench fetch-corpus                  # optional: the snapshot is already committed
uv run python scripts/precompute_embeddings.py # optional: warms the embedding cache (CPU, slow)

# GEMINI_API_KEY from a project WITHOUT billing = free tier (default). Claude: ANTHROPIC_API_KEY
uv run rag-bench build-testset                 # free tier: $0, paced; re-run to resume
uv run python scripts/review.py questions      # optional human pass

uv run rag-bench run-retrieval                 # all configs, local models, no API cost
uv run rag-bench run-generation                # free tier: $0; may span days of quota
uv run python scripts/review.py answers        # human grades to validate the judge

uv run rag-bench publish                       # copy small result tables to results/published/
uv run streamlit run dashboard/Overview.py
```

API calls go through the provider's batch API (half price) by default. Pass `--mode sync` for
faster turnaround. Every response is cached in `cache/llm.sqlite`, so re-runs are free. The
generator (default `gemini-3.1-flash-lite`), the judge and their thinking levels are set in
`configs/grid.yaml`. Model names route by prefix: `claude-*` to the Anthropic API, `gemini-*` to Gemini.

Try one configuration interactively:

```bash
uv run rag-bench ask "Who commanded Apollo 13?" --config "c1000|bge-small|hybrid|bge-reranker|k5"
```

## Layout

```
configs/            grid.yaml (experiment axes, models, prices), topics.yaml (corpus)
data/               corpus snapshot and testset
src/rag_bench/      chunking, retrieval/, relevance, metrics/, llm/, testset, experiment,
                    generation, analysis, pipeline (one config as a LangChain chain), cli
dashboard/          Streamlit app (Overview + Retrieval, Generation, Errors, Judge pages)
scripts/            embedding warm-up, human review
results/            run outputs (git-ignored), results/published/ is committed for the dashboard
```

## Results

See [CONCLUSIONS.md](CONCLUSIONS.md) and the dashboard.
