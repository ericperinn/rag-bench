# rag-bench

**Which RAG configuration actually works, and why do the others fail?**

rag-bench is a laboratory for Retrieval-Augmented Generation. It builds every combination of five
design choices (chunk size, embedding model, BM25 / vector / hybrid search, re-ranker and top-k),
runs all of them on the same documents and questions, and measures three things: did the search
find the right evidence, did the model answer correctly, and *when it failed, whose fault was it*.
Everything ends up in an interactive dashboard, including a page where you can ask your own
question and watch each step of the pipeline run.

> **New to RAG?** [docs/GUIDE.md](docs/GUIDE.md) explains every technique, metric (with worked
> examples) and design decision in this project, from the ground up.

![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1c3c3c)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-ff4b4b)
![Runs locally for free](https://img.shields.io/badge/LLM-local%20Ollama%20%7C%20Gemini%20%7C%20Claude-00b894)
![Tests](https://img.shields.io/badge/tests-pytest-0a9edc)

![Asking the RAG a question: each pipeline step runs live, then the answer and its provenance graph appear](docs/images/ask-demo.gif)

<sub>The **Ask** page: the question goes through keyword search, vector search, fusion, re-ranking
and context selection, and a local LLM writes the answer. The graph shows which chunks reached the
answer and which were cut along the way. ([MP4 version](docs/images/ask-demo.mp4))</sub>

---

## Contents

- [Key findings](#key-findings)
- [RAG in two minutes](#rag-in-two-minutes)
- [What is being compared](#what-is-being-compared)
- [A worked example](#a-worked-example-the-ask-page)
- [The dashboard](#the-dashboard)
- [Metrics, explained](#metrics-explained)
- [Method](#method)
- [Run it yourself](#run-it-yourself)
- [Engineering notes](#engineering-notes)
- [Project layout](#project-layout)
- [Limitations](#limitations)
- [Full guide: techniques, metrics and decisions](docs/GUIDE.md)

---

## Key findings

Full run: 88 synthetic questions, 243 retrieval configs and 5 finalists answering with a local
4B model. Total API cost: $0. Configs were **picked on dev and reported on the held-out test split**.
Details, confidence intervals and caveats are in [CONCLUSIONS.md](CONCLUSIONS.md).

| Test split | Recall@k | nDCG@k | Answer correctness | Faithfulness | Context tokens |
|---|---:|---:|---:|---:|---:|
| **Naive RAG** (1000-char chunks, MiniLM, vector only, no re-ranker, top-5) | 0.75 | 0.67 | 0.91 | 0.80 | ~950 |
| **BM25 only** (keyword search, no re-ranker, top-5) | 0.73 | 0.65 | 0.88 | 0.79 | ~930 |
| **Best on dev** (1000-char chunks, bge-base, vector, MiniLM re-ranker, top-10) | **0.94** | **0.82** | **0.98** | **0.88** | ~1860 |

Retrieval gains are statistically clear: nDCG +0.15 [+0.03, +0.27] and recall +0.19 [+0.04, +0.33]
over naive RAG, paired on the same questions. Answer gains (+0.07) point the same way, but with 28
test questions the interval still crosses zero.

How much each design choice moved retrieval quality (mean nDCG@k on dev over every other setting):

| Choice | Worst → best | Gain |
|---|---|---:|
| **Chunk size** | 500: 0.78 → 2000: 0.82 → 1000: 0.84 | **+0.06** |
| **Re-ranker** | bge-reranker: 0.78 → none: 0.81 → MiniLM: 0.86 | +0.05 |
| **Retriever** | vector: 0.80 → hybrid: 0.83 → BM25: 0.84 | +0.05 |
| **Top-k** | 3 chunks: 0.79 → 10 chunks: 0.83 | +0.04 |
| **Embedding model** | MiniLM: 0.80 → bge-base: 0.82 | +0.02 |

What the numbers say:

1. **Better search fixes the failures that matter.** The baselines' errors were mostly *retrieval
   misses*, where the evidence never reached the LLM. The best config almost never misses, and its
   remaining errors are the small LLM mixing up facts. Next time, the money goes to the model, not
   the search.
2. **The bigger re-ranker lost.** `bge-reranker-base` (278 M parameters) did worse than no re-ranker,
   while the 22 M-parameter MiniLM cross-encoder was the best upgrade, at 1/6 of the latency. The
   synthetic questions reuse their passage's words, which suits a re-ranker trained on web search
   queries. On multi-hop questions, which need more than word matching, bge-reranker was the best.
   **Leaderboards don't replace measuring on your own data.**
3. **Chunk size mattered more than the embedding model.** Swapping between four embedding models
   moved nDCG by 0.02; picking the wrong chunk size cost 0.06.
4. **More context costs more.** Top-10 doubles the tokens sent to the LLM. On the Pareto front,
   `BM25 + MiniLM re-ranker + top-5` keeps nearly all the quality for half the tokens.
5. **Small benchmarks lie.** On the 22-question demo run, 1000-char chunks came out *worst*. With
   4× more questions they came out *best*. That's why everything here has confidence intervals.

---

## RAG in two minutes

A language model only knows what it saw in training, and it guesses when it doesn't know.
**RAG** fixes this by first **searching** a document collection for relevant passages, then asking
the model to **answer using only those passages**. If the search fails, the best model in the world
can't answer correctly, which is why most of this project is about measuring the search.

```mermaid
flowchart LR
    Q([Question]) --> B[Keyword search<br/>BM25]
    Q --> V[Vector search<br/>embedding model]
    B --> F[Fusion<br/>reciprocal rank fusion]
    V --> F
    F -->|top 20 candidates| R[Re-ranker<br/>cross-encoder]
    R -->|top k| C[Context<br/>numbered passages]
    C --> L[LLM]
    L --> A([Answer with citations])

    D[(58 Wikipedia articles)] -.->|split into chunks| B
    D -.->|split + embed| V
```

| Step | What it does | Implemented with |
|---|---|---|
| **Chunking** | Cuts long articles into pieces the search can return | LangChain `RecursiveCharacterTextSplitter` |
| **Keyword search (BM25)** | Scores chunks by shared words, weighting rare words higher | LangChain `BM25Retriever` |
| **Vector search** | Turns text into vectors that encode *meaning*; finds the nearest chunks | `HuggingFaceEmbeddings` + exact cosine search in NumPy |
| **Fusion** | Merges both rankings; a chunk ranked well by either list rises | LangChain `EnsembleRetriever` (weighted RRF) |
| **Re-ranker** | A slower, more accurate model rereads question + chunk together and scores 0–1 | `HuggingFaceCrossEncoder` + `CrossEncoderReranker` |
| **Generation** | The LLM answers from the numbered passages, or says it can't | Ollama (local), Gemini or Claude |

---

## What is being compared

| Axis | Levels | Why it matters |
|---|---|---|
| Chunk size | 500 / 1000 / 2000 characters (15% overlap) | Small chunks are precise but can cut an answer in half; big ones keep context but dilute the match |
| Embedding model | all-MiniLM-L6-v2, bge-small-en-v1.5, bge-base-en-v1.5, e5-base-v2 | How well "meaning" is captured, against model size and speed |
| Retriever | vector (dense), BM25, hybrid | Exact words against meaning, or both |
| Re-ranker | none, ms-marco-MiniLM-L-6-v2, bge-reranker-base | Whether a second, more careful pass is worth its latency |
| Top-k | 3 / 5 / 10 chunks sent to the LLM | Recall against cost and noise in the prompt |

That's **~240 retrieval configurations** (BM25 doesn't use an embedding model, so it's deduplicated).
All of them are scored with local models at no cost. The 3 best on the dev split, plus two
deliberate baselines (**naive RAG** and **BM25 only**), go on to answer generation and grading.

---

## A worked example: the Ask page

Question: *"What was the main goal of the Voyager program?"*. Config: 500-char chunks, hybrid
search, MiniLM, bge-reranker, top-10.

> **Answer:** The main goal of the Voyager program was to study the outer planets and eventually
> explore interstellar space beyond the Sun's heliosphere.

**Provenance graph.** Read it left to right: the question feeds both searches (orange = keyword,
blue = vector). Each chunk they found is a node; **green** chunks were sent to the LLM, **grey** ones
were found but cut by fusion, the re-ranker or top-k. Links into **Answer** show which chunks the
answer actually drew from.

![Provenance graph: question → BM25 and vector search → chunks → answer](docs/images/ask-graph.png)

**Chunks and scores.** The same story as a table. Look at the first row: `voyager-2:500:9` was
ranked **#1 by both searches**, but the re-ranker scored it **0.009** and dropped it. It mentions
Voyager many times, but it describes the probe's trajectory, not the program's goal. Meanwhile
`voyager-2:500:1` (re-ranker 0.998) and `voyager-1:500:0` made it in, and the answer overlaps
64% with each. That's the re-ranker earning its keep, in one row.

![Chunks with their BM25 rank, vector rank, fused rank, re-ranker score and overlap with the answer](docs/images/ask-chunks.png)

**Timeline.** How long each component took (log scale). Search and fusion take milliseconds; the
re-ranker takes ~2.5 s on CPU and the local LLM ~10–15 s on a mid-range GPU.

![Timeline of each pipeline step](docs/images/ask-timeline.png)

The **Prompt sent** tab shows the exact prompt the LLM received, so nothing is hidden.

---

## The dashboard

`uv run streamlit run dashboard/Overview.py` opens six pages:

| Page | Question it answers |
|---|---|
| **Overview** | What's the best config, how much better than the baselines is it, and which factor mattered most? |
| **Ask** | What happens, step by step, when I ask a question? (above) |
| **Retrieval** | How does each factor affect search quality? How do factors interact? Which configs are worth their cost? |
| **Generation** | Do better search scores turn into more correct, more faithful answers? |
| **Errors** | When an answer is wrong, why? Drill down into any question: retrieved chunks with the gold evidence highlighted, the answer and the judge's verdict |
| **Judge** | Can we trust the LLM judge? Agreement with human grades (Cohen's kappa), confusion matrix, disagreements |

### Retrieval

![Retrieval page: effect of each factor with confidence intervals, chunk size × embedding heatmap, re-ranker × top-k, and the quality-vs-cost Pareto front](docs/images/retrieval.png)

- **Effect of each factor.** Each dot is the mean over every config that shares that level, with a
  95% confidence interval. If two intervals overlap, there's no clear winner.
- **Chunk size × embedding.** The heatmap shows whether the best chunk size depends on the model.
- **Re-ranker × top-k.** The re-ranker helps most when you can only afford a few chunks (k=3).
- **Quality vs cost.** Every config is a dot; the dotted **Pareto front** marks the configs no other
  config beats on both quality and context tokens. Only those are sensible choices for a given budget.

### Overview

![Overview page: headline numbers, what moved retrieval quality, finalists vs baselines](docs/images/overview.png)

### Generation

![Generation page: answer correctness and faithfulness per finalist, abstention, and retrieval quality vs answer quality](docs/images/generation.png)

- **Abstention.** Every finalist said "I don't know" on the unanswerable questions. The baselines
  also said it on 17% of *answerable* test questions, because their 5 chunks missed the evidence.
- **Retrieval vs answers.** One dot per finalist. Better retrieval goes with better answers, except
  BM25 + re-ranker, which retrieves well but answers worse. Its ten chunks may distract the small model.

### Errors

![Errors page: root cause of every answer per config, and a drill-down into one answer with the gold evidence highlighted](docs/images/errors.png)

The stacked bars give one root cause per answer. Below them, any answer can be opened: the judge's
verdict and claims, then every retrieved chunk with the **gold evidence highlighted**. The case shown
is an honest one: the judge flagged "Lockheed built the spacecraft" as unsupported, although the
highlighted chunk says "built by Lockheed Martin". **The judge makes mistakes too.** That's why the
Judge page compares it with human grades.


---

## Metrics, explained

### Retrieval: did the search find the evidence?

Every test question comes with **gold evidence**: the exact passage(s) that answer it.

| Metric | Plain-language meaning | Example (top-5) |
|---|---|---|
| **Hit@k** | Was *any* gold passage among the k chunks? (yes = 1, no = 0) | gold at rank 4 → 1 |
| **Recall@k** | What fraction of the gold passages were found? Matters for multi-hop questions that need two passages | found 1 of 2 → 0.5 |
| **Precision@k** | What fraction of the k chunks were useful? | 1 useful of 5 → 0.2 |
| **MRR** | How high was the *first* gold chunk? 1 / rank | rank 1 → 1.0, rank 2 → 0.5, rank 4 → 0.25 |
| **nDCG@k** | Like MRR but counts *every* gold chunk, discounting lower positions. **The headline metric** | |

Also tracked: **context tokens** (what the LLM would pay to read) and **latency** per step.

### Generation: was the answer good?

An LLM judge grades every answer with structured output:

| Metric | Meaning |
|---|---|
| **Correctness** | Matches the reference answer? correct (1) / partial (0.5) / incorrect (0) |
| **Faithfulness** | The judge splits the answer into claims and checks each against the retrieved passages. Unsupported claims = **hallucination** |
| **Relevance** | Does it address the question? |
| **Abstention** | On questions the corpus *can't* answer, did it say "I don't know"? |
| **Token F1** | Word overlap with the reference. A judge-free sanity check |

### Error taxonomy: whose fault was it?

Every answer gets exactly one root cause. This tells you **where to invest**: if most failures are
retrieval misses, a bigger LLM won't help.

| Type | Meaning | Fix lives in |
|---|---|---|
| `correct` | | |
| `retrieval_miss` | The gold evidence never reached the LLM | search |
| `generation_error` | The evidence was there; the answer was still wrong | prompt / model |
| `hallucination` | Wrong, with claims the context does not support | prompt / model |
| `false_abstention` | Said "I don't know" although the evidence was there | prompt |
| `missed_abstention` | Answered a question the corpus cannot answer | prompt / model |

### Statistics: is the difference real?

- **95% bootstrap confidence intervals** on every mean: the range the true value probably lies in.
- **Paired bootstrap** against each baseline on the *same* questions. If the interval of the
  difference crosses zero, the dashboard calls it a **statistical tie**.
- **Dev / test split** (2/3, 1/3): configs are *chosen* on dev and *reported* on test, so the
  headline number isn't tuned to the questions it's measured on.
- **Judge validation:** human grades on a sample (`scripts/review.py answers`), compared with the
  judge through **Cohen's kappa**. Above ~0.6 means substantial agreement.

---

## Method

<details>
<summary><b>Corpus</b>: 58 long Wikipedia articles on one theme</summary>

58 English Wikipedia articles on space exploration (2.2 M characters), downloaded once through
the MediaWiki API and frozen in `data/corpus/documents.jsonl`. They're **long** because chunk size
can only matter when documents are longer than a chunk. They share **one theme** on purpose:
Apollo 11 and Apollo 13 share most of their vocabulary, which gives the retrievers realistic
distractors.
</details>

<details>
<summary><b>Testset</b>: synthetic questions with verified evidence spans</summary>

An LLM writes candidate questions from sampled passages:

- **factual** (~60%): one passage answers it
- **multi-hop** (~25%): needs two passages
- **unanswerable** (~15%): looks plausible, but the corpus can't answer it (tests abstention)

Each answerable question carries a **verbatim quote**. It's located in the source text to get
character offsets, and a candidate whose quote can't be found is dropped. A second pass audits
every candidate (standalone? supported? unambiguous?). An unanswerable candidate is dropped when
retrieval finds passages that answer it. `scripts/review.py questions` lets a person reject
more. Every decision is logged in `data/testset/audit.jsonl`.
</details>

<details>
<summary><b>Relevance without labelling each config</b>: span overlap</summary>

Gold evidence is stored as character offsets, `(doc_id, start, end)`. Chunks keep their offsets
too (`add_start_index=True`, verified against the source text). A chunk is **relevant** when it
covers ≥ 50% of a gold span, or when ≥ 50% of the chunk lies inside one. The same labels work
for 500-, 1000- and 2000-character chunks, so configs with different chunkings are compared
fairly without hand-labelling anything per config. Recall and nDCG count each gold span once, at
the first chunk that covers it, so small overlapping chunks get no credit for redundancy.

```
source text   ─────────[=====gold span=====]──────────────
500 chunks    |  c1  |  c2  |  c3  |  c4  |  c5  |         c2, c3, c4 relevant (mostly inside the span)
2000 chunk    |              c1                 |          relevant (covers ≥ 50% of the span)
```
</details>

---

## Run it yourself

**Requirements:** [uv](https://docs.astral.sh/uv/), Python 3.12 and, for answer generation,
[Ollama](https://ollama.com) (free, local). The retrieval benchmark runs entirely on CPU with no API.

```bash
uv sync
uv run pytest                                   # offline, ~10 s

# Local LLM (default): free, ~4 GB of RAM/VRAM
ollama pull qwen3:4b-instruct

# Explore the published results right away
uv run streamlit run dashboard/Overview.py      # → http://localhost:8501

# Or ask from the terminal
uv run rag-bench ask "Who commanded Apollo 13?" --config "c1000|bge-small|hybrid|bge-reranker|k5"
```

Full benchmark (resumable: re-run any step after an interruption and it continues where it stopped):

```bash
bash scripts/run_all.sh                          # all four steps below, logged to results/main/run.log

uv run rag-bench build-testset                   # generate + audit the questions
uv run rag-bench run-retrieval --run main        # ~240 configs, local models
uv run rag-bench run-generation --run main       # answers + LLM judge on the finalists
uv run rag-bench publish --run main              # small tables to results/published/
```

Optional steps:

```bash
uv run python scripts/precompute_embeddings.py   # warm the embedding cache
uv run python scripts/review.py questions        # human pass over the testset
uv run python scripts/review.py answers          # human grades to validate the judge
uv run --no-project --with playwright --with pillow python scripts/capture_screenshots.py  # README images
```

**Switching LLMs.** Models are set in `configs/grid.yaml` and routed by name:

| Prefix | Provider | Credentials |
|---|---|---|
| `ollama/…` | local Ollama (default: `ollama/qwen3:4b-instruct`) | none |
| `gemini-…` | Google Gemini (free tier supported, with rate pacing) | `GEMINI_API_KEY` |
| `claude-…` | Anthropic Claude (batch API at half price) | `ANTHROPIC_API_KEY` |

Paid providers print a cost estimate and ask before spending anything (`--yes` skips the prompt).

---

## Engineering notes

- **Everything is cached.** Embeddings are stored as `.npy` files keyed by a fingerprint of the
  model and chunking. Re-ranker scores and every LLM response are cached too (SQLite, keyed by a
  hash of the request). Re-running analyses or the dashboard costs nothing. Failed calls are never
  cached.
- **Resumable long runs.** Responses are saved in slices of 8, so an interrupted multi-hour run
  loses seconds of work, not hours.
- **One provider-neutral LLM layer.** `LLMRequest` → cache → provider sender (Ollama, Gemini sync
  with pacing and retry, Claude batches). Swapping models is a config change.
- **Retrieval is layered for speed.** Exact NumPy cosine search (no ANN noise in the comparison).
  The re-ranker runs once over the top-20 candidates, and top-k is just a cut. That's how ~240
  configs fit on a CPU.
- **LangChain where it adds value.** Splitters, `BM25Retriever`, `EnsembleRetriever`,
  `CrossEncoderReranker` + `ContextualCompressionRetriever` (see `src/rag_bench/pipeline.py`).
  The Ask page re-implements the same steps with tracing so every intermediate score is visible.
- **Tested.** Metrics against hand-computed values, chunk offsets against the source text, span
  relevance, RRF, cache keys, bootstrap reproducibility, and an end-to-end run with a fake LLM.

---

## Project layout

```
configs/            grid.yaml (axes, models, prices), topics.yaml (corpus)
data/               corpus snapshot and testset
src/rag_bench/
  chunking.py       splitter with verified character offsets
  retrieval/        dense, bm25, hybrid, rerank
  relevance.py      span-overlap relevance labels
  metrics/          retrieval, generation, stats (bootstrap, kappa)
  llm/              provider-neutral client, SQLite cache, prompts and schemas
  testset.py        question generation, quote location, audit, dev/test split
  experiment.py     runs the retrieval grid, writes parquet
  generation.py     answers + judge for the finalists
  analysis.py       factor effects, baselines, Pareto front
  trace.py          step-by-step traced pipeline for the Ask page
  pipeline.py       one config as a LangChain chain
  cli.py            fetch-corpus, build-testset, run-retrieval, run-generation, publish, ask
dashboard/          Streamlit app (Overview + Ask, Retrieval, Generation, Errors, Judge)
scripts/            run_all.sh, embedding warm-up, human review, screenshot capture
tests/              pytest suite (offline)
docs/images/        README screenshots and demo video
```

## Limitations

- **Synthetic questions.** An LLM wrote each one while reading a passage, so they reuse its words.
  That makes search easier than with real users' questions and favours keyword methods. Trust the
  *ranking* of configs more than the absolute scores.
- **Small testset.** There are 88 questions (29 on test), only 13 of them multi-hop, so the
  answer-level differences are not yet significant.
- **One domain, English only.** Conclusions about chunk size and embedding models may not transfer
  to legal contracts or code.
- **Small local LLM.** A 4B model is a realistic budget choice, not a ceiling. Generation scores
  would be higher with a frontier model; the *relative* comparison between retrieval configs is the point.
- **LLM-as-judge** can be wrong, and here the judge is the same 4B model as the generator. The
  Judge page reports agreement with human grades once they are collected (`scripts/review.py answers`).
