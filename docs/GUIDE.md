# rag-bench guide: techniques, metrics and decisions

This guide explains everything rag-bench does and **why**. It's written for someone who knows
some Python but is new to RAG, so it starts from the basics and builds up. Every number and
formula here matches the code. File references point to where each idea lives.

**Contents**

1. [The problem RAG solves](#1-the-problem-rag-solves)
2. [The pipeline, one technique at a time](#2-the-pipeline-one-technique-at-a-time)
   · [Chunking](#21-chunking) · [Embeddings and vector search](#22-embeddings-and-vector-search)
   · [BM25](#23-bm25-keyword-search) · [Hybrid search and RRF](#24-hybrid-search-and-reciprocal-rank-fusion)
   · [Re-ranking](#25-re-ranking-with-a-cross-encoder) · [Top-k](#26-top-k) · [Generation](#27-generation)
3. [How do we know the right answer?](#3-how-do-we-know-the-right-answer-the-testset)
4. [Retrieval metrics, with a worked example](#4-retrieval-metrics-with-a-worked-example)
5. [Generation metrics and the LLM judge](#5-generation-metrics-and-the-llm-judge)
6. [Error taxonomy](#6-error-taxonomy-whose-fault-was-it)
7. [Statistics: telling a real gain from noise](#7-statistics-telling-a-real-gain-from-noise)
8. [Design decisions and the alternatives rejected](#8-design-decisions-and-the-alternatives-rejected)
9. [Reading the dashboard](#9-reading-the-dashboard)
10. [Glossary](#10-glossary)
11. [Questions you'll be asked about this project](#11-questions-youll-be-asked-about-this-project)

---

## 1. The problem RAG solves

A large language model (LLM) writes fluent text from patterns learned in training. It has two
weaknesses that matter for real products:

- **It doesn't know your data.** Company documents, last week's news and a product manual
  weren't in its training set.
- **It guesses confidently.** When it doesn't know, it often produces a plausible but false answer.
  That's called a **hallucination**.

**Retrieval-Augmented Generation (RAG)** addresses both. Before answering, the system
**retrieves** the passages most likely to contain the answer from a document collection. It
puts them in the prompt and instructs the model to **answer only from them**, or to say it doesn't know.

The key consequence is that **a RAG system is only as good as its retrieval**. If the passage
with the answer never reaches the model, even a perfect model can't answer correctly. That's why
most of rag-bench measures the search, and why it separates "the search failed" from "the
model failed" ([section 6](#6-error-taxonomy-whose-fault-was-it)).

---

## 2. The pipeline, one technique at a time

```
question ──► BM25 ─────┐
                       ├─► fusion (RRF) ─► top 20 ─► re-ranker ─► top k ─► LLM ─► answer
question ──► vectors ──┘
```

Each box below is one axis of the benchmark: rag-bench tries every level of every axis.

### 2.1 Chunking

**What.** Articles are split into pieces ("chunks") of a fixed size. The search returns chunks,
not whole documents. rag-bench uses LangChain's `RecursiveCharacterTextSplitter`, which tries to
cut at paragraph breaks first, then at sentences, then at words, so chunks don't stop mid-word.

**Why it matters.** Chunk size is a trade-off:

| Small chunks (500 chars) | Large chunks (2000 chars) |
|---|---|
| ✅ Precise: the chunk is mostly about one thing, so its match with the question is sharp | ✅ Keep context: the answer and the sentence that explains it stay together |
| ❌ Can cut an answer in half | ❌ Diluted: one relevant sentence among many unrelated ones matches weakly |
| ✅ Cheap to send to the LLM | ❌ Each chunk costs ~4× more tokens |

**Overlap (15%).** Consecutive chunks share 15% of their text, so a sentence on a boundary
appears whole in at least one chunk.

**Levels tested:** 500 / 1000 / 2000 characters. *Code:* `src/rag_bench/chunking.py`.

### 2.2 Embeddings and vector search

**What.** An **embedding model** turns a text into a list of numbers (a vector, e.g. 384 numbers)
that encodes its **meaning**. Texts with similar meaning get vectors that point in similar
directions, even if they share no words. "The landing was aborted" and "they never touched down
on the Moon" end up close together.

**How search works.** Every chunk is embedded once, ahead of time. At query time the question is
embedded, and the chunks are ranked by **cosine similarity**: the cosine of the angle between
the two vectors (1 = same direction, 0 = unrelated).

**Why it matters.** Vector search understands paraphrases and synonyms, but it's fuzzy with exact
identifiers. "Apollo 13" and "Apollo 11" look very similar to an embedding model, and that's a
real problem in a space-exploration corpus.

**Levels tested:**

| Name | Model | Size | Note |
|---|---|---|---|
| minilm | all-MiniLM-L6-v2 | 23 M params, 384 dims | The classic "default" in tutorials: fast and small |
| bge-small | BAAI/bge-small-en-v1.5 | 33 M params, 384 dims | Same size class, trained specifically for retrieval |
| bge-base | BAAI/bge-base-en-v1.5 | 110 M params, 768 dims | Bigger version |
| e5-base | intfloat/e5-base-v2 | 110 M params, 768 dims | Different training recipe, same size as bge-base |

**Prefixes.** bge and e5 were trained with instructions in front of the text (`"query: "` and
`"passage: "` for e5). Leaving them out silently lowers quality, so `configs/grid.yaml` sets
them per model.

*Code:* `src/rag_bench/retrieval/dense.py`.

### 2.3 BM25 (keyword search)

**What.** BM25 is the classic search-engine formula (the "Okapi BM25" family, used by
Elasticsearch and Lucene for decades). It scores a chunk by the question's words it contains,
with three ideas:

1. **Rare words count more (IDF).** "heliosphere" appears in few chunks, so a match is strong
   evidence. "mission" appears everywhere, so it's weak evidence.
2. **Repetition saturates (TF saturation).** A word appearing 10 times isn't 10× better than once.
   The gain flattens out.
3. **Long chunks are penalized (length normalization).** Otherwise long chunks would win just by
   containing more words.

**Why it matters.** BM25 is excellent with names, numbers and rare terms ("Apollo 13",
"Saturn V", "O-ring") and needs no model at all. But it can't match synonyms: a question about
"aborted" won't match a chunk that says "called off".

**Detail that matters.** LangChain's default preprocessing is `str.split()`, which keeps
capitals and punctuation, so `"Moon,"` ≠ `"moon"`. That would make BM25 look worse than it is.
rag-bench lowercases, splits on letters and digits, and removes a short stopword list ("the",
"of", "was"…). *Code:* `src/rag_bench/retrieval/bm25.py`.

### 2.4 Hybrid search and reciprocal rank fusion

**What.** Run BM25 and vector search, then merge the two ranked lists into one.

**How (RRF).** BM25 scores and cosine similarities live on different scales, so adding them
directly is meaningless. **Reciprocal rank fusion** ignores the scores and uses only the
**positions**:

$$\text{RRF}(d) = \sum_{\text{lists}} \frac{w}{c + \text{rank}(d)} \qquad c = 60,\; w = 0.5 \text{ per list}$$

Worked example:

| Chunk | BM25 rank | Vector rank | RRF score |
|---|---:|---:|---|
| A | 1 | not found | 0.5/61 = **0.00820** |
| B | 3 | 2 | 0.5/63 + 0.5/62 = **0.01600** |

B wins even though A was #1 in one list. **Agreement between two different methods** is
strong evidence of relevance. The constant c = 60 keeps one list's top position from dominating.

**Why it matters.** The two methods fail in different ways: BM25 misses paraphrases, vectors
blur identifiers. Combining them means a chunk only has to be found by *one* of them.

*Code:* `src/rag_bench/retrieval/hybrid.py` (LangChain `EnsembleRetriever`).

### 2.5 Re-ranking with a cross-encoder

**What.** The first-stage search is a **bi-encoder**: the question and each chunk are turned into
vectors *separately*, then compared. It's fast (chunks are embedded once), but the model never
sees the question and the chunk together.

A **cross-encoder** reads `[question + chunk]` as one input and outputs a relevance score
(0 to 1). It can notice that a chunk mentions "Voyager" ten times but describes the probe's
trajectory, not the program's goal. It's much more accurate, and much slower: one model call per
(question, chunk) pair.

**The standard pattern:** a cheap search finds the **top 20 candidates**, the cross-encoder
re-scores just those 20, and the best k are kept. You get most of the accuracy for 20 model
calls instead of tens of thousands.

**Levels tested:** none, `cross-encoder/ms-marco-MiniLM-L-6-v2` (small, fast), `BAAI/bge-reranker-base`
(bigger, slower, usually better). *Code:* `src/rag_bench/retrieval/rerank.py`.

**Real example from the Ask page.** For *"What was the main goal of the Voyager program?"*, the
chunk `voyager-2:500:9` was ranked **#1 by both BM25 and vector search**, but bge-reranker scored
it **0.009** and dropped it. It talks about Voyager's path, not its purpose.

### 2.6 Top-k

**What.** How many chunks go into the LLM's prompt: 3, 5 or 10.

**Why it matters.** More chunks mean a higher chance the answer is in there (recall goes up),
but also more tokens (cost and latency), and more irrelevant text the model has to ignore. Small
models in particular get distracted by noise. The re-ranker × top-k chart shows the interplay:
a good re-ranker lets you use a small k without losing the answer.

### 2.7 Generation

The chosen chunks are numbered `[1]`, `[2]`… in the prompt. The system prompt says: answer in one
or two sentences, use only the passages, and if they don't contain the answer, reply exactly
*"I don't know based on the provided context."* That fixed sentence makes **abstentions**
detectable automatically. Temperature is 0, so the same prompt gives the same answer.

Default model: `qwen3:4b-instruct` running locally through Ollama (free). Gemini and Claude also
work: change one line in `configs/grid.yaml`. *Code:* `src/rag_bench/llm/`, `src/rag_bench/generation.py`.

---

## 3. How do we know the right answer? (the testset)

To score anything we need questions whose correct answer **and evidence location** are known.

**Generation.** An LLM reads a sampled passage and writes a question, its answer and a
**verbatim quote** from the passage that proves it. Three kinds:

| Kind | Share | Purpose |
|---|---:|---|
| factual | ~60% | One passage answers it |
| multi-hop | ~25% | Needs two passages (harder for retrieval) |
| unanswerable | ~15% | Plausible, but the corpus can't answer it. Tests whether the system says "I don't know" |

**Verification.** LLMs misquote, so every quote is **searched for in the source text**: an exact
match first, then a whitespace- and punctuation-tolerant one. If it can't be found, the question
is dropped. The quote's position becomes the **gold span**: `(document, start character, end character)`.

**Audit.** A second LLM pass rejects questions that aren't standalone ("What did *he* do next?"),
aren't supported by the quote, or are ambiguous. An "unanswerable" question is dropped if
retrieval finds passages that answer it after all. Every decision is logged in
`data/testset/audit.jsonl`, and `scripts/review.py questions` lets a human reject more.

### Relevance by span overlap (the key trick)

Different chunk sizes produce different chunks. How do we know which chunks are "relevant"
without labelling each configuration by hand?

Chunks remember their **character offsets** in the source document. A chunk counts as relevant
if it **covers at least 50% of the gold span**, or if **at least 50% of the chunk lies inside the
gold span**. The second rule is for small chunks inside a long span.

```
source text   ─────────[=====gold span=====]──────────────
500 chunks    |  c1  |  c2  |  c3  |  c4  |  c5  |     c2, c3, c4 relevant: mostly inside the span
2000 chunk    |              c1                 |      relevant: covers ≥ 50% of the span
```

Because it only uses offsets, the same gold labels judge every chunking fairly. *Code:*
`src/rag_bench/relevance.py`, `src/rag_bench/testset.py`.

---

## 4. Retrieval metrics, with a worked example

These are computed for **every** configuration, with no LLM involved, so they're free.

**The example.** A multi-hop question has **2 gold spans** (S1, S2). The system returns k = 5 chunks:

| Rank | Chunk covers | Relevant? |
|---:|---|---|
| 1 | nothing | ❌ |
| 2 | S1 | ✅ |
| 3 | S1 (again, overlapping chunk) | ✅ |
| 4 | nothing | ❌ |
| 5 | S2 | ✅ |

### Hit@k: "did we find anything useful?"
1 if any of the k chunks is relevant, else 0. **Here: 1.** It's coarse: it can't tell rank 1
from rank 5.

### Recall@k: "what fraction of the evidence did we find?"
Gold spans covered ÷ total gold spans. **Here: 2/2 = 1.0.** This is the most important
"can the LLM possibly answer?" number: if recall < 1, some evidence is missing from the prompt.

### Precision@k: "how much of what we sent was useful?"
Relevant chunks ÷ k. **Here: 3/5 = 0.6.** Low precision means paying for noise and risking
distracting the model.

### MRR (mean reciprocal rank): "how high was the first useful chunk?"
1 ÷ rank of the first relevant chunk. **Here: 1/2 = 0.5.** Rank 1 → 1.0, rank 2 → 0.5,
rank 4 → 0.25. Averaged over questions, it's the "mean".

### nDCG@k: "how good is the whole ranking?" (the headline metric)
Each newly found gold span earns credit, discounted by how far down it appears:
**1 / log₂(rank + 1)**. Rank 1 earns 1.0, rank 2 earns 0.63, rank 5 earns 0.39. The total (DCG)
is divided by the best possible total (ideal DCG: all spans at the top ranks), giving 0 to 1.

```
DCG   = S1 at rank 2: 1/log₂(3) = 0.631
      + S1 at rank 3: 0 (already found, no double credit)
      + S2 at rank 5: 1/log₂(6) = 0.387                   = 1.018
ideal = 2 spans at ranks 1 and 2: 1/log₂(2) + 1/log₂(3)  = 1.631
nDCG  = 1.018 / 1.631                                     = 0.624
```

**Why nDCG is the headline:** it rewards finding *all* the evidence *and* putting it near the top.
LLMs pay more attention to the start of the context, and the top chunks survive when k is small.

**Why "span-level":** with small overlapping chunks, the same span can be covered twice (ranks 2
and 3 above). If both counted, small chunks would be rewarded for redundancy. So recall and nDCG
count each span **once**, at its first appearance. Precision stays chunk-level on purpose:
it measures what you pay for.

**Cost metrics:** **context tokens** (what the LLM would read, counted with `tiktoken`) and
**latency** per step. They feed the quality-vs-cost Pareto chart.

*Code:* `src/rag_bench/metrics/retrieval.py`.

---

## 5. Generation metrics and the LLM judge

Generating and grading answers is the slow part, so it runs only on the **finalists**: the 3 best
configs on the dev split by nDCG, plus 2 deliberate baselines:

- **naive-rag**: 1000-char chunks, MiniLM, vector only, no re-ranker, top-5. What most tutorials build.
- **bm25-only**: the same, with keyword search only. The no-neural-network floor.

Baselines answer the question every reviewer asks: "better than *what*?"

### The judge
A second LLM call grades each answer and returns structured JSON with:

| Field | Meaning |
|---|---|
| **correctness** | Against the reference answer: `correct` (1.0), `partial` (0.5), `incorrect` (0). The rubric spells out each level: paraphrases are fine, one fact of two is partial, abstaining on an answerable question is incorrect |
| **claims** | The answer split into atomic facts, each marked *supported* only if the **retrieved context** states it, not the judge's own knowledge |
| **is_abstention** | Did the system decline to answer? |
| **relevance** | Does the answer address the question? |
| **rationale** | A short explanation, shown on the Errors page |

### Derived metrics

- **Faithfulness** = supported claims ÷ total claims. 1.0 means everything the answer says is
  backed by the context. Below 1.0 means **something was made up**.
  An answer can be *correct but unfaithful* (the model used its own memory) or *faithful but
  incorrect* (the context itself was misleading). Both are worth knowing.
- **Abstention accuracy**: on unanswerable questions, the share where the system said "I don't know".
- **Token F1**: word overlap between the answer and the reference (the SQuAD metric). It's crude,
  but it needs no LLM, so if it disagrees wildly with the judge, something is off.

### Can we trust the judge?
LLM judges have biases. So a human grades a sample of answers **blind** (`scripts/review.py
answers`), and the Judge page reports **Cohen's kappa** between human and judge
([section 7](#cohens-kappa-agreement-beyond-chance)). Conclusions about generation are only as
good as that agreement.

*Code:* `src/rag_bench/generation.py`, `src/rag_bench/metrics/generation.py`, prompts in `src/rag_bench/llm/prompts.py`.

---

## 6. Error taxonomy: whose fault was it?

A single accuracy number says *how often* the system fails, not *why*. rag-bench gives every
answer exactly one root cause, decided in this order:

```
Is the question unanswerable?
├─ yes → abstained? → correct : missed_abstention
└─ no  → judged correct? → correct
         abstained?
         ├─ yes → was all evidence in the context? → false_abstention : retrieval_miss
         └─ no  → was all evidence in the context?
                  ├─ no  → retrieval_miss
                  └─ yes → any unsupported claim? → hallucination : generation_error
```

| Type | Meaning | Where the fix lives |
|---|---|---|
| `retrieval_miss` | The evidence never reached the LLM (recall < 1) | Search: chunking, hybrid, re-ranker, k |
| `generation_error` | Evidence was there; the answer was still wrong, without inventing facts | Prompt, model |
| `hallucination` | Wrong, and claims something the context doesn't say | Prompt, model, faithfulness checks |
| `false_abstention` | Said "I don't know" although the evidence was there | Prompt (too cautious) |
| `missed_abstention` | Answered a question the corpus can't answer | Prompt, model (overconfident) |

**Retrieval is blamed first, on purpose:** a model can't use what it never saw. A wrong answer
with incomplete context is counted as a retrieval miss even if the model also did something odd.

**Why this matters in practice:** if 70% of failures are retrieval misses, switching to a bigger,
pricier LLM is wasted money. Fix the search first. That's the kind of decision this project is
built to support.

---

## 7. Statistics: telling a real gain from noise

With ~100 questions, a config can win by 0.02 just because of *which* questions happened to be
in the set. Three tools keep the conclusions honest.

### Bootstrap confidence intervals
Resample the per-question scores **with replacement** 2,000 times, compute the mean each time,
and take the middle 95% of those means. That range is the **95% confidence interval**: where the
true mean plausibly lies. Wide interval = few questions or inconsistent results.
*Reading the charts:* each dot has a horizontal bar. **If two bars overlap, there's no clear winner.**

### Paired bootstrap against baselines
To compare config A with the naive baseline, compute **A − baseline on each question**, then
bootstrap that difference. Pairing removes "this question is just hard" noise, so it detects real
differences with fewer questions. If the difference's interval **crosses zero**, the dashboard
calls it a **statistical tie**.

### Dev / test split
Questions are split 2/3 **dev**, 1/3 **test**. The finalists are **chosen** on dev and **reported**
on test. If you pick the best of 240 configs and report its score on the same questions, you're
partly reporting luck: some config always gets lucky. The test split never influences any choice.
In the demo run (only 7 test questions) the dev winner actually *lost* on test, a live example
of why this matters.

### Cohen's kappa (agreement beyond chance)
If human and judge agree 85% of the time but 50% agreement would happen by chance (say both
mostly say "correct"), raw agreement oversells it. Kappa corrects for that:

$$\kappa = \frac{p_{observed} - p_{chance}}{1 - p_{chance}} = \frac{0.85 - 0.50}{1 - 0.50} = 0.70$$

Rough reading: < 0.4 weak, 0.4–0.6 moderate, **0.6–0.8 substantial**, > 0.8 almost perfect.

*Code:* `src/rag_bench/metrics/stats.py`.

---

## 8. Design decisions and the alternatives rejected

Each decision below is something an interviewer might push on.

| Decision | Why | Rejected alternative, and why |
|---|---|---|
| **58 long Wikipedia articles on one theme** | Chunk size only matters when documents are longer than a chunk. One theme (Apollo 11 vs Apollo 13…) creates realistic distractors | Pre-chunked QA datasets (e.g. rag-mini-wikipedia) make chunk size meaningless; mixed topics make retrieval unrealistically easy |
| **Frozen corpus snapshot** in the repo | Results stay reproducible when Wikipedia changes | Live fetching: numbers would drift between runs |
| **Synthetic testset with verified quotes** | Hundreds of questions with exact evidence locations, cheaply. Unverifiable quotes are dropped | Hand-writing 150 questions: slow. Unverified LLM questions: no reliable gold labels |
| **Span-overlap relevance** | One set of gold labels judges every chunking fairly, with no per-config annotation | Labelling chunks per config: 240× the work. Asking an LLM "is this chunk relevant?": costly and noisy |
| **nDCG as the headline** | Rewards complete evidence *and* good ordering | Hit@k: blind to position. Recall alone: blind to order |
| **Span-level recall and nDCG** | Small overlapping chunks don't get credit for redundancy | Chunk-level counting would bias the comparison toward small chunks |
| **Exact NumPy cosine search** | At most ~5k chunks per chunking fit easily in memory; exact search means differences come from the embedding, not from index approximations | FAISS/HNSW approximate search: adds a confounding variable for no speed benefit at this size |
| **RRF for fusion** | Rank-based, so no score normalization needed; robust; the LangChain default | Weighted score sums: BM25 and cosine scores aren't comparable without fragile normalization |
| **Re-rank only the top 20** | Captures most of the gain at ~20 model calls per question | Re-ranking everything: thousands of calls per question |
| **Cache every expensive step** (embeddings, re-ranker scores, LLM responses) | Re-running analyses is free, and a crashed run resumes from where it stopped | Recomputing: hours lost on every change |
| **Generation only on finalists + 2 baselines** | Generation and judging are ~100× more expensive than retrieval scoring | All 240 configs: days of LLM time for little extra insight |
| **Dev/test split** | Prevents reporting a lucky winner | Single set: optimistic, overfit numbers |
| **LLM judge validated by humans** | Scales to hundreds of answers; kappa shows whether to trust it | Human-only grading: doesn't scale. Unvalidated judge: unknown reliability |
| **Retrieval blamed first** in the taxonomy | The model can't use what it didn't see; keeps the categories mutually exclusive | Multi-label errors: harder to read and act on |
| **Local 4B model (Ollama) by default** | Zero cost, private, reproducible; the comparison is between *retrieval* configs | Frontier API models: better absolute scores, but cost money and change over time |
| **Temperature 0** | Same input gives the same output, so differences come from the config | Sampling: adds noise to every comparison |
| **No automatic fallback to another model** | A refusal or failure is recorded as an error, not silently answered by a different model | Silent fallback would mix models inside one result |
| **Custom BM25 tokenizer** | Lowercasing and punctuation stripping, so BM25 gets a fair comparison | LangChain's default `str.split`: handicaps BM25 |
| **Model-specific prefixes for bge and e5** | That's how these models were trained to be used | No prefixes: silently degraded embeddings |

---

## 9. Reading the dashboard

**Overview**
- *Headline tiles:* configs tested, questions per split, best config's **test** nDCG and its
  difference from naive RAG.
- *What moved retrieval quality:* factors sorted by spread (best level − worst level). The top
  factor is the one most worth tuning.
- *Finalists vs baselines:* the full comparison on the test split, including correctness and
  faithfulness once generation has run.

**Retrieval**
- *Effect of each factor:* dot = average over all configs with that level; bar = 95% CI.
  Overlapping bars = no clear winner.
- *Chunk size × embedding heatmap:* darker = better. Shows whether the best chunk size depends on
  the model.
- *Re-ranker × top-k:* lines per re-ranker. If the gap between lines is largest at k = 3, the
  re-ranker matters most when context is tight.
- *Quality vs cost:* each dot is a config. The dotted **Pareto front** connects configs that no
  other config beats on both quality and cost. Any config off the line is strictly worse than
  some config on it.

**Generation:** correctness, faithfulness and abstention per finalist, with CIs, and how retrieval
nDCG relates to final correctness. Does better search actually produce better answers?

**Errors:** error types per config (stacked bars), plus a drill-down into any question: retrieved
chunks with the gold evidence highlighted, the answer, and the judge's verdict and rationale.

**Judge:** kappa between human and judge grades, the confusion matrix, and the cases where they
disagree.

**Ask:** your own question, traced step by step. The provenance graph (left to right): question →
each search → chunks → answer. Green chunks were sent to the LLM; grey ones were cut. The
"Chunks and scores" tab shows every rank and score; "Timeline" shows the time per step;
"Prompt sent" shows exactly what the LLM saw.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **Chunk** | A piece of a document; the unit the search returns |
| **Embedding** | A vector of numbers that encodes a text's meaning |
| **Cosine similarity** | How closely two vectors point the same way (1 = identical direction) |
| **Dense retrieval** | Vector search (the vectors are "dense": every number is used) |
| **Sparse retrieval** | Keyword search like BM25 (most words don't appear in a given chunk) |
| **BM25** | Classic keyword-ranking formula: rare words count more, repetition saturates, long texts are normalized |
| **Hybrid search** | Combining dense and sparse results |
| **RRF** | Reciprocal rank fusion: merges ranked lists by position |
| **Bi-encoder** | Embeds question and chunk separately (fast, used for first-stage search) |
| **Cross-encoder / re-ranker** | Reads question and chunk together and scores relevance (slow, accurate) |
| **Top-k** | Number of chunks sent to the LLM |
| **Gold span** | The exact character range in the corpus that contains the answer |
| **Hallucination** | A claim not supported by the given context |
| **Faithfulness** | Share of an answer's claims supported by the context |
| **Abstention** | The system saying it doesn't know |
| **LLM-as-judge** | Using an LLM to grade another LLM's answers |
| **Bootstrap** | Estimating uncertainty by resampling the data many times |
| **Confidence interval (CI)** | The range where the true value plausibly lies (here, 95%) |
| **Pareto front** | The set of options not beaten on every axis at once by any other option |
| **Dev / test split** | Choose on one set of questions, report on another, to avoid overfitting |
| **Cohen's kappa** | Agreement between two raters, corrected for chance |
| **Ollama** | A tool to run open LLMs locally |

---

## 11. Questions you'll be asked about this project

**"Walk me through your RAG pipeline."**
Documents are split into chunks. Each question runs through BM25 and vector search, the two lists
are fused with RRF, a cross-encoder re-ranks the top 20, and the top k go to the LLM with
instructions to answer only from them or abstain.

**"How do you evaluate a RAG system?"**
Separately for retrieval and generation. Retrieval: recall and nDCG against gold evidence spans,
computed for every config at no LLM cost. Generation: an LLM judge grades correctness and
faithfulness, validated against human grades with Cohen's kappa. Then every failure gets a root
cause, so I know whether to fix the search or the model.

**"Why hybrid search?"**
BM25 is strong on exact identifiers and rare terms; vectors are strong on paraphrases. They fail
differently, so fusing them means a chunk only needs to be found by one. RRF merges them by rank,
which avoids normalizing incompatible scores.

**"Why a re-ranker, and what does it cost?"**
A bi-encoder never sees the question and the chunk together; a cross-encoder does, so it catches
chunks that share words but don't answer. Running it on only the top 20 keeps the cost to ~20 model
calls per query, a few seconds on CPU. In my results it was the single biggest improvement.

**"How did you get ground truth without labelling everything by hand?"**
Synthetic questions with verbatim quotes, located in the source text to get character offsets. A
chunk is relevant if it overlaps the gold span by at least 50%, so one set of labels works for any
chunk size.

**"How do you know an improvement is real?"**
Bootstrap confidence intervals on every metric, paired bootstrap against the baselines, and configs
chosen on a dev split but reported on a held-out test split.

**"What would you do next?"**
Test on a second domain to see which conclusions transfer. Try query rewriting, and
parent-document retrieval (search small chunks, send their larger parent). Add a frontier model
to see whether the error mix shifts from generation to retrieval. Grow the human-labelled sample
to tighten the judge validation.
