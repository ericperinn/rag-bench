# Conclusions

Results of the full run (`results/main`, published in `results/published/`). Configs were picked on
the **dev** split and are reported on the held-out **test** split. Brackets are 95% bootstrap
confidence intervals. Comparisons are paired, meaning the same questions are scored under both configs.
For what each metric means, see the [guide](docs/GUIDE.md).

## Setup in one paragraph

The corpus is 58 Wikipedia articles on space exploration. The testset has 88 synthetic questions:
60 factual, 13 multi-hop and 15 unanswerable. They are split into 59 dev and 29 test questions;
of those, 49 dev and 24 test questions are answerable. The grid has 243 retrieval configs:

- **chunk size:** 500 / 1000 / 2000 characters
- **embedding:** MiniLM, bge-small, bge-base or e5-base
- **search:** vector, BM25 or hybrid
- **re-ranker:** none, ms-marco-MiniLM or bge-reranker-base
- **top-k:** 3 / 5 / 10

Five finalists answered every question with a local `qwen3:4b-instruct`, and the same model
graded the answers. Total API cost: **$0**.

## Headline

The best config on dev was **1000-char chunks, bge-base vector search, MiniLM re-ranker, top-10**.
On the test split:

| | Recall@k | nDCG@k | Correctness | Faithfulness | Context tokens |
|---|---:|---:|---:|---:|---:|
| Naive RAG (1000, MiniLM, vector, no re-ranker, k=5) | 0.75 | 0.67 | 0.91 | 0.80 | ~950 |
| BM25 only (1000, BM25, no re-ranker, k=5) | 0.73 | 0.65 | 0.88 | 0.79 | ~930 |
| **Best on dev** | **0.94** | **0.82** | **0.98** | **0.88** | ~1860 |

Paired differences on test, best minus naive:

| Metric | Difference | 95% CI | Verdict |
|---|---:|---|---|
| nDCG@k | **+0.15** | [+0.03, +0.27] | real gain |
| Recall@k | **+0.19** | [+0.04, +0.33] | real gain |
| Correctness | +0.07 | [−0.02, +0.20] | likely gain, not conclusive at n = 28 |
| Faithfulness | +0.08 | [−0.01, +0.20] | likely gain, not conclusive at n = 28 |

**Retrieval improved clearly. Answers improved less, and not significantly.** When the evidence
reaches it, the small LLM answers these questions correctly most of the time. A better search
therefore mostly removes the cases where the evidence never arrived. The price is **2× the context
tokens** and about **0.5 s of re-ranking per query on CPU**.

## What each choice did

The table shows mean nDCG@k on dev. Each level is averaged over every config that uses it. All
intervals are narrow (±0.01–0.02), so every gap below is outside the noise.

| Choice | Worst → best | Gain |
|---|---|---:|
| **Chunk size** | 500: 0.78 → 2000: 0.82 → **1000: 0.84** | +0.06 |
| **Re-ranker** | bge-reranker: 0.78 → none: 0.81 → **MiniLM: 0.86** | +0.05 over none |
| **Retriever** | vector: 0.80 → hybrid: 0.83 → **BM25: 0.84** | +0.05 |
| **Top-k** | 3: 0.79 → 5: 0.82 → **10: 0.83** | +0.04 |
| **Embedding** | MiniLM: 0.80 → bge-small: 0.81 → e5-base: 0.82 → **bge-base: 0.82** | +0.02 |

### 1. Chunk size mattered the most, and the middle option won

500-char chunks often cut the answer away from the words that identify its subject. A sentence
about "the launch" ends up in a chunk that never names the mission. 2000-char chunks keep that
context but dilute the match with unrelated text. 1000 was the best balance here. On the 22-question
demo run, 1000 had come out *worst*, so a small sample gave the opposite answer.

### 2. The bigger re-ranker lost, and lost to no re-ranker at all

`bge-reranker-base` (278 M parameters) scored **below no re-ranking**, while the small
`ms-marco-MiniLM-L-6-v2` (22 M) was the best single upgrade. I checked this for a bug before
believing it:

- The scores rank relevant text first on hand-made pairs.
- Sigmoid saturation creates exact ties in only 0.3% of pairs.
- The result holds at every chunk size.

The likely reason is the testset itself. An LLM wrote each question while reading one passage, so
the question reuses that passage's words. MiniLM was trained on MS MARCO, web search queries that
share words with their answers, which fits this case closely. bge-reranker-base is the better model
on public leaderboards, but it was not better on *this* data. It also takes ~3.2 s per query against
~0.5 s for MiniLM.

On **multi-hop** questions, bge-reranker was the best (0.76 against 0.72 for MiniLM and 0.66 for
none). Those questions need more than word matching. With only 9 multi-hop dev questions, this is a
hint, not a finding.

### 3. BM25 beat vector search, for the same reason

Keyword search came out ahead because the questions share their vocabulary with the source passages.
Real users paraphrase more. Hybrid search was the safe middle: within 0.015 of BM25 and clearly above
vector-only, so it holds up whichever way real questions lean.

### 4. Top-10 found more, at twice the cost

Going from k=3 to k=10 raised nDCG by 0.04 and doubled the tokens the LLM reads. The Pareto chart on
the Retrieval page shows that `c1000 | BM25 | MiniLM re-ranker | k=5` keeps most of the quality for
half the tokens. It's the cost-aware pick.

### 5. The embedding model mattered the least

The spread between the four models was 0.02. With a re-ranker on top, the embedding only has to put
the answer in the top 20. All four do that well enough on this corpus.

## Where the answers went wrong

Each answer gets one root cause; see the [error taxonomy](README.md#error-taxonomy-whose-fault-was-it).
Counts below are over all 88 questions:

| Config | Correct | Retrieval miss | Hallucination | Generation error | Abstention errors |
|---|---:|---:|---:|---:|---:|
| Naive RAG | 81 | **5** | 1 | 0 | 0 |
| BM25 only | 80 | **7** | 0 | 0 | 1 |
| Best on dev | 82 | 1 | **3** | 1 | 0 |

- **Baselines fail at search.** Most of their errors are evidence that never reached the LLM. The
  naive config also said "I don't know" on 10% of answerable questions, because the evidence wasn't
  in its 5 chunks. That's the right behaviour, but it is still a miss.
- **The best config fails at generation.** With the evidence nearly always present, the remaining
  errors are the 4B model mixing facts from different chunks. A typical case, seen in several
  configs: a wrong date on one of Gagarin's three awards. Ten chunks give it more room to mix things up. The next
  improvement would come from the model or the prompt, not from search.
- **Abstention works.** Every finalist said "I don't know" on 93–100% of the unanswerable questions.
- **Multi-hop is the hard case.** Correctness was 0.97 on factual questions and 0.78 on multi-hop
  ones, ranging from 0.69 for the BM25 configs to 0.88 for the best one.

## Dev vs test

The top three dev configs were within 0.003 nDCG of each other, which is a statistical tie. On test
they ranked differently. That's expected, and it is the reason this project picks configs on dev and
reports on test.

## How far to trust this

- **The questions are easy for search.** They're synthetic, written from one passage each, and that
  inflates all scores. It also favours lexical methods (BM25, the MS MARCO re-ranker). The
  *ranking* of configs is more trustworthy than the absolute numbers.
- **The test set is small.** It has 24 answerable test questions, which is why the answer-level gains
  are not conclusive. Doubling the testset is the cheapest way to sharpen every interval.
- **The judge is the generator.** The same 4B model wrote and graded the answers, which can inflate
  correctness. Human grades (`scripts/review.py answers`) are what the Judge page compares against.
  Until they are collected, read the generation numbers as indicative. The judge does make
  mistakes. In one case it marked "Lockheed built the Spitzer spacecraft" as a hallucination,
  although the retrieved chunk says "built by Lockheed Martin" (question `f007`, Errors page).
- **The unanswerable questions are repetitive.** Most of them ask for an "exact temperature". They
  test abstention, but in a narrow way.
- **The audit model is small.** A 4B model filters the candidate questions. A first version of the
  audit prompt rejected almost every multi-hop question; it was fixed by letting the model reason
  before each verdict. The audit log (`data/testset/audit.jsonl`) records every decision.
