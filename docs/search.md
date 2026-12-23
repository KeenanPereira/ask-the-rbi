# How loading and search work

The detail behind the first half of the pipeline. The README has the summary.

## How search works

```
                 ┌─ keyword search (Postgres full text) ── top 30 ─┐
question ────────┤                                                 ├─ merge by rank (RRF) ─ rerank (cross-encoder) ─ top 5
                 └─ vector search (pgvector, cosine) ───── top 30 ─┘
```

- **Keyword search** finds passages that share words with the question. It is the only way to find an exact string such as a reference number. Passages holding more of the question's different words come first.
- **Vector search** finds passages that mean something similar, even with no word in common ("fake note" finds "counterfeit").
- **Merging** uses Reciprocal Rank Fusion: each passage scores `1 / (60 + its position)` in each list, and the two are added. It needs no tuning and does not care that the two searches score in different units. Both searches and the merge run as one SQL statement.
- **Reranking** hands the merged candidates to a cross-encoder (`ms-marco-MiniLM-L-6-v2`), a small model that reads the question and a passage together and scores how well the passage answers it. It is much more accurate than comparing vectors and much slower, so it only sees the 30 candidates.

Code: [`search.py`](../src/asktherbi/search.py), [`rerank.py`](../src/asktherbi/rerank.py), [`evaluate.py`](../src/asktherbi/evaluate.py).

## How loading works

```
RBI feed + pages ─┐
                  ├─ fetch ─ parse to text ─ chunk (~180 words) ─ embed (384-d) ─ Postgres
SEBI list + PDFs ─┘                                                              documents + chunks
```

- `fetch.py` downloads politely: one request at a time, 2 seconds apart, an honest User-Agent, every response cached on disk.
- `parse.py` turns an RBI HTML page or a SEBI PDF into plain text and pulls out the title, the regulator's reference number and the issue date.
- `chunk.py` packs paragraphs into passages of about 180 words. Each passage repeats the last 30 words of the one before it.
- `embed.py` embeds each passage with `BAAI/bge-small-en-v1.5` (384 dimensions) through fastembed, which runs on a CPU with ONNX. No PyTorch, no GPU.
- `db.py` creates two tables. `documents` has one row per circular. `chunks` has one row per passage with its vector, an HNSW index for search by meaning, and a keyword-search column that Postgres fills in by itself.

Loading is safe to repeat. A circular that has not changed is skipped. One whose text changed is replaced along with all its old passages.

## Search results

Measured on 21 Dec 2026 on a laptop CPU (no GPU) over all 174 circulars (1,786 passages). Models: `BAAI/bge-small-en-v1.5` for vectors, `Xenova/ms-marco-MiniLM-L-6-v2` for reranking. No LLM is used in search. Every number is in [`results/part-2.json`](../results/part-2.json).

**71 hand-written questions** ([`eval/questions.jsonl`](../eval/questions.jsonl)), each with the circular that answers it. "First" means the top passage comes from the right circular. "Top 5" means one of the first five does.

| Search mode | Right circular first | In the top 5 | MRR@10 | Time per question (median) |
|---|---|---|---|---|
| Keyword only | 88.7% (63) | 95.8% (68) | 0.925 | 69 ms |
| Vector only | 85.9% (61) | 94.4% (67) | 0.897 | 11 ms |
| Hybrid (both, merged) | 90.1% (64) | 98.6% (70) | 0.934 | 160 ms |
| Hybrid + rerank | **94.4% (67)** | **100% (71)** | 0.972 | 3.2 s |

**The hard questions.** 15 of the 71 are about a rule that was issued several times over, once for each kind of bank, in nearly the same words (for example the money-mule amendment for small finance banks, not the one for payments banks). This is where the steps earn their keep:

| Search mode | Right circular first (of 15) | In the top 5 |
|---|---|---|
| Keyword only | 80.0% (12) | 100% |
| Vector only | 53.3% (8) | 73.3% (11) |
| Hybrid | 66.7% (10) | 93.3% (14) |
| Hybrid + rerank | 86.7% (13) | 100% |

**Exact strings.** Typing a circular's reference number (147 of them), or its exact title (174):

| Search mode | Reference number: right circular first | Title: right circular first |
|---|---|---|
| Keyword only | 99.3% | 87.4% |
| Vector only | 2.7% | 83.3% |
| Hybrid | 87.8% | 87.9% |
| Hybrid + rerank | 92.5% | 89.7% |

What the numbers say:

- **Vector search cannot find a reference number** (2.7%). Keyword search can (99.3%). That alone is the case for running both.
- **Merging widens the net.** The right circular was among the 30 candidates for 100% of questions with hybrid search, against 97.2% with vector search alone. Reranking the vector-only candidates gave 88.7% right-first; reranking the hybrid candidates gave 94.4%.
- **Reranking fixes the order,** most of all on the hard questions (66.7% to 86.7% right-first).
- **Reranking costs time.** About 3 seconds a question on this CPU for 30 candidates (between 2.0 and 3.2 seconds across runs). Reranking only 10 candidates scored the same on these questions in 1.7 seconds. 
- **Merged is not always better than its best half.** On reference numbers, keyword search alone (99.3%) beats hybrid (87.8%) and reranked (92.5%), because the vector half adds thirty wrong guesses. A production system would spot a reference number and look it up directly.

**Read these numbers with care.** Claude wrote the questions after reading the circulars, so they share more words with the text than a stranger's questions would. That flatters keyword search. The keyword ranking was also improved after looking at misses on these same queries (the story is in [`docs/decisions.md`](decisions.md)), so this is a development set, not a held-out test. 71 questions is small: one question is 1.4 points. The 50 questions in `eval/answer_questions.jsonl` are the held-out set.
