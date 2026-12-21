# Ask the RBI

Ask a question about India's banking and market rules and get an answer that names the circular it came from.

This is being built in five parts. **Parts 1 and 2 are done**: the circulars are loaded, and search finds the right one. Part 1 downloads recent RBI notifications and SEBI circulars from the regulators' own sites, cuts them into passages, turns each passage into a vector, and stores everything in Postgres with the pgvector extension. Part 2 searches those passages two ways at once, by keyword and by meaning, merges the two lists, and has a second model put the best passages on top. Answers and evals come in parts 3 to 5.

| Part | What | Status |
|---|---|---|
| 1 | Load RBI and SEBI circulars into Postgres with pgvector | done |
| 2 | Search by keyword and by meaning, then rerank the hits | done |
| 3 | Answer with citations, and say so when nothing supports an answer | next |
| 4 | A 50-question test set that fails the build when quality drops | |
| 5 | Ship it as an API with a live link, and report speed and cost | |

## How search works (part 2)

```
                 ┌─ keyword search (Postgres full text) ── top 30 ─┐
question ────────┤                                                 ├─ merge by rank (RRF) ─ rerank (cross-encoder) ─ top 5
                 └─ vector search (pgvector, cosine) ───── top 30 ─┘
```

- **Keyword search** finds passages that share words with the question. It is the only way to find an exact string such as a reference number. Passages holding more of the question's different words come first.
- **Vector search** finds passages that mean something similar, even with no word in common ("fake note" finds "counterfeit").
- **Merging** uses Reciprocal Rank Fusion: each passage scores `1 / (60 + its position)` in each list, and the two are added. It needs no tuning and does not care that the two searches score in different units. Both searches and the merge run as one SQL statement.
- **Reranking** hands the merged candidates to a cross-encoder (`ms-marco-MiniLM-L-6-v2`), a small model that reads the question and a passage together and scores how well the passage answers it. It is much more accurate than comparing vectors and much slower, so it only sees the 30 candidates.

Code: [`search.py`](src/asktherbi/search.py), [`rerank.py`](src/asktherbi/rerank.py), [`evaluate.py`](src/asktherbi/evaluate.py).

## How loading works (part 1)

```
RBI feed + pages ─┐
                  ├─ fetch ─ parse to text ─ chunk (~180 words) ─ embed (384-d) ─ Postgres
SEBI list + PDFs ─┘                                                              documents + chunks
```

- `fetch.py` downloads politely: one request at a time, 2 seconds apart, an honest User-Agent, every response cached on disk.
- `parse.py` turns an RBI HTML page or a SEBI PDF into plain text and pulls out the title, the regulator's reference number and the issue date.
- `chunk.py` packs paragraphs into passages of about 180 words. Each passage repeats the last 30 words of the one before it.
- `embed.py` embeds each passage with `BAAI/bge-small-en-v1.5` (384 dimensions) through fastembed, which runs on a CPU with ONNX. No PyTorch, no GPU.
- `db.py` creates two tables. `documents` has one row per circular. `chunks` has one row per passage with its vector, an HNSW index for search by meaning, and a keyword-search column that Postgres fills in by itself (used in part 2).

Loading is safe to repeat. A circular that has not changed is skipped. One whose text changed is replaced along with all its old passages.

## Results

### Part 2: search

Measured on 21 Dec 2026 on a laptop CPU (no GPU) over all 174 circulars (1,786 passages). Models: `BAAI/bge-small-en-v1.5` for vectors, `Xenova/ms-marco-MiniLM-L-6-v2` for reranking. No LLM is used in part 2. Every number is in [`results/part-2.json`](results/part-2.json).

**71 hand-written questions** ([`eval/questions.jsonl`](eval/questions.jsonl)), each with the circular that answers it. "First" means the top passage comes from the right circular. "Top 5" means one of the first five does.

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
- **Reranking costs time.** About 3 seconds a question on this CPU for 30 candidates (between 2.0 and 3.2 seconds across runs). Reranking only 10 candidates scored the same on these questions in 1.7 seconds. That trade is left for part 5, when there is a question set that was not used to build the search.
- **Merged is not always better than its best half.** On reference numbers, keyword search alone (99.3%) beats hybrid (87.8%) and reranked (92.5%), because the vector half adds thirty wrong guesses. A production system would spot a reference number and look it up directly.

**Read these numbers with care.** Claude wrote the questions after reading the circulars, so they share more words with the text than a stranger's questions would. That flatters keyword search. The keyword ranking was also improved after looking at misses on these same queries (the story is in [`docs/decisions.md`](docs/decisions.md)), so this is a development set, not a held-out test. 71 questions is small: one question is 1.4 points. Part 4 builds the set that gates the build.

### Part 1: loading

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows. On Linux or macOS: source .venv/bin/activate
pip install -e ".[dev,local]"     # "local" adds pgserver: Postgres + pgvector from pip, no Docker

pytest                            # 56 tests
python -m asktherbi load          # loads the 6-circular sample in data/sample/
python -m asktherbi search "who can monitor cassette swaps in ATMs"
python -m asktherbi search "RBI/2026-27/251" --mode keyword     # modes: keyword, vector, hybrid, rerank (default)
```

The first search downloads the two models (about 150 MB together) and then runs offline.

To build the full set yourself (about 200 requests, 7 minutes at the default pace):

```bash
python -m asktherbi fetch --rbi-count 150 --sebi-count 25
python -m asktherbi load
python -m asktherbi bench --out results/part-1.json
python -m asktherbi eval --out results/part-2.json    # about 30 minutes on a CPU: 392 queries, four modes
```

The 71 questions name circulars by id, so `eval` only means something against the full set, not the sample.

To use your own Postgres instead of pgserver, set `DATABASE_URL`. It needs the pgvector extension. In GitHub Actions the tests run against the `pgvector/pgvector:pg16` service container.

## Data sources

| Source | What is fetched | Terms |
|---|---|---|
| Reserve Bank of India, [notifications feed](https://www.rbi.org.in/notifications_rss.xml) and notification pages on rbi.org.in | The 150 newest notification pages (HTML) | RBI's [copyright policy](https://www.rbi.org.in/Scripts/Disclaimer.aspx) allows material to be reproduced accurately and without modification, with RBI acknowledged as the source. |
| Securities and Exchange Board of India, [circulars list](https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=7&smid=0) on sebi.gov.in | The circular pages on the first page of the list (24) and the PDF each one embeds | Copyright SEBI. I could not open SEBI's terms page during this build, so the sample holds only short excerpts of two SEBI circulars, each with a link to the original. |

The circulars belong to RBI and SEBI. This repository holds the code that fetches them and a six-circular sample for the tests (`data/sample/`), not a bulk copy. The downloaded set stays on the machine that ran the fetch (`data/raw/` and `data/cache/` are git-ignored). This project is not affiliated with or endorsed by RBI or SEBI, and nothing here is legal or financial advice.

`www.sebi.gov.in/robots.txt` allows these paths. `www.rbi.org.in` did not serve a robots.txt (the request was refused), so the fetcher keeps to the public feed and the pages it links to. RBI's PDF host, `rbidocs.rbi.org.in`, answers scripts with a browser check, so it is not used at all. RBI text comes from the HTML pages.

## Known limits

- **Reranking is slow on a CPU.** 2 to 3 seconds for 30 candidates. A GPU, a smaller candidate list or a quantised model would cut that. Without reranking, hybrid search answers in about 160 ms.
- **Keyword ranking is not BM25.** Postgres has no built-in way to weight rare words above common ones. Counting the different query words a passage holds is a stand-in that works at this size, but it unpacks every matching passage's word list, so a long query takes longer (a full title: 166 ms median, over a second at the 95th percentile). A BM25 extension is the fix at scale.
- **The question set is a development set.** See the note under the results.
- **Passages, not circulars.** Results are passages, and one circular can fill several of the top five places. Part 3 decides how many passages per circular go to the LLM.
- **Small and recent.** 174 circulars from the last five months. A question about an older rule will find nothing. The fetcher takes a count, so the set can grow, but master directions and the archive are not loaded yet.
- **SEBI is thin.** Only the first page of SEBI's list is read, because later pages need a form post. That page gave 24 circular links and all 24 loaded.
- **No OCR.** A scanned PDF has no text layer and is skipped.
- **Tables lose their shape.** Table cells are kept as text in reading order, but rows and columns are not preserved, so a question that needs a figure from a table may get a muddled passage.
- **Annexures are not followed.** Only the main page or main PDF of each circular is read, not linked attachments.
- **27 RBI notifications have no reference number** in the first lines of the page, so their `ref_no` is empty. They are still loaded and searchable.
- **Filtering by source can return fewer than k hits.** With an HNSW index, Postgres finds the nearest passages first and filters after.
- **English only.** The embedding model is an English model. Hindi versions of circulars are not loaded.

## Libraries

psycopg 3, pgvector (the Postgres extension), fastembed with ONNX Runtime (it runs both models: `bge-small-en-v1.5`, MIT licence, and `ms-marco-MiniLM-L-6-v2`, Apache 2.0), pypdf, httpx, Beautiful Soup, pytest, and pgserver for a local Postgres.

Design notes and the options I turned down are in [`docs/decisions.md`](docs/decisions.md).

Built with Claude Code. Part of my builds: https://www.keenan-pereira.in/builds/
