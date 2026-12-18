# Ask the RBI

Ask a question about India's banking and market rules and get an answer that names the circular it came from.

This is being built in five parts. **Part 1 (this commit) loads the circulars**: it downloads recent RBI notifications and SEBI circulars from the regulators' own sites, cuts them into passages, turns each passage into a vector, and stores everything in Postgres with the pgvector extension. Search, answers and evals come in parts 2 to 5.

| Part | What | Status |
|---|---|---|
| 1 | Load RBI and SEBI circulars into Postgres with pgvector | done |
| 2 | Search by keyword and by meaning, then rerank the hits | next |
| 3 | Answer with citations, and say so when nothing supports an answer | |
| 4 | A 50-question test set that fails the build when quality drops | |
| 5 | Ship it as an API with a live link, and report speed and cost | |

## How it works (part 1)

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

Measured on 18 Dec 2026 on a laptop CPU (no GPU), Postgres 16.2 with pgvector 0.6.2. Numbers are in [`results/part-1.json`](results/part-1.json). No LLM is used in part 1.

| What | Number |
|---|---|
| Circulars loaded | 174 (150 RBI, 24 SEBI) |
| Issue dates covered | RBI 30 Jul to 15 Dec 2026, SEBI 23 Oct to 18 Dec 2026 |
| Passages stored | 1,786 (average 174 words, longest 210) |
| Time to chunk, embed and store everything | 194 s, about 9 passages a second |
| Loading the same file again | 0.1 s, 174 skipped, nothing changed |
| Vector search in Postgres | 1.8 ms median, 2.4 ms at the 95th percentile |
| Embedding one query | 9 ms median |
| Search for a circular by its own title: right circular first | 83.3% (145 of 174) |
| Search for a circular by its own title: right circular in the top 5 | 94.3% (164 of 174) |
| Table size | 13 MB, of which the vector index is 3.5 MB |

**Read the title-search numbers with care.** They are a sanity check that loading and the index work, not a quality score. The title is part of the text that was embedded, so this is the easy case, and it still misses. Seven titles are used by more than one circular (for example the fortnightly "Standing Liquidity Facility for Primary Dealers"), and many more differ by two words (the same amendment issued separately for commercial banks, small finance banks, payments banks and so on). Meaning-based search alone cannot tell those apart. That is the reason part 2 adds keyword search and reranking, and part 4 builds a proper question set.

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows. On Linux or macOS: source .venv/bin/activate
pip install -e ".[dev,local]"     # "local" adds pgserver: Postgres + pgvector from pip, no Docker

pytest                            # 27 tests
python -m asktherbi load          # loads the 6-circular sample in data/sample/
python -m asktherbi search "priority sector lending targets"
```

To build the full set yourself (about 200 requests, 7 minutes at the default pace):

```bash
python -m asktherbi fetch --rbi-count 150 --sebi-count 25
python -m asktherbi load
python -m asktherbi bench --out results/part-1.json
```

To use your own Postgres instead of pgserver, set `DATABASE_URL`. It needs the pgvector extension. In GitHub Actions the tests run against the `pgvector/pgvector:pg16` service container.

## Data sources

| Source | What is fetched | Terms |
|---|---|---|
| Reserve Bank of India, [notifications feed](https://www.rbi.org.in/notifications_rss.xml) and notification pages on rbi.org.in | The 150 newest notification pages (HTML) | RBI's [copyright policy](https://www.rbi.org.in/Scripts/Disclaimer.aspx) allows material to be reproduced accurately and without modification, with RBI acknowledged as the source. |
| Securities and Exchange Board of India, [circulars list](https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=7&smid=0) on sebi.gov.in | The circular pages on the first page of the list (24) and the PDF each one embeds | Copyright SEBI. I could not open SEBI's terms page during this build, so the sample holds only short excerpts of two SEBI circulars, each with a link to the original. |

The circulars belong to RBI and SEBI. This repository holds the code that fetches them and a six-circular sample for the tests (`data/sample/`), not a bulk copy. The downloaded set stays on the machine that ran the fetch (`data/raw/` and `data/cache/` are git-ignored). This project is not affiliated with or endorsed by RBI or SEBI, and nothing here is legal or financial advice.

`www.sebi.gov.in/robots.txt` allows these paths. `www.rbi.org.in` did not serve a robots.txt (the request was refused), so the fetcher keeps to the public feed and the pages it links to. RBI's PDF host, `rbidocs.rbi.org.in`, answers scripts with a browser check, so it is not used at all. RBI text comes from the HTML pages.

## Known limits

- **Small and recent.** 174 circulars from the last five months. A question about an older rule will find nothing. The fetcher takes a count, so the set can grow, but master directions and the archive are not loaded yet.
- **SEBI is thin.** Only the first page of SEBI's list is read, because later pages need a form post. That page gave 24 circular links and all 24 loaded.
- **No OCR.** A scanned PDF has no text layer and is skipped.
- **Tables lose their shape.** Table cells are kept as text in reading order, but rows and columns are not preserved, so a question that needs a figure from a table may get a muddled passage.
- **Annexures are not followed.** Only the main page or main PDF of each circular is read, not linked attachments.
- **27 RBI notifications have no reference number** in the first lines of the page, so their `ref_no` is empty. They are still loaded and searchable.
- **Filtering by source can return fewer than k hits.** With an HNSW index, Postgres finds the nearest passages first and filters after.
- **English only.** The embedding model is an English model. Hindi versions of circulars are not loaded.

## Libraries

psycopg 3, pgvector (the Postgres extension), fastembed with ONNX Runtime, pypdf, httpx, Beautiful Soup, pytest, and pgserver for a local Postgres.

Design notes and the options I turned down are in [`docs/decisions.md`](docs/decisions.md).

Built with Claude Code. Part of my builds: https://www.keenan-pereira.in/builds/
