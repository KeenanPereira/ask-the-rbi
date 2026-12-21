# Decisions

What was chosen at each step, what was turned down, and why. Newest part last.

## Part 1: load the circulars (18 Dec 2026)

**Postgres with pgvector, not a separate vector database.**
- The circulars need ordinary columns too (source, date, reference number) and, in part 2, keyword search. Postgres does all three in one place, so a search can filter by date and rank by meaning in a single query.
- Turned down: Chroma, FAISS, Pinecone. They are fine for vectors but would mean a second store to keep in step with the metadata. At 1,786 passages there is no scale reason to need one.

**Two tables: `documents` and `chunks`.**
- One row per circular, many passages per circular, joined by `doc_id` with `ON DELETE CASCADE`. Deleting a circular removes its passages, so a re-load cannot leave orphans.
- Each circular loads in one transaction. A crash halfway leaves whole circulars, never half of one.

**Loading can be repeated (idempotent).**
- Each circular stores a SHA-256 hash of its title and text. Same hash: skip. Different hash: delete and re-insert. Measured: a second load of all 174 took 0.1 s and changed nothing.
- Turned down: `TRUNCATE` and reload every time. Simple, but it re-embeds everything (194 s here, far longer as the set grows).

**Passages of about 180 words, cut at paragraph breaks, with 30 words of overlap.**
- A circular is written as numbered clauses, and a question is usually about one clause. Keeping paragraphs whole keeps a clause in one piece.
- The embedding model reads at most 512 tokens. Legal English runs to roughly 1.5 tokens a word, so 210 words plus the title stays inside the limit. Anything past the limit would be silently cut off and never searchable.
- The overlap means a rule that straddles two passages still appears whole in one of them.
- Turned down: fixed 1,000-character windows (they cut sentences in half), and one vector per circular (the longest circular is 92,000 characters, and one vector cannot stand for all of it).

**The title is embedded with every passage, but not stored in it.**
- "The limit is raised to Rs 5 lakh" means little alone. With the circular's title in front, the vector also carries what the passage is about. The stored `text` stays the passage only, so what is shown to a reader is exactly what the circular says.

**`BAAI/bge-small-en-v1.5` through fastembed (ONNX), not sentence-transformers.**
- 384 dimensions, about 70 MB, runs on a CPU at about 9 passages a second on this laptop. fastembed needs no PyTorch, which keeps the install near 260 MB instead of several GB.
- bge models expect a short instruction in front of a query but not in front of a passage, so the code has separate `embed_query` and `embed_passages`. Mixing them up quietly lowers search quality.
- Turned down: a hosted embedding API. It would add a key and a cost, and the CI could not run the real model.

**HNSW index with cosine distance.**
- HNSW gives fast approximate nearest-neighbour search and can be created on an empty table. `EXPLAIN ANALYZE` confirms the query uses it (median 1.8 ms).
- Turned down: IVFFlat, which has to be trained on existing rows and needs re-tuning as the table grows. Honest note: at 1,786 rows an exact scan with no index would also be fast. The index is there because the set will grow.

**A keyword column now, even though keyword search is part 2.**
- `tsv` is a generated column: Postgres computes it from `text` on every insert. It can never drift from the passage, and part 2 needs no re-load.

**RBI from HTML pages, SEBI from PDFs.**
- RBI publishes each notification as an HTML page and a PDF. Its PDF host answers scripts with a browser check. The rule for this project is never to work around a block, so the fetcher reads the HTML pages only.
- SEBI's circular pages embed a PDF and carry no text, so those PDFs are read with pypdf. PDF text breaks lines at the page margin, so the parser joins wrapped lines and starts a new paragraph at a numbered clause. "Page 1 of 5" footers are dropped.
- The fetcher only downloads a PDF whose address is on `www.sebi.gov.in/sebi_data/attachdocs/`. A page cannot point it at another host.

**Dates: the first date on the page wins.**
- First version took the first "Month D, YYYY" match. A FEMA notification written gazette-style ("the 04th December, 2026") was dated 2019, because the only date in the other format was a citation of an older rule. Both formats are now recognised and the earliest position wins. A test covers it.

**Tests use a fake embedder for the database and the real one once.**
- `HashEmbedder` makes deterministic vectors from word hashes, so database tests are fast and need no download. A separate test loads the real model and checks dimension, unit length and that a related passage beats an unrelated one.
- Parser fixtures are made-up pages in the same shape as the real ones, so tests need no network and copy nobody's page.

**The measured number is a sanity check, and is labelled as one.**
- Searching for each circular by its own title finds it first 83.3% of the time and in the top five 94.3%. The misses are mostly circulars with the same or nearly the same title. It shows the pipeline works end to end and shows where meaning-only search falls short. It is not a quality score; that is part 4.

## Part 2: search by keyword and by meaning, then rerank (21 Dec 2026)

**Four modes, each built on the one before, so each step can be measured alone.**
- `keyword`, `vector`, `hybrid` (the two merged), `rerank` (the merged list re-scored). The eval runs the same queries through all four. Without that, "hybrid search" is a claim, not a result.

**Why two searches at all.**
- Search by meaning (vectors) handles a question worded differently from the circular. It is nearly blind to exact strings: typing a reference number such as `RBI/2026-27/324` found the right circular first 2.7% of the time (4 of 147).
- Keyword search is the opposite: 99.3% on the same reference numbers, but it cannot match "fake note" to "counterfeit".
- The questions people ask a regulator's circulars are a mix of both, so the system needs both.

**Keyword search: "any of these words", not "all of these words".**
- Postgres's `plainto_tsquery` stems words and drops stop words, then joins them with AND. A passage would have to contain every word of the question, and almost none does. The code swaps `&` for `|` to get OR.
- Turned down: `websearch_to_tsquery` (also AND by default), and passing the user's text to `to_tsquery` (a stray bracket or colon is a syntax error; `plainto_tsquery` never fails on odd input).

**Keyword ranking: count the different words matched first. This was the biggest fix of the day.**
- First version ranked by Postgres's `ts_rank_cd` alone. It scored 60.6% right-first on the questions and dragged the merged list below plain vector search (81.7% against 85.9%).
- The reason, found by reading the misses: `ts_rank_cd` does not know which words are rare. A SEBI reference number splits into pieces such as `2026` and `7`, and a passage that repeats "2026" beat the one passage holding the rare piece.
- Fix: sort by how many *different* query words the passage contains, and use `ts_rank_cd` only to break ties. Measured on the same queries: 60.6% to 88.7% on the questions, 83.7% to 99.3% on reference numbers, 58.0% to 87.4% on titles.
- Cost: it is slower (about 70 ms a question instead of 14 ms), because Postgres unpacks each matching passage's word list. Fine at 1,786 passages, not at a million.
- Turned down for now: real BM25, which weights rare words properly. Postgres has no BM25 built in; it needs an extension (ParadeDB's `pg_search`, or VectorChord-BM25) that neither pgserver nor the stock `pgvector/pgvector` image carries. It is the right next step if the set grows.
- Honest note: this fix was chosen after looking at results on the same question set it is scored on. The idea is general (it is a crude stand-in for what BM25 does), but part 4 needs questions that were not used to tune anything.

**Merging the two lists: Reciprocal Rank Fusion (RRF), in one SQL statement.**
- The two searches score in different units, so the scores cannot be added. RRF uses only positions: each passage gets `1 / (60 + rank)` from each list it appears in, summed. A passage both searches like beats one that only one search loves.
- 60 is the constant from the paper that introduced RRF. It was not tuned here.
- It runs as one query: two CTEs (the top 30 of each search) joined with `FULL OUTER JOIN`. One round trip, and the database does the merge.
- Ties go to the keyword hit. A reference number gives one keyword hit at rank 1 and thirty vector guesses, and rank 1 in either list scores the same. Before this tie-break, the merged list put the right circular first for only 31.3% of reference numbers.
- Turned down: a weighted sum of normalised scores. It needs a weight, the weight needs tuning, and the right weight changes with the kind of query.

**Reranking with a cross-encoder: `ms-marco-MiniLM-L-6-v2` through fastembed.**
- The embedding model reads the question and the passage separately. A cross-encoder reads them together as one input, so it can tell that a passage about payments banks does not answer a question about small finance banks even though the two passages are almost word-for-word the same.
- It cannot be precomputed (the input includes the question), so it only runs on the candidates the first stage found. That is the whole two-stage idea: a cheap search to get 30 candidates, an expensive model to order them.
- This model: 6 layers, about 80 MB, Apache 2.0 licence, ONNX on CPU. Same reasons as the embedder: no PyTorch, small install, CI can run the real thing.
- Turned down: `bge-reranker-base` (1 GB, and several times slower on a CPU) and an LLM as the reranker (slow and costly per query; kept for the answer step in part 3).
- The reranker reads the circular's title in front of the passage, for the same reason the embedder does.

**How it was measured.**
- 71 questions written for this part, each with the circular (or circulars) that answers it. 15 are "entity" questions, where the same amendment was issued separately for several kinds of bank and only one is right. Scoring is by circular: where in the top 10 passages does the first passage from a right circular appear.
- Two automatic sets alongside: every reference number as a query (147), and every title as a query (174, the part 1 check).
- Claude wrote the questions after reading the circulars, so some share words with the text. That flatters keyword search. The questions are in `eval/questions.jsonl` for anyone to judge.

**Tests: fake models for the database, real models once.**
- `OverlapReranker` (share of query words in the passage) plays the cross-encoder in database tests, the same way `HashEmbedder` plays the embedder. One test file loads the real cross-encoder and checks it puts the answering passage first, and that the order changes when the question changes.
- A test checks every fused score equals the RRF formula recomputed in Python from the two ranks. Another checks the keyword query really uses the GIN index (`EXPLAIN`).

**What the measurements showed (numbers in `results/part-2.json`).**
- On the 71 questions, right circular first: keyword 88.7%, vector 85.9%, hybrid 90.1%, hybrid + rerank 94.4%. In the top five: 95.8%, 94.4%, 98.6%, 100%.
- On the 15 hard "which kind of bank" questions, vector search alone got 8 right-first, hybrid 10, reranked 13. Vectors of near-identical passages are near-identical; the one differing word matters to keyword search and to the cross-encoder.
- Hybrid matters most as the reranker's feeder. Reranking vector-only candidates scored 88.7%; reranking hybrid candidates scored 94.4%. A reranker cannot promote a passage it was never shown.
- Reranking 10, 20, 30 or 50 candidates gave the same scores on these questions, at 1.7 s, 2.5 s, 3.2 s and 6.1 s. The default stays at 30 until a held-out question set says a smaller list is safe. That is a part 5 decision (speed and cost).
- Merging is not free. For reference numbers the keyword half alone is better (99.3%) than the merged list (87.8%). Good to know before claiming "hybrid always wins".
