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
