"""Needs a Postgres with pgvector: DATABASE_URL in CI, pgserver on a dev PC."""
import dataclasses

from asktherbi import db
from asktherbi.embed import HashEmbedder

EMB = HashEmbedder()


def test_schema_has_vector_and_keyword_indexes(conn):
    db.create_schema(conn, EMB.dim)
    db.create_schema(conn, EMB.dim)  # running it twice is fine
    idx = {r[0]: r[1] for r in conn.execute(
        "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunks'")}
    assert "hnsw" in idx["chunks_embedding_hnsw"] and "vector_cosine_ops" in idx["chunks_embedding_hnsw"]
    assert "gin" in idx["chunks_tsv_gin"]
    typ = conn.execute(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute"
        " WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'").fetchone()[0]
    assert typ == "vector(384)"


def test_load_sample_counts_and_metadata(conn, sample_docs):
    db.create_schema(conn, EMB.dim)
    stats = db.load_circulars(conn, sample_docs, EMB)
    assert stats["loaded"] == len(sample_docs) and stats["skipped"] == 0
    totals = db.counts(conn)
    assert totals["documents"] == len(sample_docs)
    assert totals["chunks"] == stats["chunks"] > len(sample_docs)
    assert set(totals["by_source"]) == {"RBI", "SEBI"}
    # every chunk has a vector and a keyword index entry, and belongs to a document
    bad = conn.execute(
        "SELECT count(*) FROM chunks WHERE embedding IS NULL OR tsv IS NULL OR length(text) = 0"
    ).fetchone()[0]
    assert bad == 0
    dated = conn.execute("SELECT count(*) FROM documents WHERE issued_on IS NOT NULL").fetchone()[0]
    assert dated == len(sample_docs)


def test_loading_twice_changes_nothing(conn, sample_docs):
    db.create_schema(conn, EMB.dim)
    db.load_circulars(conn, sample_docs, EMB)
    before = db.counts(conn)
    again = db.load_circulars(conn, sample_docs, EMB)
    assert again["loaded"] == 0 and again["skipped"] == len(sample_docs)
    assert db.counts(conn) == before


def test_changed_circular_replaces_its_old_chunks(conn, sample_docs):
    db.create_schema(conn, EMB.dim)
    db.load_circulars(conn, sample_docs, EMB)
    doc = sample_docs[0]
    shorter = dataclasses.replace(doc, text="This circular stands withdrawn with immediate effect.")
    stats = db.load_circulars(conn, [shorter], EMB)
    assert stats["replaced"] == 1 and stats["loaded"] == 1
    rows = conn.execute("SELECT text FROM chunks WHERE doc_id = %s", (doc.id,)).fetchall()
    assert rows == [("This circular stands withdrawn with immediate effect.",)]
    assert db.counts(conn)["documents"] == len(sample_docs)


def test_vector_search_finds_a_chunk_by_its_own_vector(conn, sample_docs):
    db.create_schema(conn, EMB.dim)
    db.load_circulars(conn, sample_docs, EMB)
    doc_id, idx, title, text = conn.execute(
        "SELECT c.doc_id, c.chunk_index, d.title, c.text FROM chunks c JOIN documents d ON d.id = c.doc_id"
        " ORDER BY c.id OFFSET 3 LIMIT 1").fetchone()
    q = EMB.embed_passages([db.embedding_input(title, text)])[0]
    hits = db.vector_search(conn, q, k=3)
    assert (hits[0]["doc_id"], hits[0]["chunk_index"]) == (doc_id, idx)
    assert hits[0]["similarity"] > 0.999
    assert hits[0]["similarity"] >= hits[1]["similarity"] >= hits[2]["similarity"]


def test_source_filter(conn, sample_docs):
    db.create_schema(conn, EMB.dim)
    db.load_circulars(conn, sample_docs, EMB)
    hits = db.vector_search(conn, EMB.embed_query("mutual fund disclosure"), k=5, source="SEBI")
    assert hits and {h["source"] for h in hits} == {"SEBI"}


def test_keyword_column_matches_stemmed_words(conn, sample_docs):
    db.create_schema(conn, EMB.dim)
    db.load_circulars(conn, sample_docs, EMB)
    n = conn.execute(
        "SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery('english', 'banks')").fetchone()[0]
    assert n > 0
