"""Postgres + pgvector: schema, loading, and a plain vector search.

Connection: set DATABASE_URL to any Postgres that has the pgvector extension.
With no DATABASE_URL, a local server from the `pgserver` pip package is started
in ./.pgdata (handy on a PC with no Docker).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import psycopg

from .chunk import chunk_text
from .embed import Embedder
from .models import Circular

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id           text PRIMARY KEY,
    source       text NOT NULL CHECK (source IN ('RBI', 'SEBI')),
    title        text NOT NULL,
    ref_no       text NOT NULL DEFAULT '',
    issued_on    date,
    url          text NOT NULL,
    content_hash text NOT NULL,
    n_chars      integer NOT NULL,
    loaded_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    doc_id      text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index integer NOT NULL,
    text        text NOT NULL,
    n_words     integer NOT NULL,
    embedding   vector({dim}) NOT NULL,
    -- filled by Postgres itself, so keyword search (part 2) can never drift from the text
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS documents_source_date ON documents (source, issued_on DESC);
"""

_local_server = None  # keeps the pgserver handle alive for the life of the process


def database_url(data_dir: str | Path = ".pgdata") -> str:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    try:
        import pgserver
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "Set DATABASE_URL, or `pip install pgserver` to run a local Postgres."
        ) from e
    global _local_server
    if _local_server is None:
        _local_server = pgserver.get_server(Path(data_dir))
    return _local_server.get_uri()


def connect(url: str | None = None) -> psycopg.Connection:
    return psycopg.connect(url or database_url())


def create_schema(conn: psycopg.Connection, dim: int) -> None:
    conn.execute(SCHEMA.format(dim=int(dim)))
    conn.commit()


def to_vector(v: Sequence[float]) -> str:
    """pgvector reads '[0.1,0.2,...]'. Sent as text and cast with ::vector."""
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def embedding_input(title: str, chunk: str) -> str:
    """What gets embedded: the circular's title, then the passage.

    A clause such as 'The limit is raised to 5 lakh' means little alone. With the
    title in front, the vector also carries what the circular is about. Only the
    passage itself is stored in chunks.text.
    """
    return f"{title}\n{chunk}"


def load_circulars(
    conn: psycopg.Connection,
    docs: Iterable[Circular],
    embedder: Embedder,
    target_words: int = 180,
    overlap_words: int = 30,
    batch_size: int = 64,
) -> dict:
    """Insert circulars and their embedded chunks. Safe to run again.

    A circular already stored with the same content hash is skipped. One whose
    text changed is replaced: its row is deleted, which removes its old chunks
    through ON DELETE CASCADE, and it is loaded afresh. Each circular is one
    transaction, so a crash never leaves half a document behind.
    """
    stats = {"loaded": 0, "skipped": 0, "replaced": 0, "empty": 0, "chunks": 0}
    for doc in docs:
        row = conn.execute(
            "SELECT content_hash FROM documents WHERE id = %s", (doc.id,)
        ).fetchone()
        if row and row[0] == doc.content_hash:
            stats["skipped"] += 1
            continue
        chunks = chunk_text(doc.text, target_words, overlap_words)
        if not chunks:
            stats["empty"] += 1
            continue
        vectors: list[list[float]] = []
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            vectors.extend(
                embedder.embed_passages([embedding_input(doc.title, c.text) for c in batch])
            )
        with conn.transaction():
            if row:
                conn.execute("DELETE FROM documents WHERE id = %s", (doc.id,))
                stats["replaced"] += 1
            conn.execute(
                "INSERT INTO documents (id, source, title, ref_no, issued_on, url, content_hash, n_chars)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    doc.id,
                    doc.source,
                    doc.title,
                    doc.ref_no,
                    doc.issued_on or None,
                    doc.url,
                    doc.content_hash,
                    len(doc.text),
                ),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (doc_id, chunk_index, text, n_words, embedding)"
                    " VALUES (%s, %s, %s, %s, %s::vector)",
                    [
                        (doc.id, c.index, c.text, c.n_words, to_vector(v))
                        for c, v in zip(chunks, vectors)
                    ],
                )
        stats["loaded"] += 1
        stats["chunks"] += len(chunks)
    return stats


def vector_search(
    conn: psycopg.Connection, query_vector: Sequence[float], k: int = 5, source: str | None = None
) -> list[dict]:
    """The k passages nearest to the query by cosine distance (uses the HNSW index)."""
    where = "WHERE d.source = %(source)s" if source else ""
    rows = conn.execute(
        f"""
        SELECT c.doc_id, c.chunk_index, d.source, d.title, d.ref_no, d.issued_on, d.url,
               c.text, 1 - (c.embedding <=> %(q)s::vector) AS similarity
        FROM chunks c JOIN documents d ON d.id = c.doc_id
        {where}
        ORDER BY c.embedding <=> %(q)s::vector
        LIMIT %(k)s
        """,
        {"q": to_vector(query_vector), "k": k, "source": source},
    ).fetchall()
    cols = ["doc_id", "chunk_index", "source", "title", "ref_no", "issued_on", "url", "text", "similarity"]
    return [dict(zip(cols, r)) for r in rows]


def counts(conn: psycopg.Connection) -> dict:
    out = {"documents": 0, "chunks": 0, "by_source": {}}
    for source, n_docs, n_chunks, first, last in conn.execute(
        """
        SELECT d.source, count(DISTINCT d.id), count(c.id), min(d.issued_on), max(d.issued_on)
        FROM documents d LEFT JOIN chunks c ON c.doc_id = d.id
        GROUP BY d.source ORDER BY d.source
        """
    ):
        out["by_source"][source] = {
            "documents": n_docs,
            "chunks": n_chunks,
            "from": str(first) if first else "",
            "to": str(last) if last else "",
        }
        out["documents"] += n_docs
        out["chunks"] += n_chunks
    return out
