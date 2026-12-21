"""Search: by keyword, by meaning, both fused, then reranked.

Four modes, each built on the one before:

  keyword  Postgres full-text search on chunks.tsv (GIN index).
  vector   Nearest passages by cosine distance on chunks.embedding (HNSW index).
  hybrid   Both lists merged with Reciprocal Rank Fusion, in one SQL statement.
  rerank   The hybrid candidates re-scored by a cross-encoder, best first.
"""
from __future__ import annotations

from typing import Sequence

import psycopg

from . import db
from .db import to_vector
from .embed import Embedder
from .rerank import Reranker

MODES = ("keyword", "vector", "hybrid", "rerank")
RRF_K = 60  # the constant from the RRF paper (Cormack et al., 2009)

_COLS = ["doc_id", "chunk_index", "source", "title", "ref_no", "issued_on", "url", "text"]
_SELECT = "c.doc_id, c.chunk_index, d.source, d.title, d.ref_no, d.issued_on, d.url, c.text"

# plainto_tsquery stems the words and drops stop words, but joins them with AND:
# a passage must hold every word of the question, which almost none does.
# Swapping & for | turns it into "any of these words".
#
# Ranking is in two steps, because Postgres's ts_rank_cd has no idea which words
# are rare: to it, "2026" counts as much as "cassette".
#   1. matched: how many different query words the passage holds. More is better.
#   2. ts_rank_cd breaks ties: the words appear more often and closer together.
# rank / (rank + 1) is always below 1, so adding it to `matched` gives one number
# that sorts by step 1 first and step 2 second.
_KEYWORD_Q = """
    SELECT replace(plainto_tsquery('english', %(text)s)::text, '&', '|')::tsquery AS tsq,
           tsvector_to_array(to_tsvector('english', %(text)s)) AS words
"""
_KEYWORD_SCORE = """
    LATERAL (SELECT count(*) AS matched FROM unnest(q.words) w
             WHERE w = ANY (tsvector_to_array(c.tsv))) m,
    LATERAL (SELECT ts_rank_cd(c.tsv, q.tsq) AS rank) r,
    LATERAL (SELECT (m.matched + r.rank / (r.rank + 1))::float8 AS score) s
"""


def _rows(cur, extra: Sequence[str]) -> list[dict]:
    cols = _COLS + list(extra)
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def keyword_search(
    conn: psycopg.Connection, text: str, k: int = 5, source: str | None = None
) -> list[dict]:
    """Passages that share words with the query: most different words first."""
    where = "AND d.source = %(source)s" if source else ""
    cur = conn.execute(
        f"""
        WITH q AS ({_KEYWORD_Q})
        SELECT {_SELECT}, s.score, m.matched
        FROM chunks c JOIN documents d ON d.id = c.doc_id, q, {_KEYWORD_SCORE}
        WHERE c.tsv @@ q.tsq {where}
        ORDER BY s.score DESC, c.id
        LIMIT %(k)s
        """,
        {"text": text, "k": k, "source": source},
    )
    return _rows(cur, ["score", "matched"])


def vector_search(
    conn: psycopg.Connection, query_vector: Sequence[float], k: int = 5, source: str | None = None
) -> list[dict]:
    """Passages nearest to the query by meaning. Score is cosine similarity."""
    hits = db.vector_search(conn, query_vector, k, source)
    for h in hits:
        h["score"] = h.pop("similarity")
    return hits


def hybrid_search(
    conn: psycopg.Connection,
    text: str,
    query_vector: Sequence[float],
    k: int = 5,
    source: str | None = None,
    pool: int = 30,
) -> list[dict]:
    """Keyword and vector results merged with Reciprocal Rank Fusion.

    The two searches score in different units (a ts_rank number and a cosine
    similarity), so the scores cannot be added. RRF ignores the scores and uses
    only each passage's position in each list: score = sum of 1 / (60 + rank).
    A passage found by both searches beats one found high up by only one.

    Ties go to the keyword hit. Typing a reference number gives one keyword hit
    at rank 1 and thirty vector guesses, and rank 1 in each list scores the same.
    """
    kw_where = "AND d.source = %(source)s" if source else ""
    vec_where = "WHERE d.source = %(source)s" if source else ""
    cur = conn.execute(
        f"""
        WITH q AS ({_KEYWORD_Q}),
        kw AS (
            SELECT c.id, row_number() OVER (ORDER BY s.score DESC, c.id) AS r
            FROM chunks c JOIN documents d ON d.id = c.doc_id, q, {_KEYWORD_SCORE}
            WHERE c.tsv @@ q.tsq {kw_where}
            ORDER BY r LIMIT %(pool)s
        ),
        vec AS (
            SELECT id, row_number() OVER () AS r FROM (
                SELECT c.id
                FROM chunks c JOIN documents d ON d.id = c.doc_id
                {vec_where}
                ORDER BY c.embedding <=> %(q)s::vector
                LIMIT %(pool)s
            ) nearest
        ),
        fused AS (
            SELECT coalesce(kw.id, vec.id) AS id, kw.r AS kw_rank, vec.r AS vec_rank,
                   coalesce(1.0 / (%(rrf)s + kw.r), 0) + coalesce(1.0 / (%(rrf)s + vec.r), 0) AS score
            FROM kw FULL OUTER JOIN vec ON kw.id = vec.id
        )
        SELECT {_SELECT}, f.score::float8, f.kw_rank, f.vec_rank
        FROM fused f JOIN chunks c ON c.id = f.id JOIN documents d ON d.id = c.doc_id
        ORDER BY f.score DESC, f.kw_rank NULLS LAST, c.id
        LIMIT %(k)s
        """,
        {"text": text, "q": to_vector(query_vector), "k": k, "source": source,
         "pool": pool, "rrf": RRF_K},
    )
    return _rows(cur, ["score", "kw_rank", "vec_rank"])


def rerank_input(hit: dict) -> str:
    """What the reranker reads for a passage: the circular's title, then the passage."""
    return f"{hit['title']}\n{hit['text']}"


def search(
    conn: psycopg.Connection,
    text: str,
    embedder: Embedder,
    reranker: Reranker | None = None,
    mode: str = "rerank",
    k: int = 5,
    source: str | None = None,
    pool: int = 30,
) -> list[dict]:
    """One entry point for all four modes. Returns the k best passages, best first."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "keyword":
        return keyword_search(conn, text, k, source)
    qv = embedder.embed_query(text)
    if mode == "vector":
        return vector_search(conn, qv, k, source)
    if mode == "hybrid":
        return hybrid_search(conn, text, qv, k, source, pool)
    if reranker is None:
        raise ValueError("mode 'rerank' needs a reranker")
    return rerank(text, hybrid_search(conn, text, qv, pool, source, pool), reranker, k)


def rerank(text: str, candidates: list[dict], reranker: Reranker, k: int = 5) -> list[dict]:
    """Re-score candidate passages with the reranker and return the k best."""
    scores = reranker.score(text, [rerank_input(h) for h in candidates])
    for hit, s in zip(candidates, scores):
        hit["fused_score"] = hit["score"]
        hit["score"] = float(s)
    candidates.sort(key=lambda h: -h["score"])  # stable: ties keep the first-stage order
    return candidates[:k]
