"""Needs a Postgres with pgvector: DATABASE_URL in CI, pgserver on a dev PC.

The database tests use the fake embedder and the fake reranker, so they are
fast and need no model download. The real models are tested in test_embed.py
and test_rerank.py.
"""
import pytest

from asktherbi import db, search
from asktherbi.embed import HashEmbedder
from asktherbi.rerank import OverlapReranker

EMB = HashEmbedder()
RERANK = OverlapReranker()


@pytest.fixture()
def loaded(conn, sample_docs):
    db.create_schema(conn, EMB.dim)
    db.load_circulars(conn, sample_docs, EMB)
    return conn


def test_keyword_search_matches_any_word_not_every_word(loaded):
    # "elephants" is in no circular. An AND query would return nothing.
    hits = search.keyword_search(loaded, "cassette swaps for elephants", k=3)
    assert hits and hits[0]["doc_id"] == "rbi-13717"
    assert hits[0]["score"] >= hits[-1]["score"] > 0


def test_keyword_search_stems_words(loaded):
    # the circular says "Swaps"; the query says "swapping"
    hits = search.keyword_search(loaded, "swapping cassettes", k=3)
    assert hits and hits[0]["doc_id"] == "rbi-13717"


def test_keyword_search_finds_an_exact_reference_number(loaded):
    hits = search.keyword_search(loaded, "RBI/2026-27/251", k=3)
    assert [h["doc_id"] for h in hits] == ["rbi-13693"]


def test_keyword_search_with_only_stop_words_returns_nothing(loaded):
    assert search.keyword_search(loaded, "what is the of and", k=3) == []


def test_keyword_search_uses_the_gin_index(loaded):
    loaded.execute("SET enable_seqscan = off")  # six circulars: the planner would scan otherwise
    plan = "\n".join(r[0] for r in loaded.execute(
        "EXPLAIN SELECT id FROM chunks WHERE tsv @@ to_tsquery('english', 'cassett | swap')"))
    assert "chunks_tsv_gin" in plan


def test_hybrid_scores_are_reciprocal_rank_fusion(loaded):
    q = "cassette swaps in ATMs"
    hits = search.hybrid_search(loaded, q, EMB.embed_query(q), k=10)
    assert hits
    for h in hits:
        want = sum(1 / (search.RRF_K + r) for r in (h["kw_rank"], h["vec_rank"]) if r is not None)
        assert h["score"] == pytest.approx(want)
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    assert len({(h["doc_id"], h["chunk_index"]) for h in hits}) == len(hits)  # no passage twice


def test_hybrid_puts_a_passage_found_by_both_searches_first(loaded):
    q = "cassette swaps in ATMs"
    top = search.hybrid_search(loaded, q, EMB.embed_query(q), k=1)[0]
    assert top["kw_rank"] is not None and top["vec_rank"] is not None
    assert top["doc_id"] == "rbi-13717"


def test_hybrid_keeps_vector_hits_when_no_keyword_matches(loaded):
    q = "what is the of and"  # all stop words: the keyword list is empty
    hits = search.hybrid_search(loaded, q, EMB.embed_query(q), k=5)
    assert len(hits) == 5 and all(h["kw_rank"] is None for h in hits)


def test_rerank_sorts_by_the_reranker_score_and_keeps_the_fused_score(loaded):
    hits = search.search(loaded, "digital accessibility timeline extension", EMB, RERANK, mode="rerank", k=4)
    assert len(hits) == 4
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    assert hits[0]["doc_id"] == "sebi-105523" and "fused_score" in hits[0]


@pytest.mark.parametrize("mode", search.MODES)
def test_every_mode_returns_at_most_k_hits_with_the_same_fields(loaded, mode):
    hits = search.search(loaded, "lead bank accounts of non-resident banks", EMB, RERANK, mode=mode, k=3)
    assert 0 < len(hits) <= 3
    for h in hits:
        assert {"doc_id", "chunk_index", "source", "title", "url", "text", "score"} <= set(h)


@pytest.mark.parametrize("mode", search.MODES)
def test_source_filter_in_every_mode(loaded, mode):
    hits = search.search(loaded, "review of significant indices", EMB, RERANK, mode=mode, k=5, source="SEBI")
    assert hits and {h["source"] for h in hits} == {"SEBI"}


def test_unknown_mode_and_missing_reranker_are_errors(loaded):
    with pytest.raises(ValueError):
        search.search(loaded, "anything", EMB, RERANK, mode="magic")
    with pytest.raises(ValueError):
        search.search(loaded, "anything", EMB, None, mode="rerank")


def test_keyword_ranks_by_how_many_different_query_words_match(loaded):
    # "2026" is in nearly every passage; "cassette" is in one circular. A passage
    # with both must beat any passage that only repeats "2026".
    hits = search.keyword_search(loaded, "2026 2026 2026 cassette", k=5)
    assert hits[0]["doc_id"] == "rbi-13717" and hits[0]["matched"] == 2
    assert [h["matched"] for h in hits] == sorted((h["matched"] for h in hits), reverse=True)
    assert all(h["matched"] <= h["score"] < h["matched"] + 1 for h in hits)


def test_hybrid_keeps_an_exact_reference_number_near_the_top(loaded):
    # The fake embedder knows nothing about reference numbers, so the vector half
    # is noise here. The keyword half must still carry the right circular through.
    q = "HO/53/12/13(2)2026-ITD5-M2IPC/I/24856/2026"
    hits = search.hybrid_search(loaded, q, EMB.embed_query(q), k=5)
    assert ("sebi-105523", 1) in {(h["doc_id"], h["kw_rank"]) for h in hits}
