"""The real cross-encoder (downloads about 80 MB the first time) and the fake one."""
import pytest

from asktherbi.rerank import CrossEncoderReranker, OverlapReranker


@pytest.fixture(scope="module")
def minilm():
    return CrossEncoderReranker()


PASSAGES = [
    "Mutual funds shall disclose the expense ratio of each scheme daily.",
    "The Bank Rate is revised upwards by 50 basis points from 5.75 per cent to 6.25 per cent.",
    "Lead Bank responsibility for the district of North East Delhi is assigned to Canara Bank.",
]


def test_cross_encoder_puts_the_answering_passage_first(minilm):
    scores = minilm.score("What is the Bank Rate now?", PASSAGES)
    assert len(scores) == 3 and all(isinstance(s, float) for s in scores)
    assert scores.index(max(scores)) == 1


def test_cross_encoder_reads_the_pair_together(minilm):
    # same passages, different question: the order must change
    scores = minilm.score("Which bank leads North East Delhi?", PASSAGES)
    assert scores.index(max(scores)) == 2


def test_cross_encoder_with_no_passages(minilm):
    assert minilm.score("anything", []) == []


def test_overlap_reranker_counts_shared_words():
    r = OverlapReranker()
    assert r.score("bank rate", ["The Bank Rate is 6.25", "repo rate", "nothing here"]) == [1.0, 0.5, 0.0]
    assert r.score("", ["x"]) == [0.0]
