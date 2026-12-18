"""The real embedding model (downloads about 70 MB the first time)."""
import math

import pytest

from asktherbi.embed import DIM, FastEmbedder, HashEmbedder


@pytest.fixture(scope="module")
def bge():
    return FastEmbedder()


def cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_dimension_and_unit_length(bge):
    v = bge.embed_passages(["Banks shall report frauds within seven days."])[0]
    assert len(v) == DIM == bge.dim
    assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, abs_tol=1e-3)


def test_related_passage_scores_higher_than_unrelated(bge):
    q = bge.embed_query("What KYC documents does a bank need from a customer?")
    related, unrelated = bge.embed_passages([
        "Regulated entities shall obtain officially valid documents to verify customer identity.",
        "Mutual funds shall disclose the expense ratio of each scheme daily.",
    ])
    assert cos(q, related) > cos(q, unrelated)


def test_hash_embedder_is_deterministic_and_unit_length():
    e = HashEmbedder()
    a, b = e.embed_passages(["one two three", "one two three"])
    assert a == b and len(a) == DIM
    assert math.isclose(sum(x * x for x in a), 1.0, abs_tol=1e-9)
