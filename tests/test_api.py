from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from asktherbi import db
from asktherbi.api import create_app
from asktherbi.embed import HashEmbedder
from asktherbi.rerank import OverlapReranker


class FakeLLM:
    model = "fake"

    def json(self, messages, schema):
        return {"found": True, "answer": "A committee of the board."}, {"prompt": 9, "completion": 3}


class DownLLM:
    model = "down"

    def json(self, messages, schema):
        raise ConnectionError("no LLM")


@pytest.fixture()
def client_for(conn, sample_docs):
    emb = HashEmbedder()
    db.create_schema(conn, emb.dim)
    db.load_circulars(conn, sample_docs, emb)
    conn.commit()

    @contextmanager
    def connect():
        yield conn

    return lambda llm: TestClient(create_app(emb, OverlapReranker(), llm, connect, threshold=0.3))


def test_ask_answers_refuses_and_reports_speed_and_cost(client_for):
    with client_for(FakeLLM()) as c:
        yes = c.post("/ask", json={"question": "who can monitor cassette swaps in ATMs"}).json()
        no = c.post("/ask", json={"question": "zebra giraffe walrus penguin"}).json()
        stats = c.get("/stats").json()
        assert c.get("/health").json() == {"ok": True, "circulars": 6}
    assert yes["answered"] and yes["citation"]["ref_no"] == "RBI/2026-27/273"
    assert yes["electricity_rs_estimate"] >= 0 and yes["seconds"] >= 0
    assert not no["answered"] and no["citation"] is None and no["refusal_reason"] == "low_score"
    assert (stats["questions"], stats["answered"], stats["refused"]) == (2, 1, 1)


def test_a_dead_llm_is_a_503_not_a_guess(client_for):
    with client_for(DownLLM()) as c:
        assert c.post("/ask", json={"question": "who can monitor cassette swaps in ATMs"}).status_code == 503


def test_an_empty_question_is_rejected(client_for):
    with client_for(FakeLLM()) as c:
        assert c.post("/ask", json={"question": ""}).status_code == 422
