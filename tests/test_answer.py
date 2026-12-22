"""The answer step with a fake LLM: what is shown, what is refused, and why."""
import pytest

from asktherbi import answer as A
from asktherbi import db
from asktherbi.embed import HashEmbedder
from asktherbi.rerank import OverlapReranker

EMB, RERANK = HashEmbedder(), OverlapReranker()


class FakeLLM:
    model = "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def json(self, messages, schema):
        self.calls.append(messages)
        return self.reply, {"prompt": 1, "completion": 1}


def part(**kw):
    return {"doc_id": "rbi-1", "source": "RBI", "ref_no": "RBI/1", "title": "Small Finance Banks", "issued_on": "",
            "url": "u", "extract": "The rate is 8.50 per cent from October 01, 2026, up to ₹10,000 crore.", **kw}


@pytest.fixture()
def loaded(conn, sample_docs):
    db.create_schema(conn, EMB.dim)
    db.load_circulars(conn, sample_docs, EMB)
    return conn


def ask(conn, reply, question="who can monitor cassette swaps in ATMs", threshold=0.1):
    llm = FakeLLM(reply)
    return A.answer(conn, question, EMB, RERANK, llm, threshold), llm


def test_citation_comes_from_the_database_not_the_model(loaded):
    res, llm = ask(loaded, {"found": True, "answer": "A committee of the board."})
    assert res.answered and res.citation["doc_id"] == "rbi-13717"
    assert res.citation["ref_no"] == "RBI/2026-27/273" and res.citation["url"].startswith("https://www.rbi.org.in/")
    assert "Cassette" in llm.calls[0][1]["content"]


def test_low_score_refuses_without_calling_the_llm(loaded):
    res, llm = ask(loaded, {"found": True, "answer": "x"}, threshold=99)
    assert not res.answered and res.reason == "low_score" and res.answer == A.REFUSAL
    assert llm.calls == [] and res.citation is None


@pytest.mark.parametrize("reply, reason", [
    ({"found": False, "answer": "8.5"}, "model_declined"),
    ({}, "model_declined"),
    (None, "model_declined"),
    ({"found": True, "answer": " "}, "model_declined"),
    ({"found": True, "answer": "The rate is 9.25 per cent"}, "not_in_source"),
    ({"found": True, "answer": "Customers receive free insurance"}, "not_in_source"),
    ({"found": True, "answer": "The rate is 8.5 per cent, up to 10000 crore"}, None),
    ({"found": True, "answer": "From 1 October 2026"}, None),
])
def test_checks_on_the_reply(reply, reason):
    assert A.check(reply, [part()])[0] == reason


def test_the_source_is_the_extract_that_backs_the_answer():
    parts = [part(extract="revised from 5.50 per cent to 5.75 per cent"), part(extract="revised to 6.25 per cent")]
    assert A.find_source("6.25 per cent", parts) == 1
    assert A.find_source("5.75 per cent", parts) == 0
    assert A.find_source("7 per cent", parts) is None


def test_a_tie_goes_to_the_higher_ranked_extract():
    assert A.find_source("6.25 per cent", [part(extract="to 6.25 per cent"), part(extract="at 6.25 per cent")]) == 0


def test_numbers_ignore_commas_zero_padding_trailing_zeros_and_footnote_marks():
    assert A.numbers("8.50, 10,000 and 08:00 by Executives1") == {"8.5", "10000", "8", "0"}


def test_entity_rule_drops_other_kinds_of_bank():
    hits = [{"title": "Commercial Banks – KYC"}, {"title": "Small Finance Banks – KYC"}, {"title": "Cassette swaps"}]
    kept = [h["title"] for h in A.prefer_named_entity("What must a small finance bank do?", hits)]
    assert kept == ["Small Finance Banks – KYC", "Cassette swaps"]


@pytest.mark.parametrize("question", ["What is the repo rate?", "Do payments banks need this?"])
def test_entity_rule_leaves_the_list_alone_when_it_cannot_help(question):
    hits = [{"title": "Commercial Banks – KYC"}, {"title": "Small Finance Banks – KYC"}]
    assert A.prefer_named_entity(question, hits) == hits


def test_extract_is_the_window_that_holds_the_answer():
    text = " ".join(["filler"] * 150 + ["the", "penal", "rate", "is", "nine"] + ["other"] * 150)
    got = A.extracts("penal rate", [part(text=text)], RERANK)[0]["extract"]
    assert "penal rate is nine" in got and len(got.split()) == A.WINDOW_WORDS


def test_windows_cover_every_word():
    words = [str(i) for i in range(233)]
    assert {w for win in A.windows(" ".join(words)) for w in win.split()} == set(words)


def test_contact_details_are_dropped_and_figures_are_kept():
    text = "Limit 20,000 Crore by 30 June 2026. Tel. No. 000-00000000 Email: someone@example.test"
    assert A.drop_contacts(text).split() == "Limit 20,000 Crore by 30 June 2026. Email:".split()
