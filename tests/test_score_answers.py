from pathlib import Path

import pytest

from asktherbi import score_answers as S
from asktherbi.evaluate import read_questions

PART = {"doc_id": "rbi-1", "source": "RBI", "ref_no": "", "title": "T", "issued_on": "", "url": "u", "extract": "kept for six months"}
OTHER = {**PART, "doc_id": "rbi-2", "extract": "kept for a year"}
Q = {"id": "a", "question": "how long", "expect": ["rbi-1"], "fact": "six months"}
NONE = {"id": "n", "question": "gold price", "expect": []}


def row(id="a", found=True, answer="Six months", score=5.0):
    return {"id": id, "model": "m", "score": score, "parts": [PART, OTHER], "retrieved": ["rbi-1"], "keyword_top": "rbi-2",
            "reply": {"found": found, "answer": answer}, "timing": {"total_s": 2.0}}


@pytest.mark.parametrize("q, r, want", [
    (Q, row(), "right"),
    (Q, row(answer="It is kept"), "no_fact"),
    (Q, row(answer="A year"), "wrong_circular"),
    (Q, row(found=False), "missed"),
    (Q, row(score=-9), "missed"),
    (NONE, row(id="n", found=False), "refused"),
    (NONE, row(id="n"), "made_up"),
])
def test_outcomes(q, r, want):
    assert S.outcome(q, r, 0.0) == want


def test_score_counts_and_baselines():
    out = S.score([Q, NONE], [row(), row(id="n", score=-9)], 0.0)
    assert (out["right_answer_right_circular"], out["refused_when_it_should"]) == (1, 1)
    assert (out["baseline_keyword_top_hit_right"], out["baseline_search_top_hit_right"]) == (0, 1)
    assert out["refusal_reasons"] == {"low_score": 1}


def test_a_missing_row_is_an_error_not_a_pass():
    with pytest.raises(ValueError):
        S.score([Q, NONE], [row()], 0.0)


def test_the_question_set_is_40_answerable_and_10_not_and_new():
    qs = read_questions(S.QUESTIONS)
    assert (sum(bool(q["expect"]) for q in qs), sum(not q["expect"] for q in qs)) == (40, 10)
    earlier = {d for q in read_questions(Path("eval/questions.jsonl")) for d in q["expect"]}
    assert not earlier & {d for q in qs for d in q["expect"]}
