from pathlib import Path

import pytest

from asktherbi import evaluate
from asktherbi.evaluate import percentile

QUESTIONS = Path(__file__).resolve().parent.parent / "eval" / "questions.jsonl"


def test_first_hit_rank():
    assert evaluate.first_hit_rank(["a", "b", "c"], ["c"]) == 3
    assert evaluate.first_hit_rank(["a", "b", "b"], ["b", "z"]) == 2
    assert evaluate.first_hit_rank(["a"], ["z"]) is None
    assert evaluate.first_hit_rank([], ["z"]) is None


def test_summarise():
    s = evaluate.summarise([1, 2, None, 6])
    assert s == {"n": 4, "hit_at_1": 0.25, "hit_at_5": 0.5, "mrr_at_10": round((1 + 0.5 + 1 / 6) / 4, 3)}
    assert evaluate.summarise([])["n"] == 0


def test_a_rank_past_ten_scores_nothing():
    assert evaluate.summarise([11])["mrr_at_10"] == 0.0


def test_run_scores_by_circular_and_lists_misses():
    questions = [
        {"id": "q1", "kind": "plain", "question": "one", "expect": ["d1"]},
        {"id": "q2", "kind": "entity", "question": "two", "expect": ["d2", "d3"]},
        {"id": "q3", "kind": "entity", "question": "three", "expect": ["d9"]},
    ]
    answers = {"one": ["d1", "d5"], "two": ["d5", "d3"], "three": ["d5"]}
    out = evaluate.run(questions, lambda text: [{"doc_id": d} for d in answers[text]])
    assert out["n"] == 3 and out["hit_at_1"] == pytest.approx(0.333)
    assert out["hit_at_5"] == pytest.approx(0.667)
    assert out["missed_top5"] == ["q3"]
    assert out["by_kind"]["entity"]["n"] == 2 and out["by_kind"]["plain"]["hit_at_1"] == 1.0
    assert out["ms_p50"] >= 0


def test_the_question_file_is_well_formed():
    qs = evaluate.read_questions(QUESTIONS)
    assert len(qs) >= 50
    assert len({q["id"] for q in qs}) == len(qs)
    assert len({q["question"] for q in qs}) == len(qs)
    for q in qs:
        assert q["kind"] in {"plain", "entity"}
        assert q["question"].endswith("?") and len(q["question"]) > 15
        assert q["expect"] and all(e.startswith(("rbi-", "sebi-")) for e in q["expect"])


def test_percentile_is_never_below_the_median():
    assert percentile([2.0, 33.0], 0.95) == 33.0
    assert percentile(list(range(1, 101)), 0.95) == 95
    assert percentile([7.0], 0.95) == 7.0
