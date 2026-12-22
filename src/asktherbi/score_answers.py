"""Score answers and refusals on the 50-question set, from saved replies.

`run` asks every question once and saves each row as it goes, so a stopped run
carries on where it left off. `score` needs only that file: it replays the saved
LLM replies through the same checks the API uses. That is what CI runs on every
push, with no LLM and no key.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

from .answer import PART_FIELDS, answer, finish, retrieve
from .evaluate import percentile, read_questions
from .search import keyword_search

QUESTIONS = Path("eval/answer_questions.jsonl")
SAVED = Path("results/answers.jsonl")
# Laptop CPU package power under full load, and a household tariff. Both are assumptions.
WATTS, RS_PER_KWH = 45, 8.0


def rupees(seconds: float) -> float:
    return seconds * WATTS / 3_600_000 * RS_PER_KWH


def run(conn, embedder, reranker, llm, questions: list[dict], out: Path, threshold: float) -> int:
    done = {r["id"] for r in read_questions(out)} if out.exists() else set()
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    for q in questions:
        if q["id"] in done:
            continue
        res = answer(conn, q["question"], embedder, reranker, llm, threshold)
        kw = keyword_search(conn, q["question"], 1)
        row = {
            "id": q["id"], "question": q["question"], "model": llm.model, "score": res.score,
            "retrieved": res.retrieved, "keyword_top": kw[0]["doc_id"] if kw else "",
            "parts": res.parts, "reply": res.llm_reply, "timing": res.timing, "tokens": res.tokens,
        }
        with out.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        n += 1
        print(q["id"], res.answered, res.reason, res.citation and res.citation["doc_id"], q["expect"],
              res.timing["total_s"], res.answer[:110], file=sys.stderr, flush=True)
    return n


def outcome(q: dict, row: dict, threshold: float) -> str:
    """right, no_fact, wrong_circular, missed (answerable) or refused, made_up (not answerable)."""
    res = finish(q["question"], row["score"], row["parts"], row["reply"], threshold)
    if not q["expect"]:
        return "made_up" if res.answered else "refused"
    if not res.answered:
        return "missed"
    if res.citation["doc_id"] not in q["expect"]:
        return "wrong_circular"
    return "right" if re.search(q["fact"], res.answer, re.I) else "no_fact"


def score(questions: list[dict], rows: list[dict], threshold: float) -> dict:
    by_id = {r["id"]: r for r in rows}
    missing = [q["id"] for q in questions if q["id"] not in by_id]
    if missing:
        raise ValueError(f"no saved answer for {missing}")
    outcomes = {q["id"]: outcome(q, by_id[q["id"]], threshold) for q in questions}
    count = lambda *names: sum(o in names for o in outcomes.values())
    ask = [q for q in questions if q["expect"]]
    none = [q for q in questions if not q["expect"]]
    shown = count("right", "no_fact", "wrong_circular", "made_up")
    total = [by_id[q["id"]]["timing"]["total_s"] for q in questions]
    llm_used = [by_id[q["id"]]["timing"]["total_s"] for q in questions if by_id[q["id"]]["reply"] is not None]
    top = lambda q, key: (by_id[q["id"]][key] or [""])[0] if key == "retrieved" else by_id[q["id"]][key]
    return {
        "model": sorted({r["model"] for r in rows}),
        "threshold": threshold,
        "answerable": len(ask),
        "unanswerable": len(none),
        "right_answer_right_circular": count("right"),
        "right_circular_cited": count("right", "no_fact"),
        "refused_when_it_should": count("refused"),
        "refused_when_it_should_not": count("missed"),
        "answers_shown": shown,
        "answers_shown_that_were_right": count("right"),
        "refusal_reasons": _reasons(questions, by_id, threshold),
        "baseline_keyword_top_hit_right": sum(top(q, "keyword_top") in q["expect"] for q in ask),
        "baseline_search_top_hit_right": sum(top(q, "retrieved") in q["expect"] for q in ask),
        "right_circular_in_top3": sum(bool(set(by_id[q["id"]]["retrieved"]) & set(q["expect"])) for q in ask),
        "seconds_p50": round(statistics.median(total), 1),
        "seconds_p95": round(percentile(total, 0.95), 1),
        "seconds_p50_when_llm_called": round(statistics.median(llm_used), 1) if llm_used else 0,
        "electricity_rs_per_answer_estimate": round(rupees(statistics.mean(total)), 4),
        "outcomes": outcomes,
    }


def _reasons(questions, by_id, threshold) -> dict:
    out: dict[str, int] = {}
    for q in questions:
        r = by_id[q["id"]]
        reason = finish(q["question"], r["score"], r["parts"], r["reply"], threshold).reason
        if reason:
            out[reason] = out.get(reason, 0) + 1
    return out
