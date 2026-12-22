"""Answer a question with the circular cited, or refuse.

    question -> search + rerank -> entity rule -> score gate -> short extracts -> LLM -> checks

A refusal is a normal result, not an error. Three things can cause one:

  low_score      the best passage scores under the threshold. The LLM is never called.
  model_declined the LLM says the extracts do not answer the question.
  not_in_source  no extract backs the answer: a number in it appears in none of them,
                 or too few of its words do.

The LLM never writes the citation, and is not asked which extract it used: on the
development questions Phi-3 mini gave the right answer with the wrong extract
number. The code finds the extract that backs the answer, then takes the circular's
number, date and link from the database. A made-up reference number cannot reach
the reader.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .llm import LLM
from .rerank import Reranker
from .search import search

EXTRACTS = 3
MIN_SUPPORT = 0.5  # share of the answer's words that must be in the cited extract
WINDOW_WORDS = 80
STEP_WORDS = 40
THRESHOLD_FILE = Path(__file__).resolve().parents[2] / "results" / "threshold.json"
REFUSAL = "No circular in this collection answers that."

SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "answer": {"type": "string", "maxLength": 300},
    },
    "required": ["found", "answer"],
    "additionalProperties": False,
}
SYSTEM = (
    "You answer questions about Indian financial regulation using only the numbered extracts. "
    "Reply in JSON. found: false if the extracts do not answer the question. "
    "answer: one short sentence with the exact figures, dates or names from the extracts."
)

PART_FIELDS = ("doc_id", "source", "ref_no", "title", "issued_on", "url", "extract")


def load_threshold(path: Path = THRESHOLD_FILE) -> float:
    """The score cut chosen on the development questions (eval/calibrate.py)."""
    return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])


# Regulated entity types. RBI often issues one rule several times, once per type.
ENTITIES = {
    "small finance": r"small finance bank",
    "payments": r"payments? bank",
    "regional rural": r"regional rural bank|\brrb",
    "local area": r"local area bank",
    "urban co-op": r"urban co-?operative|\bucb",
    "rural co-op": r"rural co-?operative|\brcb",
    "aifi": r"all[- ]india financial institution|\baifi",
    "nbfc": r"non-banking financial compan|\bnbfc|housing finance compan",
    "commercial": r"commercial bank",
}


def entities(text: str) -> set[str]:
    return {name for name, pat in ENTITIES.items() if re.search(pat, text, re.I)}


def prefer_named_entity(question: str, hits: list[dict]) -> list[dict]:
    """Drop circulars written for a different kind of bank than the one asked about.

    Applies only when the question names one kind and some hit's title names it.
    Circulars whose title names no kind apply to everyone and always stay.
    """
    asked = entities(question)
    if len(asked) != 1 or not any(asked & entities(h["title"]) for h in hits):
        return hits
    return [h for h in hits if not entities(h["title"]) or asked & entities(h["title"])]


_CONTACT = re.compile(r"\S+@\S+|(?:Tel(?:ephone)?|Phone|Ph|Fax|Mobile)\b\.?\s*(?:No)?\.?\s*:?\s*[+\d][\d\s/()-]{6,}\d", re.I)


def drop_contacts(text: str) -> str:
    """Officials sign circulars with an email and a phone number. An answer never needs them."""
    return _CONTACT.sub("", text)


def windows(text: str, size: int = WINDOW_WORDS, step: int = STEP_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    starts = list(range(0, len(words) - size, step)) + [len(words) - size]
    return [" ".join(words[s : s + size]) for s in starts]


def extracts(question: str, hits: list[dict], reranker: Reranker, n: int = EXTRACTS) -> list[dict]:
    """The best 80-word stretch of each of the top n passages.

    A shorter prompt is quicker on a CPU and leaves a small model less to get lost in.
    """
    out = []
    for hit in hits[:n]:
        cands = windows(drop_contacts(hit["text"]))
        scores = reranker.score(question, [f"{hit['title']}\n{c}" for c in cands])
        out.append({**hit, "extract": cands[max(range(len(cands)), key=lambda i: scores[i])]})
    return out


def build_messages(question: str, parts: list[dict]) -> list[dict]:
    body = "\n\n".join(f"[{i}] {short_title(p['title'])}\n{p['extract']}" for i, p in enumerate(parts, 1))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{body}\n\nQuestion: {question}"},
    ]


def short_title(title: str) -> str:
    return re.sub(r"^Reserve Bank of India \((.*?)\)(.*)$", r"\1\2", title)[:140]


# A digit glued to a letter is a footnote mark ("Executives1") or a code ("R012"), not a figure.
_NUM = re.compile(r"(?<![A-Za-z\d.,])\d[\d,]*(?:\.\d+)?")
_STOP = set("a an and are as at be by can for from has have if in is it its may must not of on or shall should such "
            "that the their this to under was were which who will with within yes no".split())


def numbers(text: str) -> set[str]:
    out = set()
    for raw in _NUM.findall(text):
        n = raw.replace(",", "")
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.add(n.lstrip("0") or "0")
    return out


def words(text: str) -> set[str]:
    """Content words, cut to six letters so "exempted" matches "exemption"."""
    return {w[:6] for w in re.findall(r"[a-z][a-z0-9]+", text.lower()) if w not in _STOP}


def find_source(answer: str, parts: list[dict]) -> int | None:
    """Index of the extract that backs the answer, or None.

    It must hold every number in the answer and at least half of its content words.
    The best word match wins. A tie goes to the extract search ranked higher.
    """
    nums, said = numbers(answer), words(answer)
    best, best_support = None, 0.0
    for i, part in enumerate(parts):
        text = part["title"] + " " + part["extract"]
        if not nums <= numbers(text):
            continue
        support = len(said & words(text)) / len(said) if said else 1.0
        if support >= MIN_SUPPORT and support > best_support:
            best, best_support = i, support
    return best


def check(reply: dict | None, parts: list[dict]) -> tuple[str | None, int | None]:
    """(why this reply cannot be shown, the extract that backs it). One of them is None."""
    answer = str((reply or {}).get("answer") or "").strip()
    if not reply or reply.get("found") is not True or not answer:
        return "model_declined", None
    i = find_source(answer, parts)
    return ("not_in_source", None) if i is None else (None, i)


@dataclass
class Result:
    question: str
    answered: bool
    answer: str
    reason: str = ""  # why it refused, "" when it answered
    citation: dict | None = None
    score: float | None = None
    llm_reply: dict | None = None
    retrieved: list[str] = field(default_factory=list)
    parts: list[dict] = field(default_factory=list)  # the extracts the LLM was shown
    timing: dict = field(default_factory=dict)
    tokens: dict = field(default_factory=dict)


def retrieve(conn, question: str, embedder, reranker, pool: int = 30) -> list[dict]:
    hits = search(conn, question, embedder, reranker, "rerank", 10, None, pool)
    return prefer_named_entity(question, hits)


def finish(question: str, score: float | None, parts: list[dict], reply: dict | None, threshold: float) -> Result:
    """Turn a score, the extracts and the LLM's reply into an answer or a refusal.

    Pure logic: no database and no LLM. The CI gate replays saved replies through it.
    """
    res = Result(question, False, REFUSAL, score=score, llm_reply=reply)
    if score is None or score < threshold:
        res.reason = "low_score"
        return res
    reason, i = check(reply, parts)
    res.reason = reason or ""
    if i is not None:
        part = parts[i]
        res.answered, res.answer = True, reply["answer"].strip()
        res.citation = {k: str(part[k] or "") for k in PART_FIELDS}
    return res


def answer(conn, question: str, embedder, reranker, llm: LLM, threshold: float | None = None) -> Result:
    threshold = load_threshold() if threshold is None else threshold
    t0 = time.perf_counter()
    hits = retrieve(conn, question, embedder, reranker)
    score = hits[0]["score"] if hits else None
    parts = extracts(question, hits, reranker) if hits and score >= threshold else []
    t1 = time.perf_counter()
    reply, tokens = llm.json(build_messages(question, parts), SCHEMA) if parts else (None, {})
    t2 = time.perf_counter()
    res = finish(question, score, parts, reply, threshold)
    res.parts = [{k: str(p[k] or "") for k in PART_FIELDS} for p in parts]
    res.retrieved = [h["doc_id"] for h in hits[:EXTRACTS]]
    res.tokens = tokens
    res.timing = {"search_s": round(t1 - t0, 2), "llm_s": round(t2 - t1, 2), "total_s": round(t2 - t0, 2)}
    return res
