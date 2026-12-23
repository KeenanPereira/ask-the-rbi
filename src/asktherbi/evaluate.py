"""Score the search modes against questions whose right circular is known.

Scoring is by circular, not by passage: a question counts as answered at rank r
if the r-th passage returned comes from one of the circulars listed in `expect`.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

DEPTH = 10  # how many passages each search returns for scoring


def read_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def first_hit_rank(doc_ids: Sequence[str], expect: Iterable[str]) -> int | None:
    """1-based position of the first returned passage from an expected circular."""
    want = set(expect)
    for i, doc_id in enumerate(doc_ids, 1):
        if doc_id in want:
            return i
    return None


def summarise(ranks: Sequence[int | None]) -> dict:
    """hit@1, hit@5 and MRR@10 from a list of first-hit ranks (None = not found)."""
    n = len(ranks)
    if n == 0:
        return {"n": 0, "hit_at_1": 0.0, "hit_at_5": 0.0, "mrr_at_10": 0.0}
    return {
        "n": n,
        "hit_at_1": round(sum(r == 1 for r in ranks) / n, 3),
        "hit_at_5": round(sum(r is not None and r <= 5 for r in ranks) / n, 3),
        "mrr_at_10": round(sum(1 / r for r in ranks if r is not None and r <= 10) / n, 3),
    }


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest rank: the smallest value that at least a share `p` of the values do not exceed."""
    s = sorted(values)
    return s[max(math.ceil(p * len(s)), 1) - 1]


def run(questions: Sequence[dict], search_fn: Callable[[str], list[dict]]) -> dict:
    """Run every question through one search function. Returns scores, latency and misses."""
    ranks: list[int | None] = []
    ms: list[float] = []
    by_kind: dict[str, list[int | None]] = {}
    misses: list[str] = []
    for q in questions:
        t = time.perf_counter()
        hits = search_fn(q["question"])
        ms.append((time.perf_counter() - t) * 1000)
        rank = first_hit_rank([h["doc_id"] for h in hits[:DEPTH]], q["expect"])
        ranks.append(rank)
        by_kind.setdefault(q.get("kind", "all"), []).append(rank)
        if rank is None or rank > 5:
            misses.append(q["id"])
    out = summarise(ranks)
    out["ms_p50"] = round(statistics.median(ms), 1)
    out["ms_p95"] = round(percentile(ms, 0.95), 1)
    if len(by_kind) > 1:
        out["by_kind"] = {k: summarise(v) for k, v in sorted(by_kind.items())}
    out["missed_top5"] = misses
    return out
