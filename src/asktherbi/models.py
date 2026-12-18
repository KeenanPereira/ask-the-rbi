from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator


@dataclass
class Circular:
    """One circular or notification, already reduced to plain text."""

    id: str  # "rbi-13700" or "sebi-106293"
    source: str  # "RBI" or "SEBI"
    title: str
    ref_no: str  # the regulator's own number, e.g. "RBI/2026-27/258"
    issued_on: str  # ISO date, "" when the page gave none
    url: str
    text: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256((self.title + "\n" + self.text).encode("utf-8")).hexdigest()


def write_jsonl(path: Path, docs: Iterable[Circular]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            f.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[Circular]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Circular(**json.loads(line))
