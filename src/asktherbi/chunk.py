"""Split a circular into overlapping passages that fit the embedding model."""
from __future__ import annotations

import re
from dataclasses import dataclass

SENTENCE_END = re.compile(r"(?<=[.;:?!])\s+")


@dataclass
class Chunk:
    index: int
    text: str

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def _split_long(paragraph: str, max_words: int) -> list[str]:
    """Break one over-long paragraph at sentence ends, then by raw word count."""
    pieces: list[str] = []
    cur: list[str] = []
    n = 0
    for sent in SENTENCE_END.split(paragraph):
        words = sent.split()
        while len(words) > max_words:  # a 'sentence' with no punctuation, e.g. a table
            if cur:
                pieces.append(" ".join(cur))
                cur, n = [], 0
            pieces.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if n + len(words) > max_words and cur:
            pieces.append(" ".join(cur))
            cur, n = [], 0
        cur.extend(words)
        n += len(words)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def chunk_text(text: str, target_words: int = 180, overlap_words: int = 30) -> list[Chunk]:
    """Pack paragraphs into chunks of about `target_words`.

    Paragraphs are kept whole where possible, because a clause of a circular is
    the natural unit a question is about. Each chunk starts with the last
    `overlap_words` words of the one before, so a rule that straddles a boundary
    is still found. No chunk is longer than target_words + overlap_words.
    """
    if overlap_words >= target_words:
        raise ValueError("overlap_words must be smaller than target_words")
    units: list[str] = []
    for para in re.split(r"\n\s*\n|\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para.split()) > target_words:
            units.extend(_split_long(para, target_words))
        else:
            units.append(para)

    chunks: list[Chunk] = []
    cur: list[str] = []
    n = 0

    def flush() -> None:
        nonlocal cur, n
        if not cur:
            return
        body = "\n".join(cur)
        if chunks and overlap_words:
            tail = " ".join(chunks[-1].text.split()[-overlap_words:])
            body = tail + "\n" + body
        chunks.append(Chunk(index=len(chunks), text=body))
        cur, n = [], 0

    for unit in units:
        w = len(unit.split())
        if cur and n + w > target_words:
            flush()
        cur.append(unit)
        n += w
    flush()
    return chunks
