"""Rerankers. The real one is a cross-encoder on CPU through ONNX (fastembed).

An embedding model reads the question and the passage separately and compares
two vectors. A cross-encoder reads them together, as one input, so it can see
which words in the passage answer which words in the question. It is far more
accurate and far slower: one model run per passage, with nothing to precompute.
So it is only used on the few dozen candidates the first-stage search found.
"""
from __future__ import annotations

import re
from typing import Protocol, Sequence

MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """ms-marco-MiniLM-L-6-v2: 6 layers, about 80 MB, reads at most 512 tokens."""

    def __init__(self, model_name: str = MODEL_NAME):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self._model = TextCrossEncoder(model_name)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._model.rerank(query, list(passages))]


class OverlapReranker:
    """A fake reranker for tests: the share of the query's words found in the passage."""

    @staticmethod
    def _words(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = self._words(query)
        return [len(q & self._words(p)) / (len(q) or 1) for p in passages]
