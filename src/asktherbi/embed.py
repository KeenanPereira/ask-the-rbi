"""Embeddings. The real model runs on CPU through ONNX (fastembed), no PyTorch."""
from __future__ import annotations

import hashlib
import math
from typing import Protocol, Sequence

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIM = 384


class Embedder(Protocol):
    dim: int

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """bge-small-en-v1.5: 384 dimensions, 512-token limit, unit-length vectors."""

    dim = DIM

    def __init__(self, model_name: str = MODEL_NAME):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        # bge models want a short instruction in front of a query; query_embed adds it.
        return next(iter(self._model.query_embed(text))).tolist()


class HashEmbedder:
    """A fake embedder for tests: fast, deterministic, no download.

    Each word adds to a few positions chosen by its hash, so texts that share
    words get similar vectors. Good enough to test the database, useless for
    real search.
    """

    def __init__(self, dim: int = DIM):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in text.lower().split():
            h = hashlib.md5(word.encode("utf-8")).digest()
            for i in range(0, 6, 2):
                pos = int.from_bytes(h[i : i + 2], "big") % self.dim
                v[pos] += 1.0 if h[i + 6] % 2 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)
