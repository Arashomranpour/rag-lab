"""Embedders. `hash` is deterministic and dependency-free (tests, CI). `fastembed` runs ONNX models locally."""

from __future__ import annotations

import hashlib
import os
from typing import Protocol

import numpy as np

from app.textutil import content_tokens

# the models are public: never send a (possibly stale) Hugging Face token from the machine
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Hashing-trick bag of unigrams and bigrams, L2-normalised. A lexical baseline, not a semantic model."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = content_tokens(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:8], "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class FastEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self._m = TextEmbedding(model_name=model)
        self.name = model
        self.dim = len(next(iter(self._m.embed(["probe"]))))

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        arr = np.array(list(self._m.embed(texts)), dtype=np.float32)
        return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9, None)


_CACHE: dict[str, Embedder] = {}


def make_embedder(kind: str, model: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    key = f"{kind}:{model}"
    if key not in _CACHE:
        _CACHE[key] = HashEmbedder() if kind == "hash" else FastEmbedder(model)
    return _CACHE[key]
