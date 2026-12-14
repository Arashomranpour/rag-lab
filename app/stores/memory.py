"""Exact cosine search over a numpy matrix, persisted as .npz. Used by tests and tiny tenants."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.models import Chunk, Hit


class MemoryStore:
    name = "memory"

    def __init__(self, embedder, path: Path):
        self.e, self.path = embedder, Path(path)
        self.ids: list[str] = []
        self.tenants: list[str] = []
        self.m = np.zeros((0, embedder.dim), np.float32)
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.m = z["m"]
            meta = json.loads(str(z["meta"]))
            self.ids, self.tenants = meta["ids"], meta["tenants"]

    def _save(self) -> None:
        meta = json.dumps({"ids": self.ids, "tenants": self.tenants})
        np.savez(self.path, m=self.m, meta=np.array(meta))

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self.m = np.vstack([self.m, self.e.embed([c.text for c in chunks])])
        self.ids += [c.id for c in chunks]
        self.tenants += [c.tenant for c in chunks]
        self._save()

    def search(self, query: str, k: int, tenant: str) -> list[Hit]:
        if not self.ids:
            return []
        scores = self.m @ self.e.embed([query])[0]
        mask = np.array([t == tenant for t in self.tenants])
        scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [Hit(self.ids[i], float(scores[i]), "vector") for i in top if np.isfinite(scores[i])]

    def reset(self, tenant: str) -> None:
        keep = [i for i, t in enumerate(self.tenants) if t != tenant]
        self.m = self.m[keep] if keep else np.zeros((0, self.e.dim), np.float32)
        self.ids = [self.ids[i] for i in keep]
        self.tenants = [self.tenants[i] for i in keep]
        self._save()
