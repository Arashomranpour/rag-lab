"""FAISS inner-product index over normalised vectors (= cosine). One index file plus an id map."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.models import Chunk, Hit


class FaissStore:
    name = "faiss"

    def __init__(self, embedder, path: Path):
        import faiss

        self._faiss = faiss
        self.e = embedder
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.idx_path, self.meta_path = self.dir / "index.faiss", self.dir / "meta.json"
        if self.idx_path.exists():
            # serialize through Python: faiss's own file I/O cannot open non-ASCII paths on Windows
            self.index = faiss.deserialize_index(np.frombuffer(self.idx_path.read_bytes(), dtype=np.uint8))
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.ids, self.tenants = meta["ids"], meta["tenants"]
        else:
            self.index = faiss.IndexFlatIP(embedder.dim)
            self.ids, self.tenants = [], []

    def _save(self) -> None:
        self.idx_path.write_bytes(self._faiss.serialize_index(self.index).tobytes())
        self.meta_path.write_text(json.dumps({"ids": self.ids, "tenants": self.tenants}), encoding="utf-8")

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self.index.add(np.ascontiguousarray(self.e.embed([c.text for c in chunks]), dtype=np.float32))
        self.ids += [c.id for c in chunks]
        self.tenants += [c.tenant for c in chunks]
        self._save()

    def search(self, query: str, k: int, tenant: str) -> list[Hit]:
        if not self.ids:
            return []
        q = np.ascontiguousarray(self.e.embed([query]), dtype=np.float32)
        # over-fetch, then filter by tenant (flat index has no metadata filter)
        n = min(len(self.ids), max(k * 4, k + 20))
        scores, idx = self.index.search(q, n)
        out = []
        for s, i in zip(scores[0], idx[0], strict=False):
            if i >= 0 and self.tenants[i] == tenant:
                out.append(Hit(self.ids[i], float(s), "vector"))
            if len(out) == k:
                break
        return out

    def reset(self, tenant: str) -> None:
        keep = [i for i, t in enumerate(self.tenants) if t != tenant]
        vecs = np.stack([self.index.reconstruct(i) for i in keep]) if keep else None
        self.index = self._faiss.IndexFlatIP(self.e.dim)
        if vecs is not None:
            self.index.add(vecs)
        self.ids = [self.ids[i] for i in keep]
        self.tenants = [self.tenants[i] for i in keep]
        self._save()
