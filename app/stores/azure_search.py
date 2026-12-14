"""Azure AI Search vector adapter over the REST API (no SDK). Key from AZURE_SEARCH_KEY."""

from __future__ import annotations

import base64
import os

import httpx

from app.models import Chunk, Hit

API = "2024-07-01"


def _key(chunk_id: str) -> str:
    # document keys allow only letters, digits, _, - and =
    return base64.urlsafe_b64encode(chunk_id.encode()).decode()


def _unkey(k: str) -> str:
    return base64.urlsafe_b64decode(k.encode()).decode()


class AzureSearchStore:
    name = "azure_search"

    def __init__(self, embedder, endpoint: str | None, index: str, api_key: str | None = None):
        if not endpoint:
            raise ValueError("AZURE_SEARCH_ENDPOINT is not set")
        self.e = embedder
        self.base = endpoint.rstrip("/")
        self.index = f"{index}-{embedder.dim}"
        self.h = {"api-key": api_key or os.environ["AZURE_SEARCH_KEY"], "Content-Type": "application/json"}
        self.http = httpx.Client(timeout=30)
        self._ensure_index()

    def _url(self, path: str) -> str:
        return f"{self.base}/indexes/{self.index}{path}?api-version={API}"

    def _ensure_index(self) -> None:
        if self.http.get(self._url(""), headers=self.h).status_code == 200:
            return
        body = {
            "name": self.index,
            "fields": [
                {"name": "id", "type": "Edm.String", "key": True, "filterable": True},
                {"name": "tenant", "type": "Edm.String", "filterable": True},
                {"name": "doc_id", "type": "Edm.String", "filterable": True},
                {
                    "name": "embedding",
                    "type": "Collection(Edm.Single)",
                    "searchable": True,
                    "dimensions": self.e.dim,
                    "vectorSearchProfile": "vp",
                },
            ],
            "vectorSearch": {
                "algorithms": [{"name": "hnsw1", "kind": "hnsw", "hnswParameters": {"metric": "cosine"}}],
                "profiles": [{"name": "vp", "algorithm": "hnsw1"}],
            },
        }
        self.http.put(self._url(""), headers=self.h, json=body).raise_for_status()

    def add(self, chunks: list[Chunk]) -> None:
        for i in range(0, len(chunks), 500):
            batch = chunks[i : i + 500]
            vecs = self.e.embed([c.text for c in batch])
            docs = [
                {"@search.action": "mergeOrUpload", "id": _key(c.id), "tenant": c.tenant, "doc_id": c.doc_id,
                 "embedding": v.tolist()}
                for c, v in zip(batch, vecs, strict=False)
            ]
            self.http.post(self._url("/docs/index"), headers=self.h, json={"value": docs}).raise_for_status()

    def search(self, query: str, k: int, tenant: str) -> list[Hit]:
        body = {
            "select": "id",
            "top": k,
            "filter": f"tenant eq '{tenant.replace(chr(39), chr(39) * 2)}'",
            "vectorQueries": [{"kind": "vector", "vector": self.e.embed([query])[0].tolist(), "fields": "embedding", "k": k}],
        }
        r = self.http.post(self._url("/docs/search"), headers=self.h, json=body)
        r.raise_for_status()
        return [Hit(_unkey(d["id"]), float(d["@search.score"]), "vector") for d in r.json()["value"]]

    def reset(self, tenant: str) -> None:
        while True:
            body = {"select": "id", "top": 1000, "filter": f"tenant eq '{tenant}'", "search": "*"}
            ids = [d["id"] for d in self.http.post(self._url("/docs/search"), headers=self.h, json=body).json()["value"]]
            if not ids:
                return
            acts = [{"@search.action": "delete", "id": i} for i in ids]
            self.http.post(self._url("/docs/index"), headers=self.h, json={"value": acts}).raise_for_status()
