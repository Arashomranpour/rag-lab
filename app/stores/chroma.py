"""ChromaDB adapter. Embedded (PersistentClient) by default, client/server when CHROMA_HOST is set."""

from __future__ import annotations

from pathlib import Path

from app.models import Chunk, Hit


class ChromaStore:
    name = "chroma"

    def __init__(self, embedder, path: Path, host: str | None = None, port: int = 8000, collection: str = "raglab"):
        import chromadb

        self.e = embedder
        self.client = chromadb.HttpClient(host=host, port=port) if host else chromadb.PersistentClient(path=str(path))
        self.cname = f"{collection}-{embedder.name}".replace("/", "-").replace(".", "-")[:60]
        self.col = self.client.get_or_create_collection(
            self.cname, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
        )

    def add(self, chunks: list[Chunk]) -> None:
        for i in range(0, len(chunks), 500):
            batch = chunks[i : i + 500]
            self.col.upsert(
                ids=[c.id for c in batch],
                embeddings=self.e.embed([c.text for c in batch]).tolist(),
                metadatas=[{"tenant": c.tenant, "doc_id": c.doc_id, "section_id": c.section_id} for c in batch],
                documents=[c.text for c in batch],
            )

    def search(self, query: str, k: int, tenant: str) -> list[Hit]:
        r = self.col.query(
            query_embeddings=self.e.embed([query]).tolist(),
            n_results=k,
            where={"tenant": tenant},
            include=["distances"],
        )
        return [Hit(i, 1.0 - float(d), "vector") for i, d in zip(r["ids"][0], r["distances"][0], strict=False)]

    def reset(self, tenant: str) -> None:
        self.col.delete(where={"tenant": tenant})
