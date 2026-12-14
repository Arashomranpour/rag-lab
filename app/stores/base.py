"""Vector store protocol and the factory that picks an adapter from config. Strategy code never changes."""

from __future__ import annotations

from typing import Protocol

from app.models import Chunk, Hit


class VectorStore(Protocol):
    name: str

    def add(self, chunks: list[Chunk]) -> None: ...

    def search(self, query: str, k: int, tenant: str) -> list[Hit]: ...

    def reset(self, tenant: str) -> None: ...


def make_vector_store(cfg, embedder) -> VectorStore:
    d = cfg.tenant_dir()
    if cfg.store == "memory":
        from app.stores.memory import MemoryStore

        return MemoryStore(embedder, d / "vectors.npz")
    if cfg.store == "chroma":
        from app.stores.chroma import ChromaStore

        return ChromaStore(embedder, d / "chroma", host=cfg.chroma_host, port=cfg.chroma_port)
    if cfg.store == "faiss":
        from app.stores.faiss import FaissStore

        return FaissStore(embedder, d / "faiss")
    if cfg.store == "s3vectors":
        from app.stores.s3vectors import S3VectorsStore

        return S3VectorsStore(embedder, cfg.s3vectors_bucket, cfg.s3vectors_index)
    if cfg.store == "azure_search":
        from app.stores.azure_search import AzureSearchStore

        return AzureSearchStore(embedder, cfg.azure_search_endpoint, cfg.azure_search_index)
    raise ValueError(f"unknown store {cfg.store}")
