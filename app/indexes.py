"""Handles to the four indexes of one tenant."""

from __future__ import annotations

from dataclasses import dataclass

from app.stores.base import VectorStore, make_vector_store
from app.stores.bm25 import BM25Store
from app.stores.embed import make_embedder
from app.stores.graph import GraphStore
from app.stores.tree import TreeStore


@dataclass
class Indexes:
    vector: VectorStore
    bm25: BM25Store  # also the docstore
    graph: GraphStore
    tree: TreeStore


def open_indexes(cfg) -> Indexes:
    d = cfg.tenant_dir()
    emb = make_embedder(cfg.embedder, cfg.embed_model)
    return Indexes(
        vector=make_vector_store(cfg, emb),
        bm25=BM25Store(d / "bm25.sqlite"),
        graph=GraphStore(d / "graph.json"),
        tree=TreeStore(d / "tree.json"),
    )
