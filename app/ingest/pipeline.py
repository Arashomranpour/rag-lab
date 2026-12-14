"""Ingest: documents -> chunks -> vector + BM25 indexes, section tree, entity graph."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from app.indexes import Indexes, open_indexes
from app.ingest.chunkers import chunk_document
from app.ingest.graph_builder import build_graph
from app.ingest.tree_builder import build_tree
from app.llm.client import LLMClient, Usage
from app.models import Document


@dataclass
class IngestStats:
    documents: int
    chunks: int
    sections: int
    graph_nodes: int
    graph_edges: int
    prompt_tokens: int
    completion_tokens: int
    seconds: float

    def to_dict(self):
        return asdict(self)


def ingest(cfg, docs: list[Document], llm: LLMClient, reset: bool = False, idx: Indexes | None = None) -> IngestStats:
    t0 = time.time()
    idx = idx or open_indexes(cfg)
    usage = Usage()
    if reset:
        idx.vector.reset(cfg.tenant)
        idx.bm25.reset(cfg.tenant)
        idx.graph.g.clear()
        idx.tree.set([])
    all_chunks, roots = [], []
    for doc in docs:
        chunks = chunk_document(doc, cfg.tenant, cfg.chunking.method, cfg.chunking.size, cfg.chunking.overlap)
        all_chunks += chunks
        if cfg.build_tree:
            roots.append(build_tree(doc, llm, usage))
    idx.bm25.add(all_chunks)
    idx.vector.add(all_chunks)
    if roots:
        idx.tree.add(roots)
    if cfg.build_graph:
        build_graph(all_chunks, llm, idx.graph, usage)
    return IngestStats(
        documents=len(docs),
        chunks=len(all_chunks),
        sections=sum(1 for r in idx.tree.roots for _ in r.walk()),
        graph_nodes=idx.graph.g.number_of_nodes(),
        graph_edges=idx.graph.g.number_of_edges(),
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        seconds=round(time.time() - t0, 2),
    )
