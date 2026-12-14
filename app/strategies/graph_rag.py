"""Graph RAG: find question entities in the ingest-time entity graph, expand their neighbourhood, answer from the
linked chunks. Graph facts are added to the context. Falls back to vector search when no entity matches."""

from __future__ import annotations

import time

from app.models import Chunk, Hit
from app.retrieval import rrf


class GraphRAG:
    name = "graph_rag"

    def run(self, question, ctx):
        t0 = time.perf_counter()
        k = ctx.cfg.retrieval.k
        g_hits = ctx.search("graph", question, k)
        if not g_hits:
            ctx.log("fallback", index="vector")
            hits = ctx.search("vector", question, k)
        else:
            # mix with dense results so a sparse graph does not starve the context
            hits = ctx.hydrate(rrf([g_hits, ctx.search("vector", question, k)], ctx.cfg.retrieval.rrf_k)[:k])
        facts = next((s.detail.get("facts", []) for s in reversed(ctx.trace) if s.kind == "graph"), [])
        ctx_hits = list(hits)
        if facts:
            fact_chunk = Chunk(id="graph-facts", doc_id="graph", text="Known relations:\n" + "\n".join(facts))
            ctx_hits = hits + [Hit("graph-facts", 0.0, "graph", fact_chunk)]
        return ctx.finish(self.name, ctx.generate(question, ctx_hits), hits, t0)
