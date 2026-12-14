"""Advanced RAG: HyDE passage + multi-query expansion, fused with RRF, then reranked."""

from __future__ import annotations

import time

from app.llm import prompts
from app.retrieval import rrf


class Advanced:
    name = "advanced"

    def __init__(self, use_hyde: bool = True):
        self.use_hyde = use_hyde

    def run(self, question, ctx):
        t0 = time.perf_counter()
        r = ctx.cfg.retrieval
        sys, user = prompts.multi_query(question, r.multi_query)
        queries = [str(q) for q in ctx.complete_json(sys, user, "multi_query", {}).get("queries", []) if q][: r.multi_query]
        if self.use_hyde:
            sys, user = prompts.hyde(question)
            queries.append(ctx.complete(sys, user, task="hyde").strip())
        queries = [question] + [q for q in queries if q and q != question]
        ctx.log("rewrite", queries=queries)
        pool = rrf([ctx.search("vector", q, r.k * 2) for q in queries], r.rrf_k)
        hits = ctx.rerank(question, pool[: r.k * 4], r.k)
        return ctx.finish(self.name, ctx.generate(question, hits), hits, t0)
