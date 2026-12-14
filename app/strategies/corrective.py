"""Corrective RAG (CRAG-style). The LLM grades retrieved chunks; if too few are relevant it rewrites the query
once, and if still weak it falls back to the other index in the corpus (BM25). It does not search the live web."""

from __future__ import annotations

import time

from app.llm import prompts


class Corrective:
    name = "corrective"

    def __init__(self, min_relevant: int = 2):
        self.min_relevant = min_relevant

    def _grade(self, ctx, question, hits):
        keep = []
        for h in hits:
            sys, user = prompts.grade(question, h.text)
            if ctx.complete_json(sys, user, "grade", {}).get("relevant") is True:
                keep.append(h)
        ctx.log("grade", kept=[h.chunk_id for h in keep], dropped=[h.chunk_id for h in hits if h not in keep])
        return keep

    def run(self, question, ctx):
        t0 = time.perf_counter()
        hits = ctx.search("vector", question)
        good = self._grade(ctx, question, hits)
        if len(good) < self.min_relevant:
            sys, user = prompts.rewrite(question)
            q2 = ctx.complete(sys, user, task="rewrite").strip() or question
            ctx.log("rewrite", query=q2)
            seen = {h.chunk_id for h in good}
            good += [h for h in self._grade(ctx, question, ctx.search("vector", q2)) if h.chunk_id not in seen]
            if len(good) < self.min_relevant:
                ctx.log("fallback", index="bm25")
                seen = {h.chunk_id for h in good}
                good += [h for h in self._grade(ctx, question, ctx.search("bm25", q2)) if h.chunk_id not in seen]
        hits = good[: ctx.cfg.retrieval.k]
        return ctx.finish(self.name, ctx.generate(question, hits), hits, t0)
