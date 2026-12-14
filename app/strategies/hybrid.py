"""Hybrid RAG: BM25 and dense search merged with reciprocal rank fusion."""

from __future__ import annotations

import time


class Hybrid:
    name = "hybrid"

    def run(self, question, ctx):
        t0 = time.perf_counter()
        hits = ctx.search("hybrid", question)
        return ctx.finish(self.name, ctx.generate(question, hits), hits, t0)
