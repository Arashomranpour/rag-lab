"""Naive RAG: embed, top-k, answer. The baseline every other strategy must beat."""

from __future__ import annotations

import time


class Naive:
    name = "naive"

    def run(self, question, ctx):
        t0 = time.perf_counter()
        hits = ctx.search("vector", question)
        return ctx.finish(self.name, ctx.generate(question, hits), hits, t0)
