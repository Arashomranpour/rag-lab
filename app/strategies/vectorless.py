"""Vectorless RAG: the LLM reads section titles and summaries and navigates the tree down to the right sections.
No embeddings are used at query time."""

from __future__ import annotations

import time


class Vectorless:
    name = "vectorless"

    def run(self, question, ctx):
        t0 = time.perf_counter()
        hits = ctx.search("tree", question)
        return ctx.finish(self.name, ctx.generate(question, hits), hits, t0)
