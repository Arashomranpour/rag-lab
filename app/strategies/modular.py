"""Modular RAG: a strategy assembled from a YAML list of modules, for per-customer customisation.

Modules: rewrite, hyde, multi_query, retrieve(index, k), rerank(top_n), grade, generate.
"""

from __future__ import annotations

import time
from pathlib import Path

import yaml

from app.llm import prompts
from app.retrieval import rrf

DEFAULT_PIPELINE = [
    {"module": "multi_query", "n": 3},
    {"module": "retrieve", "index": "hybrid", "k": 8},
    {"module": "rerank", "top_n": 5},
    {"module": "generate"},
]


def _rewrite(ctx, st, m):
    sys, user = prompts.rewrite(st["question"])
    st["queries"] = [ctx.complete(sys, user, task="rewrite").strip() or st["question"]]


def _hyde(ctx, st, m):
    sys, user = prompts.hyde(st["question"])
    st["queries"].append(ctx.complete(sys, user, task="hyde").strip())


def _multi_query(ctx, st, m):
    sys, user = prompts.multi_query(st["question"], int(m.get("n", 3)))
    extra = [str(q) for q in ctx.complete_json(sys, user, "multi_query", {}).get("queries", []) if q]
    st["queries"] = list(dict.fromkeys(st["queries"] + extra))


def _retrieve(ctx, st, m):
    lists = [ctx.search(m.get("index", "hybrid"), q, int(m.get("k", ctx.cfg.retrieval.k))) for q in st["queries"]]
    fused = rrf(lists + ([st["hits"]] if st["hits"] else []), ctx.cfg.retrieval.rrf_k)
    st["hits"] = [h for h in fused if h.chunk is not None]


def _rerank(ctx, st, m):
    st["hits"] = ctx.rerank(st["question"], st["hits"], int(m.get("top_n", ctx.cfg.retrieval.k)))


def _grade(ctx, st, m):
    keep = []
    for h in st["hits"]:
        sys, user = prompts.grade(st["question"], h.text)
        if ctx.complete_json(sys, user, "grade", {}).get("relevant") is True:
            keep.append(h)
    ctx.log("grade", kept=[h.chunk_id for h in keep])
    st["hits"] = keep or st["hits"][:2]


def _generate(ctx, st, m):
    st["answer"] = ctx.generate(st["question"], st["hits"])


MODULES = {
    "rewrite": _rewrite,
    "hyde": _hyde,
    "multi_query": _multi_query,
    "retrieve": _retrieve,
    "rerank": _rerank,
    "grade": _grade,
    "generate": _generate,
}


def load_pipeline(path: str | Path | None) -> list[dict]:
    if path and Path(path).exists():
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        pipe = data.get("pipeline", [])
    else:
        pipe = DEFAULT_PIPELINE
    for m in pipe:
        if m.get("module") not in MODULES:
            raise ValueError(f"unknown module {m.get('module')}; choose from {sorted(MODULES)}")
    return pipe


class Modular:
    name = "modular"

    def __init__(self, pipeline: list[dict] | None = None, path: str | None = None):
        self.pipeline = pipeline or load_pipeline(path)

    def run(self, question, ctx):
        t0 = time.perf_counter()
        st = {"question": question, "queries": [question], "hits": [], "answer": ""}
        for m in self.pipeline:
            ctx.log("module", name=m["module"])
            MODULES[m["module"]](ctx, st, m)
        if not st["answer"]:
            _generate(ctx, st, {})
        return ctx.finish(self.name, st["answer"], st["hits"], t0)
