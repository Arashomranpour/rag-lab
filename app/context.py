"""Context: everything a strategy may use. It owns the LLM client, the indexes, token accounting and the trace."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from app.indexes import Indexes
from app.llm import prompts
from app.llm.client import LLMClient, Usage, parse_json
from app.models import Answer, Citation, Hit, Step
from app.retrieval import make_reranker, rrf, tree_navigate

IDK = "i don't know"


@dataclass
class Context:
    cfg: object
    llm: LLMClient
    idx: Indexes
    usage: Usage = field(default_factory=Usage)
    trace: list[Step] = field(default_factory=list)

    @property
    def tenant(self) -> str:
        return self.cfg.tenant

    def fresh(self) -> Context:
        """Same clients and indexes, empty accounting: one per strategy run."""
        return Context(self.cfg, self.llm, self.idx)

    # ---- LLM -------------------------------------------------------------------------------
    def complete(self, system: str, user: str, task: str = "answer", json_mode: bool = False) -> str:
        r = self.llm.complete(system, user, task=task, json_mode=json_mode)
        self.usage.add(r)
        self.trace.append(Step("llm", {"task": task, "model": r.model, "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens}))
        return r.text

    def complete_json(self, system: str, user: str, task: str, default):
        data = parse_json(self.complete(system, user, task=task, json_mode=True), default)
        return data if isinstance(data, type(default)) else default

    def log(self, kind: str, **detail) -> None:
        self.trace.append(Step(kind, detail))

    # ---- retrieval -------------------------------------------------------------------------
    def hydrate(self, hits: list[Hit]) -> list[Hit]:
        chunks = self.idx.bm25.get([h.chunk_id for h in hits])
        return [Hit(h.chunk_id, h.score, h.source, chunks[h.chunk_id]) for h in hits if h.chunk_id in chunks]

    def search(self, kind: str, query: str, k: int | None = None) -> list[Hit]:
        k = k or self.cfg.retrieval.k
        if kind == "vector":
            hits = self.hydrate(self.idx.vector.search(query, k, self.tenant))
        elif kind == "bm25":
            hits = self.hydrate(self.idx.bm25.search(query, k, self.tenant))
        elif kind == "hybrid":
            n = max(k * 2, 10)
            fused = rrf([self.idx.vector.search(query, n, self.tenant), self.idx.bm25.search(query, n, self.tenant)],
                        self.cfg.retrieval.rrf_k)
            hits = self.hydrate(fused[:k])
        elif kind == "graph":
            hits = self.graph_search(query, k)
        elif kind == "tree":
            hits = self.tree_search(query, k)
        else:
            raise ValueError(f"unknown index {kind}")
        self.log("retrieve", index=kind, query=query, ids=[h.chunk_id for h in hits])
        return hits

    def graph_search(self, query: str, k: int) -> list[Hit]:
        g = self.idx.graph
        if g.g.number_of_nodes() == 0:
            return []
        sys, user = prompts.question_entities(query)
        data = self.complete_json(sys, user, "extract_entities", {})
        mentions = [str(e) if not isinstance(e, dict) else str(e.get("name", "")) for e in data.get("entities", [])]
        seeds = g.match(mentions, query)
        if not seeds:
            self.log("graph", seeds=[], note="no entity matched")
            return []
        scores = g.neighbourhood(seeds, self.cfg.retrieval.graph_hops)
        top = sorted(scores, key=lambda c: -scores[c])[:k]
        self.log("graph", seeds=seeds, facts=g.describe(seeds))
        return self.hydrate([Hit(c, scores[c], "graph") for c in top])

    def tree_search(self, query: str, k: int) -> list[Hit]:
        sections, trail = tree_navigate(self, query, self.cfg.retrieval.tree_beam)
        self.log("navigate", path=trail)
        hits: list[Hit] = []
        for rank, s in enumerate(sections):
            for c in self.idx.bm25.by_section(s.id):
                hits.append(Hit(c.id, 1.0 / (rank + 1), "tree", c))
        return hits[: max(k, len(sections))]

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        rr = make_reranker(self.cfg.retrieval.rerank)
        if rr is None:
            return hits[:top_n]
        out = rr.rerank(query, hits, top_n)
        self.log("rerank", method=rr.name, ids=[h.chunk_id for h in out])
        return out

    # ---- generation ------------------------------------------------------------------------
    def generate(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return "I don't know."
        sys, user = prompts.answer(question, hits)
        return self.complete(sys, user, task="answer").strip()

    def finish(self, name: str, text: str, hits: list[Hit], t0: float) -> Answer:
        cited = set(re.findall(r"\[([^\[\]]+)\]", text))
        ordered = [h for h in hits if h.chunk_id in cited] + [h for h in hits if h.chunk_id not in cited]
        if IDK in text.lower() and not cited:
            ordered = hits  # still report what was retrieved, for retrieval metrics
        citations = [Citation(h.chunk_id, h.section_id, h.chunk.doc_id if h.chunk else "", h.text[:160]) for h in ordered]
        self.log("context", ids=[h.chunk_id for h in hits])
        return Answer(
            text=text,
            citations=citations,
            trace=self.trace,
            prompt_tokens=self.usage.prompt_tokens,
            completion_tokens=self.usage.completion_tokens,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            strategy=name,
        )
