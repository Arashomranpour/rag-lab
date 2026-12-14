"""RagLab: one tenant's pipeline. Used by the API, the eval harness, the dashboards and the MCP server."""

from __future__ import annotations

import copy
import time
from concurrent.futures import ThreadPoolExecutor

from app.config import TenantConfig
from app.context import Context
from app.indexes import open_indexes
from app.ingest.loaders import load_path
from app.ingest.pipeline import IngestStats, ingest
from app.llm.client import LLMClient, make_llm
from app.models import Answer, Document
from app.router import Router
from app.strategies import build_strategies


class RagLab:
    def __init__(self, cfg: TenantConfig, llm: LLMClient | None = None, api_key: str | None = None):
        self.cfg = cfg
        self.llm = llm or make_llm(cfg.llm, api_key)
        self.idx = open_indexes(cfg)
        self.strategies = build_strategies(cfg)
        self.router = Router(cfg.router_mode, cfg.matrix_path, list(self.strategies))

    def with_llm(self, llm: LLMClient) -> RagLab:
        """Same indexes and strategies, different LLM client (per-request bring-your-own-key)."""
        c = copy.copy(self)
        c.llm = llm
        return c

    def ingest_documents(self, docs: list[Document], reset: bool = False) -> IngestStats:
        return ingest(self.cfg, docs, self.llm, reset=reset, idx=self.idx)

    def ingest_path(self, path: str, reset: bool = False) -> IngestStats:
        return self.ingest_documents(load_path(path), reset=reset)

    def context(self) -> Context:
        return Context(self.cfg, self.llm, self.idx)

    def query(self, question: str, strategy: str = "auto") -> Answer:
        ctx = self.context()
        if strategy == "auto":
            t0 = time.perf_counter()
            name, _qtype = self.router.route(question, ctx)
            ans = self.strategies[name].run(question, ctx)
            ans.strategy = f"auto:{name}"
            ans.latency_ms = int((time.perf_counter() - t0) * 1000)  # include routing time
            return ans
        if strategy not in self.strategies:
            raise KeyError(f"unknown or disabled strategy '{strategy}'. Enabled: {sorted(self.strategies)}")
        return self.strategies[strategy].run(question, ctx)

    def compare(self, question: str, strategies: list[str] | None = None, parallel: bool = True) -> dict[str, Answer]:
        names = strategies or list(self.strategies)
        if not parallel:
            return {n: self.query(question, n) for n in names}
        with ThreadPoolExecutor(max_workers=min(4, len(names))) as ex:
            futs = {n: ex.submit(self.query, question, n) for n in names}
            return {n: f.result() for n, f in futs.items()}

    def cost_usd(self, ans: Answer) -> float:
        """Estimate from per-model usage recorded in the trace."""
        prices = self.cfg.llm.prices
        total = 0.0
        for step in ans.trace:
            if step.kind != "llm":
                continue
            model = step.detail.get("model", "")
            pin, pout = prices.get(model, (0.0, 0.0))
            total += step.detail.get("prompt_tokens", 0) * pin / 1e6 + step.detail.get("completion_tokens", 0) * pout / 1e6
        return total
