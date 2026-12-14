"""Router: question -> type -> strategy. Modes: rules, classifier (v1) and matrix (v2)."""

from __future__ import annotations

from app.router.classifier import classify_llm
from app.router.from_matrix import best_per_type
from app.router.rules import DEFAULT_ROUTES, classify_rules


class Router:
    def __init__(self, mode: str = "rules", matrix_path: str | None = None, available: list[str] | None = None):
        self.mode = mode
        self.routes = dict(DEFAULT_ROUTES)
        if mode == "matrix" and matrix_path:
            self.routes.update(best_per_type(matrix_path))
        self.available = available

    def classify(self, question: str, ctx) -> str:
        return classify_llm(question, ctx) if self.mode in ("classifier", "matrix") else classify_rules(question)

    def route(self, question: str, ctx) -> tuple[str, str]:
        qtype = self.classify(question, ctx)
        name = self.routes.get(qtype, "hybrid")
        if self.available and name not in self.available:
            name = "hybrid" if "hybrid" in self.available else self.available[0]
        ctx.log("route", mode=self.mode, qtype=qtype, strategy=name)
        return name, qtype


__all__ = ["Router", "classify_rules", "best_per_type"]
