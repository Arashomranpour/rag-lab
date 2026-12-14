"""Strategy registry."""

from __future__ import annotations

from app.strategies.advanced import Advanced
from app.strategies.agentic import Agentic
from app.strategies.corrective import Corrective
from app.strategies.graph_rag import GraphRAG
from app.strategies.hybrid import Hybrid
from app.strategies.modular import Modular
from app.strategies.naive import Naive
from app.strategies.self_rag import SelfRAG
from app.strategies.vectorless import Vectorless


def build_strategies(cfg) -> dict:
    all_ = {
        "naive": Naive(),
        "advanced": Advanced(),
        "hybrid": Hybrid(),
        "corrective": Corrective(),
        "self_rag": SelfRAG(),
        "graph_rag": GraphRAG(),
        "vectorless": Vectorless(),
        "agentic": Agentic(),
        "modular": Modular(path=cfg.modular_config),
    }
    return {n: s for n, s in all_.items() if n in cfg.strategies}


__all__ = ["build_strategies"]
