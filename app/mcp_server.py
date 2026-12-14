"""Optional MCP server exposing `query` and `compare` as tools (stdio).

    RAGLAB_TENANT=eval GROQ_API_KEY=... python -m app.mcp_server
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from app.config import load_config
from app.engine import RagLab

load_dotenv()
mcp = FastMCP("rag-lab")
_lab: RagLab | None = None


def lab() -> RagLab:
    global _lab
    if _lab is None:
        _lab = RagLab(load_config(os.environ.get("RAGLAB_CONFIG"), tenant=os.environ.get("RAGLAB_TENANT", "default")))
    return _lab


@mcp.tool()
def query(question: str, strategy: str = "auto") -> dict:
    """Answer a question from the tenant's documents. strategy: auto (router) or one of naive, advanced, hybrid,
    corrective, self_rag, graph_rag, vectorless, agentic, modular."""
    a = lab().query(question, strategy)
    return {"answer": a.text, "strategy": a.strategy, "citations": [c.section_id for c in a.citations],
            "tokens": a.prompt_tokens + a.completion_tokens, "latency_ms": a.latency_ms}


@mcp.tool()
def compare(question: str, strategies: list[str] | None = None) -> dict:
    """Run several strategies on one question and return their answers side by side."""
    return {n: {"answer": a.text, "citations": [c.section_id for c in a.citations], "latency_ms": a.latency_ms}
            for n, a in lab().compare(question, strategies).items()}


if __name__ == "__main__":
    mcp.run()
