"""Agentic RAG: a LangGraph loop where the LLM picks one retriever per step (vector, BM25, hybrid, graph, tree),
reads what came back, and decides when it has enough to answer."""

from __future__ import annotations

import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.llm import prompts
from app.models import Hit

TOOLS = {
    "vector_search": "vector",
    "bm25_search": "bm25",
    "hybrid_search": "hybrid",
    "graph_search": "graph",
    "tree_search": "tree",
}


class AgentState(TypedDict):
    question: str
    step: int
    action: str
    query: str
    observations: list[str]
    hits: list[Hit]


class Agentic:
    name = "agentic"

    def __init__(self, max_steps: int = 4):
        self.max_steps = max_steps

    def _graph(self, ctx):
        def plan(state: AgentState) -> dict:
            if state["step"] >= self.max_steps:
                return {"action": "finish"}
            sys, user = prompts.agent_step(state["question"], list(TOOLS), state["observations"], state["step"], self.max_steps)
            d = ctx.complete_json(sys, user, "agent_step", {})
            action = d.get("action", "finish")
            if action not in TOOLS:
                action = "finish"
            # never finish with nothing retrieved
            if action == "finish" and not state["hits"]:
                action = "hybrid_search"
            ctx.log("tool", step=state["step"], action=action, query=d.get("query", ""))
            return {"action": action, "query": str(d.get("query") or state["question"])}

        def act(state: AgentState) -> dict:
            k = ctx.cfg.retrieval.k
            new = ctx.search(TOOLS[state["action"]], state["query"], k)
            seen = {h.chunk_id for h in state["hits"]}
            fresh = [h for h in new if h.chunk_id not in seen]
            obs = f"{state['action']}('{state['query']}') -> " + (
                " | ".join(f"[{h.chunk_id}] {h.text[:160]}" for h in fresh[:3]) or "nothing new"
            )
            return {"hits": state["hits"] + fresh, "observations": state["observations"] + [obs], "step": state["step"] + 1}

        g = StateGraph(AgentState)
        g.add_node("plan", plan)
        g.add_node("act", act)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", lambda s: END if s["action"] == "finish" else "act")
        g.add_edge("act", "plan")
        return g.compile()

    def run(self, question, ctx):
        t0 = time.perf_counter()
        state = self._graph(ctx).invoke(
            {"question": question, "step": 0, "action": "", "query": question, "observations": [], "hits": []},
            {"recursion_limit": 4 * self.max_steps + 4},
        )
        hits = ctx.rerank(question, state["hits"], ctx.cfg.retrieval.k)
        return ctx.finish(self.name, ctx.generate(question, hits), hits, t0)
