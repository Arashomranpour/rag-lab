"""Entity graph (networkx MultiDiGraph -> undirected view for expansion), persisted as node-link JSON."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from app.textutil import content_tokens


def norm(name: str) -> str:
    return " ".join(name.lower().split())


class GraphStore:
    name = "graph"

    def __init__(self, path: Path):
        self.path = Path(path)
        self.g = nx.Graph()
        if self.path.exists():
            self.g = nx.node_link_graph(json.loads(self.path.read_text(encoding="utf-8")), edges="links")

    def save(self) -> None:
        self.path.write_text(json.dumps(nx.node_link_data(self.g, edges="links")), encoding="utf-8")

    def add_entity(self, name: str, etype: str, chunk_id: str) -> None:
        key = norm(name)
        if not key:
            return
        if key not in self.g:
            self.g.add_node(key, name=name, type=etype, chunks=[])
        if chunk_id not in self.g.nodes[key]["chunks"]:
            self.g.nodes[key]["chunks"].append(chunk_id)

    def add_relation(self, src: str, dst: str, relation: str, chunk_id: str) -> None:
        a, b = norm(src), norm(dst)
        if not a or not b or a == b:
            return
        for n, nm in ((a, src), (b, dst)):
            if n not in self.g:
                self.g.add_node(n, name=nm, type="entity", chunks=[])
        if self.g.has_edge(a, b):
            e = self.g.edges[a, b]
            if relation not in e["relations"]:
                e["relations"].append(relation)
            if chunk_id not in e["chunks"]:
                e["chunks"].append(chunk_id)
        else:
            self.g.add_edge(a, b, relations=[relation], chunks=[chunk_id])

    def match(self, mentions: list[str], question: str) -> list[str]:
        """Graph nodes named in the question: exact mention match, or all of a node's words appear in the question."""
        qtok = set(content_tokens(question))
        found = []
        for m in mentions:
            if norm(m) in self.g and norm(m) not in found:
                found.append(norm(m))
        for n in self.g.nodes:
            nt = set(content_tokens(n))
            if nt and nt <= qtok and n not in found:
                found.append(n)
        return found

    def neighbourhood(self, seeds: list[str], hops: int = 1) -> dict[str, float]:
        """chunk_id -> score. Seed chunks weigh most; chunks on edges between seeds weigh more than plain neighbours."""
        scores: dict[str, float] = {}
        frontier, seen = set(seeds), set(seeds)
        for s in seeds:
            for c in self.g.nodes[s]["chunks"]:
                scores[c] = scores.get(c, 0) + 1.0
        for depth in range(1, hops + 1):
            nxt = set()
            for n in frontier:
                for nb in self.g.neighbors(n):
                    w = 1.0 / (depth + 1)
                    if nb in seeds:
                        w += 1.0  # edge links two question entities: strong multi-hop evidence
                    for c in self.g.edges[n, nb]["chunks"]:
                        scores[c] = scores.get(c, 0) + w
                    if nb not in seen:
                        for c in self.g.nodes[nb]["chunks"]:
                            scores[c] = scores.get(c, 0) + w / 2
                        nxt.add(nb)
                        seen.add(nb)
            frontier = nxt
        return scores

    def describe(self, seeds: list[str], limit: int = 12) -> list[str]:
        facts = []
        for s in seeds:
            for nb in self.g.neighbors(s):
                rel = ", ".join(self.g.edges[s, nb]["relations"][:2])
                facts.append(f"{self.g.nodes[s]['name']} -[{rel}]- {self.g.nodes[nb]['name']}")
        return facts[:limit]
