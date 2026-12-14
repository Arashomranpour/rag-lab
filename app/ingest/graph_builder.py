"""LLM entity and relation extraction per chunk, written into the GraphStore."""

from __future__ import annotations

import logging

from app.llm import prompts
from app.llm.client import LLMClient, Usage, parse_json
from app.models import Chunk
from app.stores.graph import GraphStore

log = logging.getLogger(__name__)


def build_graph(chunks: list[Chunk], llm: LLMClient, graph: GraphStore, usage: Usage) -> int:
    relations = 0
    for c in chunks:
        sys, user = prompts.extract_entities(c.text)
        try:
            r = llm.complete(sys, user, task="extract_entities", json_mode=True)
        except Exception as e:  # one bad chunk must not stop ingest
            log.warning("entity extraction failed for %s: %s", c.id, e)
            continue
        usage.add(r)
        data = parse_json(r.text, {}) or {}
        for e in data.get("entities", []) or []:
            if isinstance(e, dict) and e.get("name"):
                graph.add_entity(str(e["name"]), str(e.get("type", "entity")), c.id)
        for rel in data.get("relations", []) or []:
            if isinstance(rel, dict) and rel.get("source") and rel.get("target"):
                graph.add_relation(str(rel["source"]), str(rel["target"]), str(rel.get("relation", "related to")), c.id)
                relations += 1
    graph.save()
    return relations
