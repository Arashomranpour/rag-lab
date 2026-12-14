"""Deterministic offline LLM. It parses the stable prompt markers and answers with simple lexical rules.

It exists so the whole pipeline (every strategy, the router, the eval harness and the CI gate) runs with no
network and no key. Numbers produced with it are pipeline checks, not model quality: never report them as results.
"""

from __future__ import annotations

import json
import re

from app.llm.client import LLMResult
from app.textutil import approx_tokens, content_tokens, overlap, sentences

_SECTION = re.compile(r"^([A-Z]+):\s*$", re.M)


def _sections(user: str) -> dict[str, str]:
    out: dict[str, str] = {}
    marks = list(_SECTION.finditer(user))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(user)
        out[m.group(1)] = user[m.end() : end].strip()
    return out


def _passages(ctx: str) -> list[tuple[str, str]]:
    out = []
    for block in re.split(r"\n\s*\n", ctx):
        m = re.match(r"\[([^\]]+)\]\s*(.*)", block.strip(), re.S)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


_ENT = re.compile(r"\b(?:[A-Z][A-Za-z0-9&\-]+)(?:\s+(?:[A-Z][A-Za-z0-9&\-]+|of|and|for))*(?:\s+[A-Z][A-Za-z0-9\-]+)?")
_SKIP = {"The", "A", "An", "If", "In", "On", "For", "When", "What", "Which", "Who", "How", "Why", "Where", "This",
         "Each", "All", "Any", "Our", "We", "It", "Is", "Are", "Does", "Do", "Can", "List", "Name", "QUESTION", "TEXT"}


def _entities(text: str) -> list[str]:
    ents = []
    for m in _ENT.finditer(text):
        e = m.group(0).strip()
        words = e.split()
        while words and words[0] in _SKIP:
            words = words[1:]
        while words and words[-1] in {"of", "and", "for"}:
            words = words[:-1]
        e = " ".join(words)
        if len(e) > 2 and e not in ents:
            ents.append(e)
    return ents


class FakeLLM:
    name = "fake"

    def complete(self, system: str, user: str, *, task: str = "answer", json_mode: bool = False) -> LLMResult:
        text = self._respond(task, user)
        return LLMResult(text, approx_tokens(system + user), approx_tokens(text), "fake")

    # one handler per task
    def _respond(self, task: str, user: str) -> str:
        s = _sections(user)
        q = s.get("QUESTION", "")
        if task == "answer":
            return self._answer(q, s.get("CONTEXT", ""))
        if task in ("rewrite", "hyde"):
            return q
        if task == "multi_query":
            ct = content_tokens(q)
            return json.dumps({"queries": [q, " ".join(ct), " ".join(ct[len(ct) // 2 :]) or q]})
        if task == "grade":
            return json.dumps({"relevant": overlap(q, s.get("PASSAGE", "")) >= 0.34})
        if task == "retrieve_decision":
            return json.dumps({"retrieve": True})
        if task == "critique":
            draft = s.get("DRAFT", "")
            ok = "don't know" not in draft.lower() and overlap(draft, s.get("CONTEXT", "")) >= 0.6
            return json.dumps({"supported": ok, "useful": 4 if ok else 2, "reason": "lexical check"})
        if task == "extract_entities":
            if "TEXT" in s:
                return self._extract(s["TEXT"])
            return json.dumps({"entities": _entities(q)})
        if task == "summarize":
            sents = sentences(s.get("TEXT", ""))
            return " ".join(sents[:2])[:300] if sents else s.get("TITLE", "")
        if task == "navigate":
            return self._navigate(q, s.get("OPTIONS", ""), system_beam=2)
        if task == "classify":
            from app.router.rules import classify_rules

            return json.dumps({"type": classify_rules(q)})
        if task == "agent_step":
            step = int(re.search(r"STEP:\s*(\d+)", user).group(1)) if "STEP:" in user else 0
            plan = ["hybrid_search", "graph_search", "tree_search"]
            if step < 2:
                return json.dumps({"action": plan[step], "query": q})
            return json.dumps({"action": "finish", "query": ""})
        return q or user[:200]

    def _answer(self, q: str, ctx: str) -> str:
        passages = _passages(ctx)
        if not passages:
            return "I don't know."
        scored = []
        for rank, (pid, text) in enumerate(passages):
            for sent in sentences(text):
                sc = overlap(q, sent) - 0.01 * rank
                scored.append((sc, pid, sent))
        if not scored:
            return "I don't know."
        scored.sort(key=lambda x: -x[0])
        best = [x for x in scored[:2] if x[0] > 0.15]
        if not best:
            return "I don't know."
        return " ".join(f"{sent} [{pid}]" for _, pid, sent in best)

    def _extract(self, text: str) -> str:
        entities = _entities(text)
        relations = []
        for sent in sentences(text):
            es = [e for e in entities if e in sent]
            for a, b in zip(es, es[1:], strict=False):
                between = sent[sent.find(a) + len(a) : sent.find(b)].strip(" ,.:;")
                rel = " ".join(content_tokens(between)[:3]) or "related to"
                relations.append({"source": a, "target": b, "relation": rel})
        return json.dumps({"entities": [{"name": e, "type": "entity"} for e in entities], "relations": relations})

    def _navigate(self, q: str, options: str, system_beam: int) -> str:
        scored = []
        for line in options.splitlines():
            m = re.match(r"(\d+)\.\s*(.*)", line)
            if m:
                scored.append((overlap(q, m.group(2)), int(m.group(1))))
        scored.sort(key=lambda x: -x[0])
        return json.dumps({"choices": [n for _, n in scored[:system_beam]]})
