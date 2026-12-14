"""Retrieval building blocks shared by strategies: fusion, reranking, graph and tree search."""

from __future__ import annotations

from app.llm import prompts
from app.llm.client import parse_json
from app.models import Hit, Section
from app.stores import embed as _embed  # noqa: F401  (sets Hugging Face env defaults before fastembed loads)
from app.textutil import overlap


def rrf(lists: list[list[Hit]], k: int = 60, source: str = "hybrid") -> list[Hit]:
    """Reciprocal rank fusion: score = sum 1/(k + rank)."""
    scores: dict[str, float] = {}
    keep: dict[str, Hit] = {}
    for hits in lists:
        for rank, h in enumerate(hits, 1):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + 1.0 / (k + rank)
            keep.setdefault(h.chunk_id, h)
    order = sorted(scores, key=lambda c: -scores[c])
    return [Hit(c, scores[c], source, keep[c].chunk) for c in order]


class LexicalReranker:
    name = "lexical"

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        scored = [(overlap(query, h.text) + 0.05 * (1.0 / (i + 1)), h) for i, h in enumerate(hits)]
        scored.sort(key=lambda x: -x[0])
        return [Hit(h.chunk_id, s, h.source, h.chunk) for s, h in scored[:top_n]]


class CrossEncoderReranker:
    name = "cross_encoder"

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.m = TextCrossEncoder(model_name=model)

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        if not hits:
            return []
        scores = list(self.m.rerank(query, [h.text for h in hits]))
        ranked = sorted(zip(scores, hits, strict=False), key=lambda x: -x[0])
        return [Hit(h.chunk_id, float(s), h.source, h.chunk) for s, h in ranked[:top_n]]


_RERANKERS: dict[str, object] = {}


def make_reranker(kind: str):
    if kind == "none":
        return None
    if kind not in _RERANKERS:
        _RERANKERS[kind] = CrossEncoderReranker() if kind == "cross_encoder" else LexicalReranker()
    return _RERANKERS[kind]


def tree_navigate(ctx, question: str, beam: int = 2, max_sections: int = 3) -> tuple[list[Section], list[dict]]:
    """Beam descent through the section tree. Returns chosen leaf-most sections and a trace of each choice."""
    roots = ctx.idx.tree.roots
    if not roots:
        return [], []
    trail: list[dict] = []
    frontier: list[Section] = [Section(id="__all__", title="All documents", level=-1, children=roots)]
    chosen: list[Section] = []
    for _depth in range(6):
        options: list[Section] = [c for n in frontier for c in n.children]
        if not options:
            break
        sys, user = prompts.navigate(question, [(o.title, o.summary) for o in options], beam)
        r = ctx.complete(sys, user, task="navigate", json_mode=True)
        data = parse_json(r, {})
        picks = data.get("choices", []) if isinstance(data, dict) else []
        picked = [options[i - 1] for i in picks if isinstance(i, int) and 1 <= i <= len(options)][:beam]
        if not picked:
            picked = options[:1]
        trail.append({"options": len(options), "picked": [p.id for p in picked]})
        nxt = []
        for p in picked:
            if p.children and not p.text.strip():
                nxt.append(p)
            elif p.children:
                chosen.append(p)  # has own text: keep it and also look deeper
                nxt.append(p)
            else:
                chosen.append(p)
        if not nxt:
            break
        frontier = nxt
    # dedupe, keep order, cap
    seen, out = set(), []
    for s in chosen:
        if s.id not in seen and s.text.strip():
            seen.add(s.id)
            out.append(s)
    return out[:max_sections], trail
