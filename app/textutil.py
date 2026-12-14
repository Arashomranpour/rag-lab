"""Small text helpers used by BM25-free code paths, the fake LLM and lexical scoring."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9][a-z0-9\-_.]*[a-z0-9]|[a-z0-9]", re.I)

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being this that these
    those it its which who whom whose what when where why how do does did can could should would will may might
    must shall there their they them we our you your i me my he she his her not no yes than then so such into
    about over under any all each per also only other some more most very just have has had""".split()
)


def tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD.findall(text)]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS and len(t) > 1]


def overlap(a: str, b: str) -> float:
    """Share of content tokens of a that appear in b."""
    ta = set(content_tokens(a))
    if not ta:
        return 0.0
    tb = set(content_tokens(b))
    return len(ta & tb) / len(ta)


def token_f1(pred: str, gold: str) -> float:
    p, g = content_tokens(pred), content_tokens(gold)
    if not p or not g:
        return 0.0
    common = {}
    for t in p:
        common[t] = common.get(t, 0)
    gc: dict[str, int] = {}
    for t in g:
        gc[t] = gc.get(t, 0) + 1
    same = 0
    for t in p:
        if gc.get(t, 0) > 0:
            same += 1
            gc[t] -= 1
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip(" -*#|") for p in parts if len(p.strip(" -*#|")) > 3]


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:60] or "section"


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)
