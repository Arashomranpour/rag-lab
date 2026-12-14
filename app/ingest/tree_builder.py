"""Builds the section tree used by the vectorless strategy: hierarchy from headings, LLM summaries per node."""

from __future__ import annotations

from app.ingest.chunkers import ParsedSection, parse_sections
from app.llm import prompts
from app.llm.client import LLMClient, Usage
from app.models import Document, Section


def _convert(p: ParsedSection, doc_id: str) -> Section:
    return Section(id=p.id, title=p.title, level=p.level, text=p.text, doc_id=doc_id,
                   children=[_convert(c, doc_id) for c in p.children])


def build_tree(doc: Document, llm: LLMClient, usage: Usage, summarize: bool = True) -> Section:
    flat = parse_sections(doc)
    child_ids = {c.id for s in flat for c in s.children}
    tops = [s for s in flat if s.id not in child_ids]
    root = Section(id=f"{doc.id}#root", title=doc.title, level=0, doc_id=doc.id,
                   children=[_convert(t, doc.id) for t in tops])
    if summarize:
        _summarize(root, llm, usage)
    return root


def _summarize(node: Section, llm: LLMClient, usage: Usage) -> None:
    for c in node.children:
        _summarize(c, llm, usage)
    if node.children:
        # parent summary from its own text plus children titles and summaries: one call, no re-reading leaves
        body = node.text + "\n" + "\n".join(f"- {c.title}: {c.summary}" for c in node.children)
    else:
        body = node.text
    if not body.strip():
        node.summary = node.title
        return
    sys, user = prompts.summarize(node.title, body)
    r = llm.complete(sys, user, task="summarize")
    usage.add(r)
    node.summary = r.text.strip()[:400]
