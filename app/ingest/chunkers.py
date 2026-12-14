"""Section parsing plus two chunkers: fixed windows and structure-aware (one section, split only if long)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.models import Chunk, Document
from app.textutil import slugify

_HEAD = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass
class ParsedSection:
    id: str
    title: str
    level: int
    path: list[str]
    text: str  # own text only, without subsections
    start: int  # char offset of the heading in the document
    children: list[ParsedSection] = field(default_factory=list)


def parse_sections(doc: Document) -> list[ParsedSection]:
    """Flat list in document order. Text before the first heading becomes a level-1 section named after the doc."""
    sections: list[ParsedSection] = []
    stack: list[ParsedSection] = []
    used: dict[str, int] = {}
    buf: list[str] = []
    offset = 0
    current: ParsedSection | None = None

    def close():
        if current is not None:
            current.text = "\n".join(buf).strip()

    for line in doc.text.splitlines(keepends=True):
        m = _HEAD.match(line.rstrip("\n"))
        if m:
            close()
            buf = []
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1].level >= level:
                stack.pop()
            path = [s.title for s in stack] + [title]
            slug = slugify(title)
            used[slug] = used.get(slug, 0) + 1
            sid = f"{doc.id}#{slug}" + (f"-{used[slug]}" if used[slug] > 1 else "")
            current = ParsedSection(sid, title, level, path, "", offset)
            if stack:
                stack[-1].children.append(current)
            sections.append(current)
            stack.append(current)
        else:
            if current is None:
                current = ParsedSection(f"{doc.id}#intro", doc.title, 1, [doc.title], "", 0)
                sections.append(current)
                stack.append(current)
            buf.append(line.rstrip("\n"))
        offset += len(line)
    close()
    return sections


def _split(text: str, size: int) -> list[str]:
    if len(text) <= size:
        return [text]
    parts, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        if len(cur) + len(para) + 2 <= size:
            cur = f"{cur}\n\n{para}" if cur else para
        else:
            if cur:
                parts.append(cur)
            while len(para) > size:  # very long paragraph: hard split on sentence boundary if possible
                cut = para.rfind(". ", 0, size)
                cut = cut + 1 if cut > size // 2 else size
                parts.append(para[:cut])
                para = para[cut:].strip()
            cur = para
    if cur:
        parts.append(cur)
    return parts


def structure_chunks(doc: Document, tenant: str, size: int = 900) -> list[Chunk]:
    chunks = []
    for s in parse_sections(doc):
        if not s.text.strip():
            continue
        header = " > ".join(s.path)
        for i, piece in enumerate(_split(s.text, size)):
            chunks.append(
                Chunk(
                    id=f"{s.id}:{i}",
                    doc_id=doc.id,
                    text=f"{header}\n{piece}",
                    tenant=tenant,
                    section_id=s.id,
                    section_path=s.path,
                    metadata={"title": doc.title, "source": doc.source},
                )
            )
    return chunks


def fixed_chunks(doc: Document, tenant: str, size: int = 900, overlap: int = 120) -> list[Chunk]:
    sections = parse_sections(doc)
    text = doc.text
    chunks, start, n = [], 0, 0
    step = max(1, size - overlap)
    while start < len(text):
        piece = text[start : start + size]
        owner = next((s for s in reversed(sections) if s.start <= start), sections[0] if sections else None)
        sid = owner.id if owner else f"{doc.id}#intro"
        chunks.append(
            Chunk(
                id=f"{doc.id}:f{n}",
                doc_id=doc.id,
                text=piece,
                tenant=tenant,
                section_id=sid,
                section_path=owner.path if owner else [doc.title],
                metadata={"title": doc.title, "source": doc.source},
            )
        )
        n += 1
        start += step
    return chunks


def chunk_document(doc: Document, tenant: str, method: str = "structure", size: int = 900, overlap: int = 120):
    if method == "fixed":
        return fixed_chunks(doc, tenant, size, overlap)
    return structure_chunks(doc, tenant, size)
