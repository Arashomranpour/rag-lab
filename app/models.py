"""Core data types shared by ingest, stores, strategies and eval."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    tenant: str = "default"
    section_id: str = ""  # "<doc_id>#<section-slug>", the unit gold_source_ids refer to
    section_path: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Chunk:
        return cls(**d)


@dataclass
class Hit:
    chunk_id: str
    score: float
    source: str = ""  # which index produced it: vector, bm25, graph, tree, hybrid
    chunk: Chunk | None = None

    @property
    def text(self) -> str:
        return self.chunk.text if self.chunk else ""

    @property
    def section_id(self) -> str:
        return self.chunk.section_id if self.chunk else ""


@dataclass
class Citation:
    id: str  # chunk id or section id
    section_id: str
    doc_id: str
    snippet: str = ""


@dataclass
class Step:
    kind: str  # retrieve, rewrite, grade, rerank, critique, navigate, route, generate, tool
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    trace: list[Step] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    strategy: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Document:
    id: str
    title: str
    text: str
    source: str = ""
    kind: str = "md"  # md, txt, html, pdf, csv
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Section:
    """Node of the section tree used by the vectorless strategy."""

    id: str
    title: str
    level: int
    text: str = ""
    summary: str = ""
    doc_id: str = ""
    children: list[Section] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "level": self.level,
            "text": self.text,
            "summary": self.summary,
            "doc_id": self.doc_id,
            "children": [c.to_dict() for c in self.children],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Section:
        return cls(
            id=d["id"],
            title=d["title"],
            level=d["level"],
            text=d.get("text", ""),
            summary=d.get("summary", ""),
            doc_id=d.get("doc_id", ""),
            children=[cls.from_dict(c) for c in d.get("children", [])],
        )

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()
