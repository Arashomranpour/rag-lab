"""Section tree (one root per document) persisted as JSON. No embeddings."""

from __future__ import annotations

import json
from pathlib import Path

from app.models import Section


class TreeStore:
    name = "tree"

    def __init__(self, path: Path):
        self.path = Path(path)
        self.roots: list[Section] = []
        if self.path.exists():
            self.roots = [Section.from_dict(d) for d in json.loads(self.path.read_text(encoding="utf-8"))]

    def set(self, roots: list[Section]) -> None:
        self.roots = roots
        self.path.write_text(json.dumps([r.to_dict() for r in roots]), encoding="utf-8")

    def add(self, roots: list[Section]) -> None:
        ids = {r.id for r in roots}
        self.set([r for r in self.roots if r.id not in ids] + roots)

    def get(self, section_id: str) -> Section | None:
        for r in self.roots:
            for s in r.walk():
                if s.id == section_id:
                    return s
        return None
