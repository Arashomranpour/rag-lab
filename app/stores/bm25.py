"""BM25 via SQLite FTS5. Also the docstore: the one place chunk text and metadata live."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from app.models import Chunk, Hit
from app.textutil import content_tokens


def _locked(fn):
    def wrapper(self, *a, **kw):
        with self.lock:
            return fn(self, *a, **kw)

    wrapper.__name__ = fn.__name__
    return wrapper


class BM25Store:
    name = "bm25"

    def __init__(self, path: Path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.RLock()  # one connection shared by API/eval threads: serialise access
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, tenant TEXT, doc_id TEXT, section_id TEXT, json TEXT);
            CREATE INDEX IF NOT EXISTS chunks_tenant ON chunks(tenant);
            CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(id UNINDEXED, tenant UNINDEXED, text, tokenize='porter unicode61');
            """
        )

    @_locked
    def add(self, chunks: list[Chunk]) -> None:
        with self.db:
            for c in chunks:
                self.db.execute("DELETE FROM fts WHERE id = ?", (c.id,))
                self.db.execute(
                    "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?)",
                    (c.id, c.tenant, c.doc_id, c.section_id, json.dumps(c.to_dict())),
                )
                title = " ".join(c.section_path)
                self.db.execute("INSERT INTO fts VALUES (?,?,?)", (c.id, c.tenant, f"{title}\n{c.text}"))

    @_locked
    def search(self, query: str, k: int, tenant: str) -> list[Hit]:
        terms = [t.replace('"', "") for t in content_tokens(query)]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        rows = self.db.execute(
            "SELECT id, bm25(fts) AS s FROM fts WHERE fts MATCH ? AND tenant = ? ORDER BY s LIMIT ?",
            (match, tenant, k),
        ).fetchall()
        return [Hit(r[0], -float(r[1]), "bm25") for r in rows]

    @_locked
    def get(self, ids: list[str]) -> dict[str, Chunk]:
        if not ids:
            return {}
        q = ",".join("?" * len(ids))
        rows = self.db.execute(f"SELECT id, json FROM chunks WHERE id IN ({q})", ids).fetchall()
        return {r[0]: Chunk.from_dict(json.loads(r[1])) for r in rows}

    @_locked
    def all_chunks(self, tenant: str) -> list[Chunk]:
        rows = self.db.execute("SELECT json FROM chunks WHERE tenant = ? ORDER BY rowid", (tenant,)).fetchall()
        return [Chunk.from_dict(json.loads(r[0])) for r in rows]

    @_locked
    def by_section(self, section_id: str) -> list[Chunk]:
        rows = self.db.execute("SELECT json FROM chunks WHERE section_id = ? ORDER BY rowid", (section_id,)).fetchall()
        return [Chunk.from_dict(json.loads(r[0])) for r in rows]

    @_locked
    def reset(self, tenant: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM chunks WHERE tenant = ?", (tenant,))
            self.db.execute("DELETE FROM fts WHERE tenant = ?", (tenant,))

    @_locked
    def count(self, tenant: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM chunks WHERE tenant = ?", (tenant,)).fetchone()[0]
