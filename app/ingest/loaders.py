"""Loaders turn md, txt, html, pdf and csv into Documents with markdown-style headings."""

from __future__ import annotations

import csv
import io
from html.parser import HTMLParser
from pathlib import Path

from app.models import Document
from app.textutil import slugify

SUPPORTED = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf", ".csv"}


class _HTMLToMd(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in ("p", "li", "br", "tr", "div"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip -= 1
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def html_to_markdown(html: str) -> str:
    p = _HTMLToMd()
    p.feed(html)
    return "".join(p.out)


def csv_to_markdown(title: str, text: str) -> str:
    """One section per row, headed by the first column, so each record is retrievable and citable on its own."""
    rows = list(csv.DictReader(io.StringIO(text)))
    lines = [f"# {title}"]
    for r in rows:
        first = next(iter(r.values()), "")
        lines.append(f"\n## {first}")
        lines += [f"{k}: {v}" for k, v in r.items() if v not in (None, "")]
    return "\n".join(lines)


def load_bytes(filename: str, data: bytes) -> Document:
    path = Path(filename)
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"unsupported file type {ext}")
    title = path.stem.replace("_", " ").replace("-", " ").title()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = f"# {title}\n\n" + "\n\n".join(
            f"## Page {i}\n{p.extract_text() or ''}" for i, p in enumerate(reader.pages, 1)
        )
        kind = "pdf"
    else:
        raw = data.decode("utf-8", errors="replace")
        if ext in (".html", ".htm"):
            text, kind = html_to_markdown(raw), "html"
        elif ext == ".csv":
            text, kind = csv_to_markdown(title, raw), "csv"
        else:
            text, kind = raw, "md" if ext in (".md", ".markdown") else "txt"
    first = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), title)
    return Document(id=slugify(path.stem), title=first, text=text, source=filename, kind=kind)


def load_path(path: str | Path) -> list[Document]:
    p = Path(path)
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED)
    return [load_bytes(f.name, f.read_bytes()) for f in files]
