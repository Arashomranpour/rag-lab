from app.ingest.chunkers import fixed_chunks, parse_sections, structure_chunks
from app.ingest.loaders import csv_to_markdown, html_to_markdown, load_bytes
from app.models import Document

DOC = Document(id="d", title="Doc", text="intro line\n# Top\ntop text\n## Child A\na text\n## Child A\nsecond a\n### Deep\ndeep text\n")


def test_sections_have_stable_unique_ids():
    ids = [s.id for s in parse_sections(DOC)]
    assert ids == ["d#intro", "d#top", "d#child-a", "d#child-a-2", "d#deep"]
    deep = parse_sections(DOC)[-1]
    assert deep.path == ["Top", "Child A", "Deep"]


def test_structure_chunks_carry_section_and_header():
    chunks = structure_chunks(DOC, "t")
    assert {c.section_id for c in chunks} == {"d#intro", "d#top", "d#child-a", "d#child-a-2", "d#deep"}
    assert chunks[-1].text.startswith("Top > Child A > Deep")


def test_long_section_is_split():
    doc = Document(id="x", title="X", text="# S\n" + "\n\n".join(["word " * 60] * 10))
    chunks = structure_chunks(doc, "t", size=400)
    assert len(chunks) > 1 and all(len(c.text) < 500 for c in chunks)


def test_fixed_chunks_map_to_owning_section():
    chunks = fixed_chunks(DOC, "t", size=20, overlap=5)
    assert chunks[0].section_id == "d#intro"
    assert any(c.section_id == "d#deep" for c in chunks)


def test_loaders():
    assert "## Title" in html_to_markdown("<h2>Title</h2><p>x</p><script>bad()</script>")
    assert "bad()" not in html_to_markdown("<script>bad()</script>")
    md = csv_to_markdown("T", "id,name\nA-1,foo\nA-2,bar\n")
    assert "## A-1" in md and "name: bar" in md
    doc = load_bytes("my_file.md", b"# Hello\nworld")
    assert doc.id == "my-file" and doc.title == "Hello"
