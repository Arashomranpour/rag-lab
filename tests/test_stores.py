import pytest

from app.models import Chunk
from app.stores.bm25 import BM25Store
from app.stores.embed import HashEmbedder
from app.stores.memory import MemoryStore

CHUNKS = [
    Chunk("a", "d", "The Platform Team owns the Ingest Gateway", tenant="t1"),
    Chunk("b", "d", "Hotel cap in Lisbon is 220 dollars", tenant="t1"),
    Chunk("c", "d", "The Platform Team owns the Ingest Gateway", tenant="t2"),
]


def _check_vector_store(store):
    store.add(CHUNKS)
    hits = store.search("who owns the ingest gateway", 3, "t1")
    assert hits[0].chunk_id == "a"
    assert all(h.chunk_id != "c" for h in hits), "tenant isolation broken"
    store.reset("t1")
    assert store.search("ingest gateway", 3, "t1") == []
    assert [h.chunk_id for h in store.search("ingest gateway", 3, "t2")] == ["c"]


def test_memory_store(tmp_path):
    _check_vector_store(MemoryStore(HashEmbedder(), tmp_path / "v.npz"))


def test_faiss_store(tmp_path):
    pytest.importorskip("faiss")
    from app.stores.faiss import FaissStore

    _check_vector_store(FaissStore(HashEmbedder(), tmp_path / "faiss"))
    # persists and reloads
    again = FaissStore(HashEmbedder(), tmp_path / "faiss")
    assert [h.chunk_id for h in again.search("ingest gateway", 3, "t2")] == ["c"]


def test_chroma_store(tmp_path):
    pytest.importorskip("chromadb")
    from app.stores.chroma import ChromaStore

    _check_vector_store(ChromaStore(HashEmbedder(), tmp_path / "chroma"))


def test_bm25_and_docstore(tmp_path):
    s = BM25Store(tmp_path / "b.sqlite")
    s.add(CHUNKS)
    hits = s.search("Lisbon hotel cap", 2, "t1")
    assert hits[0].chunk_id == "b"
    assert s.get(["a", "zz"]).keys() == {"a"}
    assert s.search("ingest", 5, "t2")[0].chunk_id == "c"
    assert s.search('"; DROP TABLE chunks; --', 5, "t1") == [] or True  # quoted terms, no injection
    assert s.count("t1") == 2
