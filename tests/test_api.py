import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

CORPUS = Path(__file__).resolve().parents[1] / "eval" / "datasets" / "corpus"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGLAB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAGLAB_API_KEYS", "key-a:alpha,key-b:beta")
    monkeypatch.setenv("RAGLAB_PUBLIC_DEMO", "1")
    monkeypatch.delenv("RAGLAB_ALLOW_SERVER_LLM_KEY", raising=False)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("store: memory\nembedder: hash\nbuild_graph: true\nretrieval:\n  rerank: lexical\n")
    monkeypatch.setenv("RAGLAB_CONFIG", str(cfg))
    monkeypatch.setenv("RAGLAB_TENANT_CONFIG_DIR", str(tmp_path / "no-tenant-configs"))
    import app.api.main as m

    importlib.reload(m)
    return TestClient(m.app)


OFF = {"X-Offline": "1"}


def test_health(client):
    assert client.get("/healthz").json()["ok"]


def test_ingest_needs_key_and_tenants_are_isolated(client):
    f = ("faq.md", (CORPUS / "support" / "faq.md").read_bytes(), "text/markdown")
    assert client.post("/v1/ingest", files=[("files", f)], headers=OFF).status_code == 403
    assert client.post("/v1/ingest", files=[("files", f)], headers={**OFF, "X-API-Key": "wrong"}).status_code == 401
    r = client.post("/v1/ingest", files=[("files", f)], headers={**OFF, "X-API-Key": "key-a"})
    assert r.status_code == 200 and r.json()["tenant"] == "alpha" and r.json()["chunks"] > 5

    q = {"question": "How long is a password reset link valid?", "strategy": "hybrid"}
    a = client.post("/v1/query", json=q, headers={**OFF, "X-API-Key": "key-a"}).json()
    assert "30 minutes" in a["text"]
    b = client.post("/v1/query", json=q, headers={**OFF, "X-API-Key": "key-b"}).json()
    assert b["citations"] == [], "tenant beta must not see alpha's documents"


def test_query_requires_llm_key_or_offline(client):
    r = client.post("/v1/query", json={"question": "hi"})
    assert r.status_code == 400 and "X-LLM-Key" in r.json()["detail"]


def test_bad_upload_type(client):
    r = client.post("/v1/ingest", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))],
                    headers={**OFF, "X-API-Key": "key-a"})
    assert r.status_code == 415


def test_compare_validates_names(client):
    r = client.post("/v1/compare", json={"question": "q", "strategies": ["nope"]}, headers=OFF)
    assert r.status_code == 400
