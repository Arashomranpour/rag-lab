"""FastAPI service.

    uvicorn app.api.main:app --reload
"""

from __future__ import annotations

import csv
import os
import threading
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.api.auth import Caller, caller, public_demo, require_auth, require_llm
from app.config import ALL_STRATEGIES, TenantConfig, load_config
from app.engine import RagLab
from app.ingest.loaders import SUPPORTED, load_bytes
from app.llm.client import make_llm
from app.llm.fake import FakeLLM

load_dotenv()
ROOT = Path(__file__).resolve().parents[2]
MAX_FILE_BYTES = 20 * 1024 * 1024

app = FastAPI(title="RAG Lab", version="0.1.0",
              description="Nine RAG strategies behind one API, evaluated on the same golden dataset.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in os.environ.get("RAGLAB_CORS_ORIGINS", "*").split(",") if o],
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "X-LLM-Key", "X-Offline", "Content-Type"],
)

_labs: dict[str, RagLab] = {}
_labs_lock = threading.Lock()
_runs: dict[str, dict] = {}


def tenant_config(tenant: str) -> TenantConfig:
    per_tenant = Path(os.environ.get("RAGLAB_TENANT_CONFIG_DIR", ROOT / "configs" / "tenants")) / f"{tenant}.yaml"
    base = os.environ.get("RAGLAB_CONFIG")
    path = per_tenant if per_tenant.exists() else (base if base else None)
    return load_config(path, tenant=tenant)


def get_lab(c: Caller) -> RagLab:
    with _labs_lock:
        if c.tenant not in _labs:
            # built with the offline model; every request swaps in its own client below
            _labs[c.tenant] = RagLab(tenant_config(c.tenant), llm=FakeLLM())
    lab = _labs[c.tenant]
    if c.offline:
        return lab.with_llm(FakeLLM())
    require_llm(c)
    return lab.with_llm(make_llm(lab.cfg.llm, c.llm_key))


class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    strategy: str = "auto"


class CompareIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    strategies: list[str] | None = None


class EvalIn(BaseModel):
    limit: int | None = Field(default=4, ge=1, le=16, description="questions per type")
    strategies: list[str] | None = None
    judge: str = "lexical"


def _answer_out(lab: RagLab, ans) -> dict:
    d = ans.to_dict()
    d["cost_usd"] = round(lab.cost_usd(ans), 6)
    d["llm"] = lab.llm.name
    return d


@app.get("/healthz")
def healthz():
    return {"ok": True, "public_demo": public_demo()}


@app.get("/v1/strategies")
def strategies():
    return {"strategies": ALL_STRATEGIES, "auto": "router picks per question type"}


@app.get("/v1/stats")
def stats(c: Caller = Depends(caller)):
    lab = _labs.get(c.tenant) or RagLab(tenant_config(c.tenant), llm=FakeLLM())
    return {"tenant": c.tenant, "chunks": lab.idx.bm25.count(c.tenant),
            "graph_nodes": lab.idx.graph.g.number_of_nodes(), "documents": len(lab.idx.tree.roots),
            "store": lab.cfg.store, "embedder": lab.cfg.embedder, "router_mode": lab.cfg.router_mode}


@app.post("/v1/ingest")
async def ingest(files: list[UploadFile] = File(...), reset: bool = False, c: Caller = Depends(caller)):
    require_auth(c)
    lab = get_lab(c)
    docs = []
    raw_dir = lab.cfg.tenant_dir() / "docs"
    raw_dir.mkdir(exist_ok=True)
    for f in files:
        name = Path(f.filename or "upload.txt").name
        if Path(name).suffix.lower() not in SUPPORTED:
            raise HTTPException(415, f"{name}: supported types are {sorted(SUPPORTED)}")
        data = await f.read()
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, f"{name} is larger than 20 MB")
        (raw_dir / name).write_bytes(data)
        docs.append(load_bytes(name, data))
    with _labs_lock:  # one ingest at a time per process
        stats = lab.ingest_documents(docs, reset=reset)
    return {"tenant": c.tenant, **stats.to_dict()}


@app.post("/v1/query")
def query(body: QueryIn, c: Caller = Depends(caller)):
    lab = get_lab(c)
    try:
        return _answer_out(lab, lab.query(body.question, body.strategy))
    except KeyError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/v1/compare")
def compare(body: CompareIn, c: Caller = Depends(caller)):
    lab = get_lab(c)
    names = body.strategies or list(lab.strategies)
    unknown = [n for n in names if n not in lab.strategies]
    if unknown:
        raise HTTPException(400, f"unknown strategies {unknown}")
    return {"question": body.question, "answers": {n: _answer_out(lab, a) for n, a in lab.compare(body.question, names).items()}}


@app.post("/v1/eval/runs", status_code=202)
def start_eval(body: EvalIn, c: Caller = Depends(caller)):
    require_auth(c)
    if not c.offline:
        require_llm(c)
    run_id = uuid.uuid4().hex[:10]
    out = ROOT / "results" / "runs" / c.tenant / run_id
    argv = ["--llm", "fake" if c.offline else "groq", "--out", str(out), "--judge", body.judge,
            "--limit", str(body.limit or 4)]
    if body.strategies:
        argv += ["--strategies", ",".join(body.strategies)]
    _runs[run_id] = {"id": run_id, "tenant": c.tenant, "status": "running", "out": str(out)}

    def work():
        from eval.run_eval import main as run_eval

        try:
            _runs[run_id]["summary"] = run_eval(argv, api_key=c.llm_key)
            _runs[run_id]["status"] = "done"
        except Exception as e:
            _runs[run_id].update(status="failed", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True).start()
    return {"id": run_id, "status": "running"}


def _read_matrix(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@app.get("/v1/eval/runs/{run_id}")
def get_eval(run_id: str, c: Caller = Depends(caller)):
    r = _runs.get(run_id)
    if not r or r["tenant"] != c.tenant:
        raise HTTPException(404, "no such run")
    out = Path(r["out"])
    report = (out / "report.md").read_text(encoding="utf-8") if (out / "report.md").exists() else None
    return {**{k: v for k, v in r.items() if k != "out"}, "matrix": _read_matrix(out / "matrix.csv"), "report": report}


@app.get("/v1/eval/matrix")
def latest_matrix(kind: str = "real"):
    """The committed eval matrix: kind=real (results/) or offline (results/offline/, fake LLM)."""
    base = ROOT / "results" / ("offline" if kind == "offline" else "")
    report = base / "report.md"
    return {"kind": kind, "matrix": _read_matrix(base / "matrix.csv"),
            "report": report.read_text(encoding="utf-8") if report.exists() else None}
