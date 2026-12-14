from pathlib import Path

import pytest

from app.config import TenantConfig
from app.engine import RagLab
from app.llm.fake import FakeLLM

CORPUS = Path(__file__).resolve().parents[1] / "eval" / "datasets" / "corpus"


def make_cfg(tmp: Path, tenant: str = "t1", store: str = "memory") -> TenantConfig:
    cfg = TenantConfig(tenant=tenant, store=store, embedder="hash", data_dir=str(tmp))
    cfg.llm.provider = "fake"
    cfg.retrieval.rerank = "lexical"
    return cfg


@pytest.fixture(scope="session")
def lab(tmp_path_factory) -> RagLab:
    lab = RagLab(make_cfg(tmp_path_factory.mktemp("lab")), llm=FakeLLM())
    lab.ingest_path(str(CORPUS), reset=True)
    return lab
