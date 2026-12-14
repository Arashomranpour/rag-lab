"""Build the demo tenant's indexes from the eval corpus into ./seed/demo, to bake into the image.

Uses the real LLM for graph extraction and section summaries (GROQ_API_KEY from .env).

    python -m scripts.seed_demo
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from dotenv import load_dotenv

from app.config import load_config
from app.engine import RagLab

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "seed"))
    ap.add_argument("--llm", default="groq")
    a = ap.parse_args()
    shutil.rmtree(Path(a.out) / "demo", ignore_errors=True)
    cfg = load_config(ROOT / "configs" / "tenants" / "demo.yaml", tenant="demo", store="faiss")
    cfg.data_dir = a.out
    cfg.llm.provider = a.llm
    stats = RagLab(cfg).ingest_path(str(ROOT / "eval" / "datasets" / "corpus"), reset=True)
    print(stats.to_dict())


if __name__ == "__main__":
    main()
