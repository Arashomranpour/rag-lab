"""Per-tenant configuration. One YAML file per customer; everything has a default."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

ALL_STRATEGIES = [
    "naive",
    "advanced",
    "hybrid",
    "corrective",
    "self_rag",
    "graph_rag",
    "vectorless",
    "agentic",
    "modular",
]


class ChunkingConfig(BaseModel):
    method: Literal["fixed", "structure"] = "structure"
    size: int = 900  # characters
    overlap: int = 120


class LLMConfig(BaseModel):
    provider: Literal["groq", "openai", "azure_openai", "bedrock", "fake"] = "groq"
    model: str = "llama-3.3-70b-versatile"
    small_model: str = "llama-3.1-8b-instant"  # used for grading, classification, extraction
    temperature: float = 0.0
    max_tokens: int = 700
    # USD per million tokens, used for cost estimates only. Check the provider's current price list.
    prices: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: {
            "llama-3.3-70b-versatile": (0.59, 0.79),
            "llama-3.1-8b-instant": (0.05, 0.08),
            "fake": (0.0, 0.0),
        }
    )


class RetrievalConfig(BaseModel):
    k: int = 5
    rrf_k: int = 60
    multi_query: int = 3
    rerank: Literal["cross_encoder", "lexical", "none"] = "lexical"
    graph_hops: int = 1
    tree_beam: int = 2


class TenantConfig(BaseModel):
    tenant: str = "default"
    store: Literal["memory", "chroma", "faiss", "s3vectors", "azure_search"] = Field(
        default_factory=lambda: os.environ.get("RAGLAB_STORE", "faiss")
    )
    embedder: Literal["hash", "fastembed"] = "fastembed"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    strategies: list[str] = Field(default_factory=lambda: list(ALL_STRATEGIES))
    router_mode: Literal["rules", "classifier", "matrix"] = "rules"
    matrix_path: str = "results/matrix.csv"
    modular_config: str = "configs/modular_example.yaml"
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    build_graph: bool = True
    build_tree: bool = True
    data_dir: str = Field(default_factory=lambda: os.environ.get("RAGLAB_DATA_DIR", "data"))

    # store-specific settings
    chroma_host: str | None = Field(default_factory=lambda: os.environ.get("CHROMA_HOST"))
    chroma_port: int = 8000
    s3vectors_bucket: str | None = Field(default_factory=lambda: os.environ.get("S3VECTORS_BUCKET"))
    s3vectors_index: str = "raglab"
    azure_search_endpoint: str | None = Field(default_factory=lambda: os.environ.get("AZURE_SEARCH_ENDPOINT"))
    azure_search_index: str = "raglab"

    def tenant_dir(self) -> Path:
        p = Path(self.data_dir) / self.tenant
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_config(path: str | Path | None = None, **overrides) -> TenantConfig:
    data: dict = {}
    if path:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    data.update({k: v for k, v in overrides.items() if v is not None})
    return TenantConfig(**data)
