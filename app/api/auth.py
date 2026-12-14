"""API-key auth with per-tenant isolation, and bring-your-own-key for the LLM.

RAGLAB_API_KEYS="key1:tenant_a,key2:tenant_b"  maps an API key to exactly one tenant; a key can never reach
another tenant's indexes. Keys are compared as SHA-256 digests in constant time.

The LLM key is the caller's own (header X-LLM-Key). The server only falls back to its own GROQ_API_KEY when
RAGLAB_ALLOW_SERVER_LLM_KEY=1, which is meant for local development.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass

from fastapi import Header, HTTPException

DEMO_TENANT = "demo"


def _digest(k: str) -> bytes:
    return hashlib.sha256(k.encode()).digest()


def _key_table() -> list[tuple[bytes, str]]:
    raw = os.environ.get("RAGLAB_API_KEYS", "")
    out = []
    for pair in raw.split(","):
        if ":" in pair:
            key, tenant = pair.split(":", 1)
            if key.strip() and tenant.strip():
                out.append((_digest(key.strip()), tenant.strip()))
    return out


@dataclass
class Caller:
    tenant: str
    authenticated: bool
    llm_key: str | None
    offline: bool


def public_demo() -> bool:
    return os.environ.get("RAGLAB_PUBLIC_DEMO", "0") == "1"


def caller(
    x_api_key: str | None = Header(default=None),
    x_llm_key: str | None = Header(default=None),
    x_offline: str | None = Header(default=None),
) -> Caller:
    offline = (x_offline or "").lower() in ("1", "true", "yes")
    llm_key = x_llm_key or (os.environ.get("GROQ_API_KEY") if os.environ.get("RAGLAB_ALLOW_SERVER_LLM_KEY") == "1" else None)
    if x_api_key:
        d = _digest(x_api_key)
        for kd, tenant in _key_table():
            if hmac.compare_digest(d, kd):
                return Caller(tenant, True, llm_key, offline)
        raise HTTPException(401, "invalid API key")
    if public_demo():
        return Caller(DEMO_TENANT, False, llm_key, offline)
    raise HTTPException(401, "missing X-API-Key")


def require_auth(c: Caller) -> None:
    if not c.authenticated:
        raise HTTPException(403, "this endpoint needs an API key (the public demo tenant is read-only)")


def require_llm(c: Caller) -> None:
    if not c.llm_key and not c.offline:
        raise HTTPException(
            400,
            "No LLM key. Send your own Groq key in the X-LLM-Key header (it is used for this request only and "
            "never stored), or send X-Offline: 1 to use the deterministic offline model.",
        )
