"""LLM clients. Every strategy talks to `LLMClient`; none builds its own client.

`task` labels each call (answer, grade, rewrite, ...). Real clients ignore it except for picking the
small model; the fake client uses it to produce deterministic, structured output for offline tests.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

# Tasks that go to the cheaper small model.
SMALL_TASKS = {"grade", "classify", "extract_entities", "critique", "retrieve_decision", "summarize", "navigate"}


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


@dataclass
class Usage:
    """Accumulates token use across the calls of one strategy run."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    by_model: dict[str, list[int]] = field(default_factory=dict)

    def add(self, r: LLMResult) -> None:
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        m = self.by_model.setdefault(r.model, [0, 0])
        m[0] += r.prompt_tokens
        m[1] += r.completion_tokens


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str, *, task: str = "answer", json_mode: bool = False) -> LLMResult: ...


def parse_json(text: str, default: Any = None) -> Any:
    """Tolerant JSON parse: strips code fences and finds the first {...} or [...] block."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i, j = t.find(open_c), t.rfind(close_c)
        if i != -1 and j > i:
            try:
                return json.loads(t[i : j + 1])
            except Exception:
                continue
    return default


class OpenAICompatibleClient:
    """Groq, OpenAI and Azure OpenAI all speak the OpenAI chat API."""

    def __init__(self, provider: str, model: str, small_model: str, api_key: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 700):
        from openai import AzureOpenAI, OpenAI

        self.provider = provider
        self.model = model
        self.small_model = small_model or model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.name = f"{provider}:{model}"
        if provider == "groq":
            key = api_key or os.environ.get("GROQ_API_KEY")
            if not key:
                raise ValueError("No Groq key. Set GROQ_API_KEY in .env or send X-LLM-Key (bring your own key).")
            # max_retries: the SDK waits out 429s using Groq's retry-after header.
            self._client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", max_retries=6)
        elif provider == "azure_openai":
            self._client = AzureOpenAI(
                api_key=api_key or os.environ.get("AZURE_OPENAI_API_KEY"),
                azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            )
        else:
            self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def complete(self, system: str, user: str, *, task: str = "answer", json_mode: bool = False) -> LLMResult:
        model = self.small_model if task in SMALL_TASKS else self.model
        kwargs: dict[str, Any] = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if "gpt-oss" in model:
            # Reasoning models spend max_tokens on hidden reasoning too; keep it short so the answer fits.
            kwargs["reasoning_effort"] = "low"
        resp = self._client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **kwargs,
        )
        u = resp.usage
        return LLMResult(
            text=resp.choices[0].message.content or "",
            prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(u, "completion_tokens", 0) or 0,
            model=model,
        )


class BedrockClient:
    def __init__(self, model: str, small_model: str, temperature: float = 0.0, max_tokens: int = 700):
        import boto3

        self._c = boto3.client("bedrock-runtime")
        self.model, self.small_model = model, small_model or model
        self.temperature, self.max_tokens = temperature, max_tokens
        self.name = f"bedrock:{model}"

    def complete(self, system: str, user: str, *, task: str = "answer", json_mode: bool = False) -> LLMResult:
        model = self.small_model if task in SMALL_TASKS else self.model
        r = self._c.converse(
            modelId=model,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"temperature": self.temperature, "maxTokens": self.max_tokens},
        )
        text = "".join(p.get("text", "") for p in r["output"]["message"]["content"])
        u = r.get("usage", {})
        return LLMResult(text, u.get("inputTokens", 0), u.get("outputTokens", 0), model)


def make_llm(cfg, api_key: str | None = None) -> LLMClient:
    """Build the client from an LLMConfig. `api_key` is the caller's own key (BYOK)."""
    if cfg.provider == "fake":
        from app.llm.fake import FakeLLM

        return FakeLLM()
    if cfg.provider == "bedrock":
        return BedrockClient(cfg.model, cfg.small_model, cfg.temperature, cfg.max_tokens)
    return OpenAICompatibleClient(cfg.provider, cfg.model, cfg.small_model, api_key, cfg.temperature, cfg.max_tokens)
