"""Version 1 router part 2: small LLM classifier, with the rules as fallback when the LLM answer is unusable."""

from __future__ import annotations

from app.llm import prompts
from app.router.rules import QTYPES, classify_rules


def classify_llm(question: str, ctx) -> str:
    sys, user = prompts.classify(question)
    t = str(ctx.complete_json(sys, user, "classify", {}).get("type", "")).strip().lower()
    return t if t in QTYPES else classify_rules(question)
