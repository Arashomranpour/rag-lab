"""Retrieval metrics (deterministic), answer metrics (lexical or DeepEval), cost and latency helpers."""

from __future__ import annotations

import math

from app.textutil import content_tokens, token_f1

IDK = ("i don't know", "i do not know")


# ---------------- retrieval ----------------------------------------------------------------------------------
def dedupe(ids: list[str]) -> list[str]:
    return list(dict.fromkeys(i for i in ids if i))


def hit_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    return 1.0 if set(retrieved[:k]) & set(gold) else 0.0


def recall_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    return len(set(retrieved[:k]) & set(gold)) / len(set(gold)) if gold else 0.0


def mrr(retrieved: list[str], gold: list[str]) -> float:
    g = set(gold)
    for i, r in enumerate(retrieved, 1):
        if r in g:
            return 1.0 / i
    return 0.0


# ---------------- answers: offline lexical judge -----------------------------------------------------------
def is_idk(answer: str) -> bool:
    a = answer.lower()
    return any(x in a for x in IDK) and len(content_tokens(a)) < 25


def lexical_correctness(answer: str, expected: str) -> float:
    """Share of the expected answer's content tokens (numbers, names, terms) present in the answer, blended with F1.
    A cheap proxy so the offline suite has an answer metric; the real eval uses DeepEval GEval."""
    if is_idk(answer):
        return 0.0
    exp = set(content_tokens(expected))
    if not exp:
        return 0.0
    got = set(content_tokens(answer))
    coverage = len(exp & got) / len(exp)
    return round(0.8 * coverage + 0.2 * token_f1(answer, expected), 4)


def lexical_faithfulness(answer: str, contexts: list[str]) -> float:
    """Share of answer content tokens found in the retrieved context."""
    toks = [t for t in content_tokens(answer) if not t.startswith("[")]
    if not toks or is_idk(answer):
        return 1.0 if is_idk(answer) else 0.0
    ctx = set(content_tokens(" ".join(contexts)))
    return round(sum(t in ctx for t in toks) / len(toks), 4)


# ---------------- answers: DeepEval --------------------------------------------------------------------------
def make_deepeval_judge(llm_client):
    """Wrap our LLM client as a DeepEval custom model (schema-aware, so structured metrics work)."""
    from deepeval.models import DeepEvalBaseLLM

    from app.llm.client import parse_json

    class Judge(DeepEvalBaseLLM):
        def __init__(self):
            self.c = llm_client

        def load_model(self):
            return self.c

        def generate(self, prompt: str, schema=None):
            r = self.c.complete("You are a careful evaluator. Follow the output format exactly.", prompt,
                                task="judge", json_mode=schema is not None)
            if schema is None:
                return r.text
            data = parse_json(r.text, {})
            return schema.model_validate(data)

        async def a_generate(self, prompt: str, schema=None):
            return self.generate(prompt, schema)

        def get_model_name(self):
            return f"raglab-judge:{self.c.name}"

    return Judge()


class DeepEvalScorer:
    """faithfulness, answer relevancy, contextual precision/recall, and GEval correctness vs expected_answer."""

    def __init__(self, judge, metrics: tuple[str, ...] = ("correctness", "faithfulness", "answer_relevancy",
                                                           "contextual_precision", "contextual_recall")):
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            FaithfulnessMetric,
            GEval,
        )
        from deepeval.test_case import LLMTestCase, LLMTestCaseParams

        self.LLMTestCase = LLMTestCase
        builders = {
            "correctness": lambda: GEval(
                name="Correctness",
                criteria="Judge whether the actual output states the same facts as the expected output. "
                "Penalise missing or contradicting facts; ignore wording and extra citations. "
                "An 'I don't know' answer scores 0 when the expected output contains an answer.",
                evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT,
                                   LLMTestCaseParams.EXPECTED_OUTPUT],
                model=judge, async_mode=False,
            ),
            "faithfulness": lambda: FaithfulnessMetric(model=judge, async_mode=False),
            "answer_relevancy": lambda: AnswerRelevancyMetric(model=judge, async_mode=False),
            "contextual_precision": lambda: ContextualPrecisionMetric(model=judge, async_mode=False),
            "contextual_recall": lambda: ContextualRecallMetric(model=judge, async_mode=False),
        }
        self.metrics = {m: builders[m]() for m in metrics}

    def score(self, question: str, answer: str, expected: str, contexts: list[str]) -> dict[str, float]:
        tc = self.LLMTestCase(input=question, actual_output=answer, expected_output=expected,
                              retrieval_context=contexts or ["(no context retrieved)"])
        out = {}
        for name, m in self.metrics.items():
            try:
                m.measure(tc)
                out[name] = float(m.score or 0.0)
            except Exception as e:  # a judge failure scores as missing, not as zero
                out[name] = float("nan")
                out[f"{name}_error"] = str(e)[:200]
        return out


# ---------------- aggregation helpers -----------------------------------------------------------------------
def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    idx = (len(v) - 1) * p
    lo, hi = math.floor(idx), math.ceil(idx)
    return v[lo] + (v[hi] - v[lo]) * (idx - lo)


def mean(values: list[float]) -> float:
    vals = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(vals) / len(vals) if vals else float("nan")
