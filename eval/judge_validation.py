"""Validate the LLM judge against human labels.

1. Make a labelling sheet of 20 answers from a real run (stratified over strategies and types):
       python -m eval.judge_validation make --records results/records.jsonl
2. A person fills `human_correct` (1 = answer is correct, 0 = not) in eval/datasets/judge_labels.jsonl.
   Labels must come from a human; the script refuses rows still set to null.
3. Score agreement between the human labels and the judge:
       python -m eval.judge_validation score --judge deepeval --llm groq
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from dotenv import load_dotenv

LABELS = Path("eval/datasets/judge_labels.jsonl")


def make(records: Path, n: int, seed: int) -> None:
    recs = [json.loads(ln) for ln in records.read_text(encoding="utf-8").splitlines() if ln.strip()]
    recs = [r for r in recs if not r.get("error") and r["strategy"] != "auto"]
    random.Random(seed).shuffle(recs)
    picked, seen = [], set()
    for r in recs:  # spread over (strategy, type) first
        key = (r["strategy"], r["type"])
        if key not in seen:
            picked.append(r)
            seen.add(key)
        if len(picked) == n:
            break
    rows = [{"id": f"{r['id']}:{r['strategy']}", "question": r["question"], "expected": r["expected"],
             "answer": r["answer"], "human_correct": None} for r in picked]
    LABELS.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows to {LABELS}; fill human_correct with 1 or 0")


def cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score(judge: str, llm: str, threshold: float) -> None:
    rows = [json.loads(ln) for ln in LABELS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if any(r["human_correct"] is None for r in rows):
        raise SystemExit("some rows have no human label yet: fill human_correct first")
    if judge == "deepeval":
        from app.config import LLMConfig
        from app.llm.client import make_llm
        from eval.metrics import DeepEvalScorer, make_deepeval_judge

        scorer = DeepEvalScorer(make_deepeval_judge(make_llm(LLMConfig(provider=llm))), metrics=("correctness",))
        judged = [scorer.score(r["question"], r["answer"], r["expected"], [])["correctness"] for r in rows]
    else:
        from eval.metrics import lexical_correctness

        judged = [lexical_correctness(r["answer"], r["expected"]) for r in rows]
    human = [int(r["human_correct"]) for r in rows]
    jbin = [1 if s >= threshold else 0 for s in judged]
    agree = sum(h == j for h, j in zip(human, jbin, strict=True)) / len(rows)
    print(f"judge={judge} n={len(rows)} threshold={threshold}")
    print(f"agreement: {agree:.1%}   cohen kappa: {cohen_kappa(human, jbin):.3f}")
    for r, s, h in zip(rows, judged, human, strict=True):
        if (s >= threshold) != bool(h):
            print(f"  disagree {r['id']}: human={h} judge={s:.2f}  Q: {r['question'][:70]}")


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--records", default="results/records.jsonl")
    m.add_argument("--n", type=int, default=20)
    m.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--judge", default="deepeval", choices=["deepeval", "lexical"])
    s.add_argument("--llm", default="groq")
    s.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    if a.cmd == "make":
        make(Path(a.records), a.n, a.seed)
    else:
        score(a.judge, a.llm, a.threshold)


if __name__ == "__main__":
    main()
