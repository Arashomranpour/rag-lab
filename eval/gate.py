"""CI regression gate: fail if any strategy's overall score or hit@5 drops more than THRESHOLD below the baseline.

    python -m eval.gate --summary results/offline/summary.json --baseline eval/baseline_offline.json
    python -m eval.gate ... --update   # accept the current numbers as the new baseline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

METRICS = ("score", "hit@5")


def compare(summary: dict, baseline: dict, threshold: float) -> list[str]:
    failures = []
    for strat, base in baseline["overall"].items():
        cur = summary["overall"].get(strat)
        if cur is None:
            failures.append(f"{strat}: missing from this run")
            continue
        if cur.get("errors", 0) > base.get("errors", 0):
            failures.append(f"{strat}: errors {base.get('errors', 0)} -> {cur['errors']}")
        for m in METRICS:
            drop = base[m] - cur[m]
            if drop > threshold:
                failures.append(f"{strat}: {m} {base[m]:.3f} -> {cur[m]:.3f} (drop {drop:.3f} > {threshold})")
    return failures


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/offline/summary.json")
    ap.add_argument("--baseline", default="eval/baseline_offline.json")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--update", action="store_true")
    a = ap.parse_args(argv)
    summary = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    if a.update or not Path(a.baseline).exists():
        Path(a.baseline).write_text(json.dumps({"overall": summary["overall"]}, indent=2), encoding="utf-8")
        print(f"baseline written to {a.baseline}")
        return 0
    failures = compare(summary, json.loads(Path(a.baseline).read_text(encoding="utf-8")), a.threshold)
    if failures:
        print("REGRESSION GATE FAILED")
        print("\n".join(f"  - {f}" for f in failures))
        return 1
    print(f"gate passed: {len(summary['overall'])} strategies within {a.threshold} of baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
