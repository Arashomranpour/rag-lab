"""Version 2 router: pick, per question type, the strategy with the best score in the eval matrix."""

from __future__ import annotations

import csv
from pathlib import Path

PRIMARY = "score"  # composite column written by eval/run_eval.py


def best_per_type(matrix_path: str | Path, metric: str = PRIMARY, exclude: tuple[str, ...] = ("auto", "oracle")) -> dict[str, str]:
    p = Path(matrix_path)
    if not p.exists():
        return {}
    best: dict[str, tuple[float, float, str]] = {}
    with p.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["strategy"] in exclude or row["type"] == "all":
                continue
            score = float(row.get(metric) or 0)
            cost = float(row.get("cost_usd_per_q") or 0)
            cur = best.get(row["type"])
            # higher score wins; on a tie the cheaper strategy wins
            if cur is None or score > cur[0] or (score == cur[0] and cost < cur[1]):
                best[row["type"]] = (score, cost, row["strategy"])
    return {t: v[2] for t, v in best.items()}
