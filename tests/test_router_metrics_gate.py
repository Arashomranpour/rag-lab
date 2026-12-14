import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from app.ingest.chunkers import parse_sections
from app.ingest.loaders import load_path
from app.router import Router
from app.router.from_matrix import best_per_type
from app.router.rules import classify_rules
from eval import metrics as M
from eval.gate import compare

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("q,t", [
    ("How many tickets are still open?", "aggregate"),
    ("Who leads the team that owns Helio Vault?", "multi_hop"),
    ("What is the liability cap under the Master Services Agreement?", "long_doc"),
    ("forgot login", "ambiguous"),
    ("What programming language is the Ingest Gateway written in?", "factoid"),
])
def test_rules(q, t):
    assert classify_rules(q) == t


def test_matrix_router(tmp_path):
    p = tmp_path / "m.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "type", "score", "cost_usd_per_q"])
        w.writerows([["naive", "factoid", 0.5, 0.001], ["hybrid", "factoid", 0.5, 0.0005],
                     ["graph_rag", "multi_hop", 0.9, 0.01], ["naive", "multi_hop", 0.4, 0.001],
                     ["oracle", "factoid", 0.99, 0], ["hybrid", "all", 0.99, 0]])
    assert best_per_type(p) == {"factoid": "hybrid", "multi_hop": "graph_rag"}
    assert Router("matrix", str(p)).routes["multi_hop"] == "graph_rag"


def test_retrieval_metrics():
    assert M.hit_at_k(["a", "b", "c"], ["c"], 2) == 0.0
    assert M.hit_at_k(["a", "b", "c"], ["c"], 3) == 1.0
    assert M.mrr(["a", "b", "c"], ["b", "c"]) == 0.5
    assert M.recall_at_k(["a", "b"], ["a", "x"], 5) == 0.5


def test_answer_metrics():
    assert M.lexical_correctness("I don't know.", "90 days") == 0.0
    assert M.lexical_correctness("Retention is 90 days on Standard [x]", "90 days on the Standard plan") > 0.6
    assert M.lexical_faithfulness("cap is 220 dollars", ["Hotel cap in Lisbon is 220 dollars"]) == 1.0
    assert M.percentile([1, 2, 3, 4], 0.5) == 2.5


def test_gate_detects_drop():
    base = {"overall": {"naive": {"score": 0.5, "hit@5": 0.9, "errors": 0}}}
    assert compare({"overall": {"naive": {"score": 0.47, "hit@5": 0.9, "errors": 0}}}, base, 0.05) == []
    assert compare({"overall": {"naive": {"score": 0.40, "hit@5": 0.9, "errors": 0}}}, base, 0.05)
    assert compare({"overall": {}}, base, 0.05)


def test_golden_dataset_is_valid():
    rows = [json.loads(x) for x in (ROOT / "eval/datasets/golden.jsonl").read_text(encoding="utf-8").splitlines() if x]
    assert 60 <= len(rows) <= 100
    assert all(12 <= n <= 20 for n in Counter(r["type"] for r in rows).values())
    assert {r["origin"] for r in rows} == {"curated", "generated"}
    sections = {s.id for d in load_path(ROOT / "eval/datasets/corpus") for s in parse_sections(d)}
    missing = [(r["id"], g) for r in rows for g in r["gold_source_ids"] if g not in sections]
    assert not missing, missing
