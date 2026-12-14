"""Run every strategy (plus the router) on the golden dataset and write the strategy x type matrix.

    # offline pipeline check, no key, writes results/offline/
    python -m eval.run_eval --llm fake

    # real run with Groq (key from .env), lexical answer metric
    python -m eval.run_eval --llm groq

    # real run with DeepEval judges (many more LLM calls)
    python -m eval.run_eval --llm groq --judge deepeval
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from app.config import ALL_STRATEGIES, load_config
from app.engine import RagLab
from app.router.rules import QTYPES
from eval import metrics as M

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "datasets" / "golden.jsonl"
CORPUS = ROOT / "eval" / "datasets" / "corpus"
K = 5


def load_golden(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_lab(llm: str, config: str | None, store: str | None, embedder: str | None, router_mode: str,
              reingest: bool, data_dir: str | None = None, api_key: str | None = None) -> RagLab:
    overrides = {"tenant": "eval", "store": store, "embedder": embedder, "router_mode": router_mode}
    cfg = load_config(config, **overrides)
    if llm == "fake":
        cfg.llm.provider = "fake"
        cfg.retrieval.rerank = "lexical"
        if embedder is None:
            cfg.embedder = "hash"
    elif llm in ("groq", "openai", "azure_openai", "bedrock"):
        cfg.llm.provider = llm
    cfg.data_dir = data_dir or str(ROOT / "data" / f"eval-{llm}-{cfg.store}-{cfg.embedder}")
    lab = RagLab(cfg, api_key=api_key)
    if reingest or lab.idx.bm25.count(cfg.tenant) == 0:
        stats = lab.ingest_path(str(CORPUS), reset=True)
        print("ingested:", stats.to_dict())
    return lab


def section_ids(lab: RagLab, chunk_ids: list[str]) -> list[str]:
    chunks = lab.idx.bm25.get(chunk_ids)
    return M.dedupe([chunks[c].section_id for c in chunk_ids if c in chunks])


def evaluate_one(lab: RagLab, strategy: str, row: dict, scorer=None) -> dict:
    t0 = time.perf_counter()
    try:
        ans = lab.query(row["question"], strategy)
        error = None
    except Exception as e:  # keep going: a failing strategy should show up as a failure, not kill the run
        return {"id": row["id"], "strategy": strategy, "type": row["type"], "error": f"{type(e).__name__}: {e}",
                "latency_ms": int((time.perf_counter() - t0) * 1000)}
    ctx_ids = next((s.detail["ids"] for s in reversed(ans.trace) if s.kind == "context"), [])
    retrieved = section_ids(lab, ctx_ids)
    contexts = [c.text for c in lab.idx.bm25.get(ctx_ids).values()]
    gold = row["gold_source_ids"]
    route = next((s.detail for s in ans.trace if s.kind == "route"), None)
    rec = {
        "id": row["id"],
        "origin": row.get("origin"),
        "strategy": strategy,
        "type": row["type"],
        "question": row["question"],
        "expected": row["expected_answer"],
        "answer": ans.text,
        "routed_to": ans.strategy,
        "predicted_type": route["qtype"] if route else None,
        "retrieved_sections": retrieved[:10],
        "hit@5": M.hit_at_k(retrieved, gold, K),
        "recall@5": M.recall_at_k(retrieved, gold, K),
        "mrr": M.mrr(retrieved, gold),
        "correctness": M.lexical_correctness(ans.text, row["expected_answer"]),
        "faithfulness": M.lexical_faithfulness(ans.text, contexts),
        "idk": M.is_idk(ans.text),
        "prompt_tokens": ans.prompt_tokens,
        "completion_tokens": ans.completion_tokens,
        "cost_usd": lab.cost_usd(ans),
        "latency_ms": ans.latency_ms,
        "llm_calls": sum(1 for s in ans.trace if s.kind == "llm"),
        "error": error,
    }
    if scorer is not None:
        de = scorer.score(row["question"], ans.text, row["expected_answer"], contexts)
        rec.update({f"de_{k}": v for k, v in de.items()})
        if not math.isnan(de.get("correctness", float("nan"))):
            rec["correctness"] = de["correctness"]
        if not math.isnan(de.get("faithfulness", float("nan"))):
            rec["faithfulness"] = de["faithfulness"]
    return rec


METRIC_COLS = ["hit@5", "recall@5", "mrr", "correctness", "faithfulness", "idk_rate", "score",
               "prompt_tokens", "completion_tokens", "llm_calls", "cost_usd_per_q", "p50_ms", "p95_ms", "errors"]
DE_COLS = ["de_answer_relevancy", "de_contextual_precision", "de_contextual_recall"]


def aggregate(records: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["strategy"], r["type"])].append(r)
        groups[(r["strategy"], "all")].append(r)
    rows = []
    for (s, t), rs in sorted(groups.items()):
        ok = [r for r in rs if not r.get("error")]
        row = {"strategy": s, "type": t, "n": len(rs)}
        for m in ("hit@5", "recall@5", "mrr", "correctness", "faithfulness", "prompt_tokens", "completion_tokens", "llm_calls"):
            row[m] = M.mean([r[m] for r in ok]) if ok else 0.0
        for m in DE_COLS:
            vals = [r.get(m) for r in ok if r.get(m) is not None]
            if vals:
                row[m] = M.mean(vals)
        row["idk_rate"] = M.mean([1.0 if r["idk"] else 0.0 for r in ok]) if ok else 0.0
        # errors count as zero correctness so a crashing strategy cannot win
        row["score"] = sum(r["correctness"] for r in ok) / len(rs)
        row["cost_usd_per_q"] = M.mean([r["cost_usd"] for r in ok]) if ok else 0.0
        lat = [r["latency_ms"] for r in rs]
        row["p50_ms"], row["p95_ms"] = M.percentile(lat, 0.5), M.percentile(lat, 0.95)
        row["errors"] = len(rs) - len(ok)
        rows.append(row)
    return rows


def oracle_rows(matrix: list[dict], strategies: list[str]) -> tuple[list[dict], dict[str, str]]:
    best: dict[str, dict] = {}
    for r in matrix:
        if r["strategy"] not in strategies or r["type"] == "all":
            continue
        cur = best.get(r["type"])
        if cur is None or r["score"] > cur["score"] or (r["score"] == cur["score"] and r["cost_usd_per_q"] < cur["cost_usd_per_q"]):
            best[r["type"]] = r
    rows = [{**r, "strategy": "oracle", "picked": r["strategy"]} for r in best.values()]
    if rows:
        n = sum(r["n"] for r in rows)
        allrow = {"strategy": "oracle", "type": "all", "n": n, "picked": "per-type best"}
        for m in METRIC_COLS:
            allrow[m] = sum(r[m] * r["n"] for r in rows) / n if n else 0
        rows.append(allrow)
    return rows, {t: r["strategy"] for t, r in best.items()}


def fmt(v) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "n/a"
        return f"{v:.3f}" if abs(v) < 100 else f"{v:.0f}"
    return str(v)


def write_report(out: Path, matrix: list[dict], winners: dict[str, str], records: list[dict], meta: dict) -> None:
    by = {(r["strategy"], r["type"]): r for r in matrix}
    strategies = sorted({r["strategy"] for r in matrix}, key=lambda s: (s in ("auto", "oracle"), s))
    L = [f"# RAG Lab results ({meta['llm']})", ""]
    if meta["llm"] == "fake":
        L += ["> **Offline pipeline check.** These numbers come from the deterministic fake LLM and the hashing "
              "embedder. They test that the pipeline works; they say nothing about real answer quality. "
              "Do not quote them.", ""]
    L += [f"Run: {meta['started']} · {meta['questions']} questions · judge: {meta['judge']} · store: {meta['store']} "
          f"· embedder: {meta['embedder']} · router: {meta['router_mode']}", ""]
    L += ["## Score by strategy and question type", "",
          "Score = mean answer correctness (errors count as 0). Best per type in **bold**.", ""]
    types = [t for t in QTYPES if any((s, t) in by for s in strategies)]
    L.append("| strategy | " + " | ".join(types) + " | all | hit@5 | MRR | $/q | p50 ms | p95 ms |")
    L.append("|---" * (len(types) + 7) + "|")
    for s in strategies:
        cells = []
        for t in types:
            r = by.get((s, t))
            c = fmt(r["score"]) if r else "-"
            cells.append(f"**{c}**" if winners.get(t) == s else c)
        a = by.get((s, "all"), {})
        cells += [fmt(a.get("score", 0)), fmt(a.get("hit@5", 0)), fmt(a.get("mrr", 0)),
                  f"{a.get('cost_usd_per_q', 0):.5f}", fmt(a.get("p50_ms", 0)), fmt(a.get("p95_ms", 0))]
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L += ["", "## Winner per question type", "", "| type | best strategy | score | hit@5 | $/q |", "|---|---|---|---|---|"]
    for t in types:
        w = winners.get(t)
        if w:
            r = by[(w, t)]
            L.append(f"| {t} | {w} | {fmt(r['score'])} | {fmt(r['hit@5'])} | {r['cost_usd_per_q']:.5f} |")
    if ("auto", "all") in by:
        auto, hyb = by[("auto", "all")], by.get(("hybrid", "all"), {})
        orc = by.get(("oracle", "all"), {})
        L += ["", "## Router", "",
              "| setup | score | hit@5 | $/q | p95 ms |", "|---|---|---|---|---|",
              f"| router (auto, {meta['router_mode']}) | {fmt(auto['score'])} | {fmt(auto['hit@5'])} | {auto['cost_usd_per_q']:.5f} | {fmt(auto['p95_ms'])} |",
              f"| always hybrid | {fmt(hyb.get('score', 0))} | {fmt(hyb.get('hit@5', 0))} | {hyb.get('cost_usd_per_q', 0):.5f} | {fmt(hyb.get('p95_ms', 0))} |",
              f"| oracle (best per type) | {fmt(orc.get('score', 0))} | {fmt(orc.get('hit@5', 0))} | {orc.get('cost_usd_per_q', 0):.5f} | - |"]
        auto_recs = [r for r in records if r["strategy"] == "auto" and r.get("predicted_type")]
        if auto_recs:
            acc = sum(r["predicted_type"] == r["type"] for r in auto_recs) / len(auto_recs)
            L += ["", f"Router question-type accuracy: {acc:.1%} on {len(auto_recs)} questions."]
    L += ["", "## Dataset", "",
          f"{meta['questions']} questions: {meta['curated']} curated, {meta['generated']} generated from structured "
          "corpus data (see `eval/build_golden.py`).", ""]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None, api_key: str | None = None) -> dict:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="fake", choices=["fake", "groq", "openai", "azure_openai", "bedrock"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--store", default=None)
    ap.add_argument("--embedder", default=None)
    ap.add_argument("--strategies", default=",".join(ALL_STRATEGIES))
    ap.add_argument("--no-router", action="store_true")
    ap.add_argument("--router-mode", default="rules", choices=["rules", "classifier", "matrix"])
    ap.add_argument("--types", default=None, help="comma list of question types")
    ap.add_argument("--limit", type=int, default=None, help="max questions per type")
    ap.add_argument("--judge", default="lexical", choices=["lexical", "deepeval"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--reingest", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    out = Path(a.out or (ROOT / "results" / ("offline" if a.llm == "fake" else "")))
    out.mkdir(parents=True, exist_ok=True)
    lab = build_lab(a.llm, a.config, a.store, a.embedder, a.router_mode, a.reingest, api_key=api_key)
    golden = load_golden()
    if a.types:
        golden = [g for g in golden if g["type"] in a.types.split(",")]
    if a.limit:
        per: dict[str, int] = defaultdict(int)
        keep = []
        for g in golden:
            if per[g["type"]] < a.limit:
                keep.append(g)
                per[g["type"]] += 1
        golden = keep
    strategies = [s for s in a.strategies.split(",") if s in lab.strategies]
    runs = strategies + ([] if a.no_router else ["auto"])

    scorer = None
    if a.judge == "deepeval":
        from app.llm.client import make_llm

        scorer = M.DeepEvalScorer(M.make_deepeval_judge(make_llm(lab.cfg.llm, api_key)))

    workers = a.workers or (8 if a.llm == "fake" else 2)
    jobs = [(s, g) for s in runs for g in golden]
    print(f"{len(jobs)} runs: {len(runs)} strategies x {len(golden)} questions, {workers} workers")
    started = datetime.now(UTC).isoformat(timespec="seconds")
    records: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, rec in enumerate(ex.map(lambda j: evaluate_one(lab, j[0], j[1], scorer), jobs), 1):
            records.append(rec)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}")

    matrix = aggregate(records)
    orows, winners = oracle_rows(matrix, strategies)
    matrix += orows
    cols = ["strategy", "type", "n"] + METRIC_COLS + [c for c in DE_COLS if any(c in r for r in matrix)] + ["picked"]
    with open(out / "matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in matrix:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")
    meta = {"llm": a.llm, "judge": a.judge, "store": lab.cfg.store, "embedder": lab.cfg.embedder,
            "router_mode": a.router_mode, "started": started, "questions": len(golden),
            "curated": sum(g.get("origin") == "curated" for g in golden),
            "generated": sum(g.get("origin") == "generated" for g in golden)}
    write_report(out, matrix, winners, records, meta)
    summary = {"meta": meta, "winners": winners,
               "overall": {r["strategy"]: {m: r[m] for m in ("score", "hit@5", "mrr", "faithfulness", "cost_usd_per_q", "errors")}
                           for r in matrix if r["type"] == "all"}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out / 'matrix.csv'} and {out / 'report.md'}")
    print("winners:", winners)
    return summary


if __name__ == "__main__":
    main()
