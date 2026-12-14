"""Build eval/datasets/golden.jsonl = curated questions + template-generated questions.

Generated questions are computed from the structured parts of the corpus (tickets.csv, teams.md, products.md),
so their answers and gold ids are exact by construction. Curated questions are in golden_curated.jsonl.
Every row has an `origin` field: "curated" or "generated".

    python -m eval.build_golden
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent / "datasets"
CORPUS = ROOT / "corpus"


def _tickets() -> list[dict]:
    with open(CORPUS / "support" / "tickets.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _tid(t: dict) -> str:
    return f"tickets#{t['ticket_id'].lower()}"


def _org() -> tuple[dict, dict]:
    """team -> {lead, owns[], reports_to}; product -> owning team. Parsed from teams.md."""
    text = (CORPUS / "org" / "teams.md").read_text(encoding="utf-8")
    teams = {}
    for block in re.split(r"\n## ", text)[1:]:
        name = block.splitlines()[0].strip()
        lead = re.search(r"is led by ([A-Z][\w ]+?)\.", block).group(1)
        owns_raw = re.search(r"owns (.+?)\.", block).group(1)
        owns = [re.sub(r"^the ", "", p.strip()) for p in re.split(r",| and ", owns_raw) if p.strip()]
        reports = re.search(r"reports to the [\w ]+?, ([A-Z][\w ]+?)\.", block).group(1)
        teams[name] = {"lead": lead, "owns": owns, "reports_to": reports, "slug": name.lower().replace(" ", "-")}
    owner = {p: t for t, d in teams.items() for p in d["owns"]}
    return teams, owner


def generate() -> list[dict]:
    out: list[dict] = []
    tickets = _tickets()

    # factoid: single ticket lookups
    for i, t in enumerate(tickets[1::4][:8]):
        if i % 2 == 0:
            q, a = f"What was the resolution of ticket {t['ticket_id']}?", t["resolution"]
        else:
            q, a = f"Which customer opened ticket {t['ticket_id']}?", t["customer"]
        out.append({"question": q, "type": "factoid", "expected_answer": a, "gold_source_ids": [_tid(t)]})

    # multi_hop: product -> owning team -> lead / manager
    teams, owner = _org()
    products = [p for p in owner if p != "support process"]
    for i, p in enumerate(products[:8]):
        team = teams[owner[p]]
        # curated set already asks who leads the Forecast Engine team, so ask the other hop here
        if i % 3 == 2 or p == "Forecast Engine":
            q, a = f"Who does the team that owns {p} report to?", f"{team['reports_to']} ({owner[p]})."
        else:
            q, a = f"Who leads the team that owns {p}?", f"{team['lead']}, who leads the {owner[p]}."
        out.append({"question": q, "type": "multi_hop", "expected_answer": a,
                    "gold_source_ids": [f"teams#{team['slug']}"]})

    # aggregate: counts and lists over tickets
    def agg(q, rows, answer):
        out.append({"question": q, "type": "aggregate", "expected_answer": answer,
                    "gold_source_ids": [_tid(r) for r in rows]})

    p1 = [t for t in tickets if t["priority"] == "P1"]
    agg("How many P1 tickets were opened in total?", p1, f"{len(p1)} P1 tickets: " + ", ".join(t["ticket_id"] for t in p1) + ".")
    open_ = [t for t in tickets if t["status"] == "open"]
    agg("How many tickets are still open?", open_, f"{len(open_)} open tickets: " + ", ".join(t["ticket_id"] for t in open_) + ".")
    for prod in ("Connector Hub", "Ingest Gateway", "Helio Dashboards"):
        rows = [t for t in tickets if t["product"] == prod]
        agg(f"How many support tickets were opened about {prod}?", rows, f"{len(rows)} tickets.")
    sso = [t for t in tickets if t["category"] == "sso"]
    agg("Which customers opened single sign-on tickets?", sso, " and ".join(sorted({t["customer"] for t in sso})) + ".")
    april = [t for t in tickets if t["opened"].startswith("2026-04")]
    agg("How many tickets were opened in April 2026?", april, f"{len(april)} tickets.")
    outages = [t for t in tickets if t["category"] == "outage"]
    agg("Which products had outage tickets?", outages, ", ".join(sorted({t["product"] for t in outages})) + ".")
    dq = [t for t in tickets if t["category"] == "data-quality"]
    agg("How many data-quality tickets were opened?", dq, f"{len(dq)} tickets.")
    arc = [t for t in tickets if t["customer"] == "Arcadia Freight"]
    agg("How many tickets did Arcadia Freight open?", arc, f"{len(arc)} tickets.")
    return out


def main() -> None:
    curated = [json.loads(ln) for ln in (ROOT / "golden_curated.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    gen = generate()
    for i, g in enumerate(gen, 1):
        g["id"] = f"g{i:03d}"
        g["origin"] = "generated"
    rows = curated + gen
    with open(ROOT / "golden.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("id", "question", "type", "expected_answer", "gold_source_ids", "origin")}) + "\n")
    print(f"{len(rows)} questions ({len(curated)} curated, {len(gen)} generated)")
    print(dict(Counter(r["type"] for r in rows)))


if __name__ == "__main__":
    main()
