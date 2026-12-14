"""Version 1 router part 1: keyword rules for question type."""

from __future__ import annotations

import re

from app.textutil import content_tokens

QTYPES = ["factoid", "multi_hop", "long_doc", "aggregate", "ambiguous"]

_AGG = re.compile(r"\b(how many|count|number of|list (all|every|the)|which (tickets|customers|products|teams)|total|"
                  r"all (the )?(tickets|products|teams|customers)|across|in total|sum of|average)\b", re.I)
_MULTI = re.compile(r"\b(manager of|lead of|owner of|owns the|team that|who (leads|manages|owns) the|"
                    r"depends on|which team .* (uses|owns)|reports to|the (product|service|team) (that|which)|"
                    r"of the team|both|and also)\b", re.I)
_LONG = re.compile(r"\b(policy|clause|section|agreement|contract|msa|sla|terminat|liabilit|indemnif|"
                   r"reimburs|per diem|notice period|governing law|confidential|warrant|allowance|eligib)\w*", re.I)
_VAGUE = re.compile(r"^(what about|and |how about|is it|does it|can i|it |that |this )|\b(stuff|thing|things|"
                    r"something|issue|problem|broken|not working|help)\b", re.I)


def classify_rules(question: str) -> str:
    q = question.strip()
    if _AGG.search(q):
        return "aggregate"
    if _MULTI.search(q):
        return "multi_hop"
    if _LONG.search(q):
        return "long_doc"
    if len(content_tokens(q)) <= 3 or _VAGUE.search(q):
        return "ambiguous"
    return "factoid"


# v1 default: a sensible prior per type, replaced by the matrix in v2
DEFAULT_ROUTES = {
    "factoid": "hybrid",
    "multi_hop": "graph_rag",
    "long_doc": "vectorless",
    "aggregate": "agentic",
    "ambiguous": "advanced",
}
