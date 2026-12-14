import pytest

from app.config import ALL_STRATEGIES


@pytest.mark.parametrize("name", ALL_STRATEGIES)
def test_every_strategy_answers_with_trace_and_tokens(lab, name):
    a = lab.query("What is the nightly hotel cap in Lisbon?", name)
    assert a.strategy == name
    assert a.text
    assert a.prompt_tokens > 0 and a.latency_ms >= 0
    assert any(s.kind == "context" for s in a.trace)
    assert any(s.kind == "retrieve" for s in a.trace)


@pytest.mark.parametrize("name", ["naive", "hybrid", "advanced", "corrective", "modular", "agentic"])
def test_retrieval_strategies_find_the_gold_section(lab, name):
    a = lab.query("What is the nightly hotel cap in Lisbon?", name)
    assert "travel-expense-policy#2-3-hotels" in [c.section_id for c in a.citations[:5]]


def test_graph_rag_uses_graph_for_multi_hop(lab):
    a = lab.query("Who leads the team that owns the Forecast Engine?", "graph_rag")
    g = [s for s in a.trace if s.kind == "graph"]
    assert g and g[0].detail["seeds"]
    assert "teams#insights-team" in [c.section_id for c in a.citations]


def test_vectorless_navigates_tree(lab):
    a = lab.query("Which law governs the Master Services Agreement?", "vectorless")
    nav = [s for s in a.trace if s.kind == "navigate"]
    assert nav and nav[0].detail["path"]


def test_auto_routes(lab):
    a = lab.query("How many P1 tickets were opened in total?", "auto")
    route = [s for s in a.trace if s.kind == "route"][0].detail
    assert route["qtype"] == "aggregate"
    assert a.strategy == f"auto:{route['strategy']}"


def test_unknown_strategy(lab):
    with pytest.raises(KeyError):
        lab.query("x", "nope")


def test_compare_runs_all(lab):
    res = lab.compare("What is the per diem for international travel?", ["naive", "hybrid"])
    assert set(res) == {"naive", "hybrid"}


def test_cost_estimate_uses_prices(lab):
    from app.models import Answer, Step

    lab.cfg.llm.prices["m"] = (1.0, 2.0)
    a = Answer("x", trace=[Step("llm", {"model": "m", "prompt_tokens": 1_000_000, "completion_tokens": 500_000})])
    assert lab.cost_usd(a) == pytest.approx(2.0)
