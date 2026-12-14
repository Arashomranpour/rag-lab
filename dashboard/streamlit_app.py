"""RAG Lab dashboard: compare strategies side by side, ask with the router, and read the eval matrix.

    RAGLAB_API_URL=http://localhost:8000 streamlit run dashboard/streamlit_app.py
"""

from __future__ import annotations

import os

import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("RAGLAB_API_URL", "http://localhost:8000").rstrip("/")
STRATEGIES = ["naive", "advanced", "hybrid", "corrective", "self_rag", "graph_rag", "vectorless", "agentic", "modular"]
EXAMPLES = [
    "Who leads the team that owns the Forecast Engine?",
    "What service credit applies if monthly uptime is 98.5 percent?",
    "How many P1 tickets were opened in total?",
    "too many requests error",
    "What is the nightly hotel cap in Lisbon?",
]

st.set_page_config(page_title="RAG Lab", layout="wide")
st.title("RAG Lab")
st.caption("Which RAG fits this data, and what does it cost? Nine strategies, one golden dataset, one router.")

with st.sidebar:
    st.subheader("Keys")
    llm_key = st.text_input("Your Groq API key", type="password",
                            help="Sent with each request only, never stored. Get one at console.groq.com.")
    offline = st.toggle("Offline model (no key)", value=not llm_key,
                        help="A deterministic rule-based stand-in for the LLM. Shows the mechanics, not real quality.")
    api_key = st.text_input("RAG Lab API key (optional)", type="password",
                            help="Needed only for your own tenant. Without it you query the read-only demo corpus.")
    st.divider()
    try:
        s = httpx.get(f"{API}/v1/stats", headers={"X-API-Key": api_key} if api_key else {}, timeout=10).json()
        st.caption(f"tenant **{s.get('tenant')}** · {s.get('chunks')} chunks · {s.get('graph_nodes')} graph nodes · "
                   f"store {s.get('store')} · embedder {s.get('embedder')}")
    except Exception as e:  # API down: show it rather than crash the page
        st.warning(f"API not reachable at {API}: {e}")


def headers() -> dict:
    h = {}
    if api_key:
        h["X-API-Key"] = api_key
    if offline:
        h["X-Offline"] = "1"
    elif llm_key:
        h["X-LLM-Key"] = llm_key
    return h


def post(path: str, body: dict, timeout: float = 180) -> dict | None:
    if not offline and not llm_key:
        st.info("Add your Groq key in the sidebar, or switch on the offline model.")
        return None
    r = httpx.post(f"{API}{path}", json=body, headers=headers(), timeout=timeout)
    if r.status_code >= 400:
        st.error(f"{r.status_code}: {r.text[:500]}")
        return None
    return r.json()


def show_answer(a: dict, show_trace: bool = True) -> None:
    st.markdown(a["text"])
    st.caption(f"{a['strategy']} · {a['latency_ms']} ms · {a['prompt_tokens']}+{a['completion_tokens']} tokens · "
               f"${a['cost_usd']:.5f} · {a['llm']}")
    if a["citations"]:
        with st.expander(f"{len(a['citations'])} citations"):
            for c in a["citations"]:
                st.markdown(f"`{c['section_id']}`  \n{c['snippet']}")
    if show_trace:
        with st.expander(f"trace ({len(a['trace'])} steps)"):
            for s in a["trace"]:
                st.code(f"{s['kind']}: {s['detail']}", language=None)


tab_compare, tab_ask, tab_matrix = st.tabs(["Compare", "Ask (router)", "Eval matrix"])

with tab_compare:
    q = st.selectbox("Example question", EXAMPLES, index=0)
    q = st.text_input("Question", value=q, key="cq")
    picked = st.multiselect("Strategies", STRATEGIES, default=["naive", "hybrid", "graph_rag", "vectorless"])
    if st.button("Run side by side", type="primary") and q and picked:
        with st.spinner(f"Running {len(picked)} strategies"):
            res = post("/v1/compare", {"question": q, "strategies": picked}, timeout=300)
        if res:
            ans = res["answers"]
            st.dataframe(pd.DataFrame([{"strategy": n, "latency_ms": a["latency_ms"],
                                        "tokens": a["prompt_tokens"] + a["completion_tokens"],
                                        "cost_usd": a["cost_usd"], "citations": len(a["citations"])}
                                       for n, a in ans.items()]), hide_index=True, use_container_width=True)
            cols = st.columns(min(3, len(ans)))
            for i, (n, a) in enumerate(ans.items()):
                with cols[i % len(cols)]:
                    st.subheader(n)
                    show_answer(a)

with tab_ask:
    q2 = st.text_input("Question", value=EXAMPLES[2], key="aq")
    strat = st.selectbox("Strategy", ["auto"] + STRATEGIES)
    if st.button("Ask") and q2:
        with st.spinner("Thinking"):
            a = post("/v1/query", {"question": q2, "strategy": strat})
        if a:
            route = next((s["detail"] for s in a["trace"] if s["kind"] == "route"), None)
            if route:
                st.info(f"Router classified this as **{route['qtype']}** and picked **{route['strategy']}**.")
            show_answer(a)

with tab_matrix:
    kind = st.radio("Results", ["real", "offline"], horizontal=True,
                    help="real: Groq run committed in results/. offline: fake-LLM pipeline check, not quality.")
    try:
        m = httpx.get(f"{API}/v1/eval/matrix", params={"kind": kind}, timeout=20).json()
    except Exception as e:
        m = {"matrix": [], "report": None}
        st.warning(str(e))
    if not m["matrix"]:
        st.info("No matrix committed for this kind yet. Run `python -m eval.run_eval --llm groq`.")
    else:
        df = pd.DataFrame(m["matrix"])
        for c in df.columns:
            if c not in ("strategy", "type", "picked"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
        pivot = df[df["type"] != "all"].pivot(index="strategy", columns="type", values="score")
        st.subheader("Score: strategy x question type")
        st.dataframe(pivot.style.highlight_max(axis=0, color="#c7e9c0").format("{:.3f}"), use_container_width=True)
        st.subheader("Overall")
        overall = df[df["type"] == "all"].set_index("strategy")[
            ["score", "hit@5", "mrr", "faithfulness", "cost_usd_per_q", "p50_ms", "p95_ms", "llm_calls"]]
        st.dataframe(overall.sort_values("score", ascending=False), use_container_width=True)
        if m.get("report"):
            with st.expander("Full report"):
                st.markdown(m["report"])
