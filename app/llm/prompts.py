"""All prompts in one place. Section markers (QUESTION:, CONTEXT:, ...) are stable so the fake LLM can parse them."""

from __future__ import annotations

from app.models import Hit

ANSWER_SYS = (
    "You answer questions using only the numbered context passages. Cite the passages you used as [id]. "
    "If the context does not contain the answer, say \"I don't know\" and nothing else. Be concise."
)


def format_context(hits: list[Hit], max_chars: int = 1400) -> str:
    return "\n\n".join(f"[{h.chunk_id}] {h.text[:max_chars]}" for h in hits)


def answer(question: str, hits: list[Hit]) -> tuple[str, str]:
    return ANSWER_SYS, f"QUESTION:\n{question}\n\nCONTEXT:\n{format_context(hits)}\n\nANSWER:"


def answer_no_context(question: str) -> tuple[str, str]:
    return (
        "Answer from general knowledge in one or two sentences. If it depends on private company data, "
        "say \"I don't know\".",
        f"QUESTION:\n{question}\n\nANSWER:",
    )


def rewrite(question: str) -> tuple[str, str]:
    return (
        "Rewrite the user question into a precise, self-contained search query. Expand abbreviations and add "
        "likely key terms. Return only the query.",
        f"QUESTION:\n{question}",
    )


def hyde(question: str) -> tuple[str, str]:
    return (
        "Write a short passage (3 sentences) that would plausibly answer the question, as it might appear in "
        "company documentation. Return only the passage.",
        f"QUESTION:\n{question}",
    )


def multi_query(question: str, n: int) -> tuple[str, str]:
    return (
        f'Generate {n} different search queries that together cover the question. Return JSON: {{"queries": [..]}}',
        f"QUESTION:\n{question}",
    )


def grade(question: str, passage: str) -> tuple[str, str]:
    return (
        'Decide if the passage contains information that helps answer the question. Return JSON: {"relevant": true|false}',
        f"QUESTION:\n{question}\n\nPASSAGE:\n{passage[:1500]}",
    )


def retrieve_decision(question: str) -> tuple[str, str]:
    return (
        "Decide whether answering needs lookup in the company's private documents. Anything about the company, its "
        'policies, products, teams, customers or tickets needs retrieval. Return JSON: {"retrieve": true|false}',
        f"QUESTION:\n{question}",
    )


def critique(question: str, hits: list[Hit], draft: str) -> tuple[str, str]:
    return (
        "Check the draft answer against the context. supported: every claim is backed by the context. "
        'useful: it answers the question. Return JSON: {"supported": true|false, "useful": 1-5, "reason": "..."}',
        f"QUESTION:\n{question}\n\nCONTEXT:\n{format_context(hits)}\n\nDRAFT:\n{draft}",
    )


def extract_entities(text: str) -> tuple[str, str]:
    return (
        "Extract named entities (people, teams, products, services, customers, documents, policies) and the "
        "relations between them. Use the exact surface names. Return JSON: "
        '{"entities": [{"name": "...", "type": "..."}], "relations": [{"source": "...", "target": "...", "relation": "..."}]}',
        f"TEXT:\n{text}",
    )


def question_entities(question: str) -> tuple[str, str]:
    return (
        'List the named entities mentioned in the question. Return JSON: {"entities": ["..."]}',
        f"QUESTION:\n{question}",
    )


def summarize(title: str, text: str) -> tuple[str, str]:
    return (
        "Summarise this document section in at most two sentences, naming the specific topics it covers.",
        f"TITLE:\n{title}\n\nTEXT:\n{text[:4000]}",
    )


def navigate(question: str, options: list[tuple[str, str]], beam: int) -> tuple[str, str]:
    lines = "\n".join(f"{i}. {t} :: {s}" for i, (t, s) in enumerate(options, 1))
    return (
        f"You navigate a document's table of contents. Pick up to {beam} options most likely to contain the "
        'answer. Return JSON: {"choices": [numbers]}',
        f"QUESTION:\n{question}\n\nOPTIONS:\n{lines}",
    )


def classify(question: str) -> tuple[str, str]:
    return (
        "Classify the question type. factoid: one fact. multi_hop: needs linking facts about several entities. "
        "long_doc: about a clause or section of a long policy or contract. aggregate: counting, listing or "
        "totalling over many records. ambiguous: vague or underspecified. "
        'Return JSON: {"type": "factoid|multi_hop|long_doc|aggregate|ambiguous"}',
        f"QUESTION:\n{question}",
    )


def agent_step(question: str, tools: list[str], observations: list[str], step: int, max_steps: int) -> tuple[str, str]:
    obs = "\n".join(f"- {o}" for o in observations) or "(none yet)"
    return (
        "You are a research agent answering from a company knowledge base. Tools: "
        + ", ".join(tools)
        + '. Each step return JSON {"action": "<tool>|finish", "query": "..."}. Use different tools when one '
        "returns weak results; finish when the observations contain the answer.",
        f"QUESTION:\n{question}\n\nSTEP: {step}/{max_steps}\n\nOBSERVATIONS:\n{obs}",
    )
