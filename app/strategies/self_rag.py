"""Self-RAG, prompt-based approximation. It does NOT use the trained reflection-token model from the paper:
each reflection step (retrieve?, relevant?, supported?, useful?) is a separate prompted LLM call."""

from __future__ import annotations

import time

from app.llm import prompts


class SelfRAG:
    name = "self_rag"

    def run(self, question, ctx):
        t0 = time.perf_counter()
        sys, user = prompts.retrieve_decision(question)
        if ctx.complete_json(sys, user, "retrieve_decision", {"retrieve": True}).get("retrieve") is False:
            ctx.log("reflect", retrieve=False)
            sys, user = prompts.answer_no_context(question)
            return ctx.finish(self.name, ctx.complete(sys, user, task="answer").strip(), [], t0)

        hits = ctx.search("hybrid", question, ctx.cfg.retrieval.k + 2)
        relevant = []
        for h in hits:  # ISREL
            sys, user = prompts.grade(question, h.text)
            if ctx.complete_json(sys, user, "grade", {}).get("relevant") is True:
                relevant.append(h)
        ctx.log("reflect", isrel=[h.chunk_id for h in relevant])
        if not relevant:
            return ctx.finish(self.name, "I don't know. The documents do not contain enough evidence.", hits, t0)

        relevant = relevant[: ctx.cfg.retrieval.k]
        draft = ctx.generate(question, relevant)
        sys, user = prompts.critique(question, relevant, draft)  # ISSUP + ISUSE
        crit = ctx.complete_json(sys, user, "critique", {})
        ctx.log("reflect", issup=crit.get("supported"), isuse=crit.get("useful"))
        if crit.get("supported") is False:
            # one retry with each passage on its own: keep the best supported single-passage answer
            for h in relevant[:2]:
                alt = ctx.generate(question, [h])
                sys, user = prompts.critique(question, [h], alt)
                if ctx.complete_json(sys, user, "critique", {}).get("supported") is True:
                    ctx.log("reflect", regenerated_from=h.chunk_id)
                    return ctx.finish(self.name, alt, relevant, t0)
            return ctx.finish(self.name, "I don't know. " + draft if "know" not in draft.lower() else draft, relevant, t0)
        return ctx.finish(self.name, draft, relevant, t0)
