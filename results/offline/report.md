# RAG Lab results (fake)

> **Offline pipeline check.** These numbers come from the deterministic fake LLM and the hashing embedder. They test that the pipeline works; they say nothing about real answer quality. Do not quote them.

Run: 2026-12-14T22:55:58+00:00 · 80 questions · judge: lexical · store: faiss · embedder: hash · router: rules

## Score by strategy and question type

Score = mean answer correctness (errors count as 0). Best per type in **bold**.

| strategy | factoid | multi_hop | long_doc | aggregate | ambiguous | all | hit@5 | MRR | $/q | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| advanced | **0.335** | 0.536 | 0.559 | 0.429 | 0.301 | 0.432 | 0.912 | 0.865 | 0.00000 | 18.000 | 32.000 |
| agentic | 0.324 | 0.546 | 0.559 | **0.459** | **0.333** | 0.444 | 0.938 | 0.904 | 0.00000 | 47.000 | 97.050 |
| corrective | 0.267 | 0.484 | **0.579** | 0.404 | 0.120 | 0.371 | 0.825 | 0.699 | 0.00000 | 9.000 | 29.000 |
| graph_rag | 0.267 | 0.483 | 0.563 | 0.244 | 0.255 | 0.362 | 0.875 | 0.593 | 0.00000 | 11.500 | 34.050 |
| hybrid | 0.267 | 0.536 | 0.559 | 0.351 | 0.279 | 0.398 | 0.950 | 0.841 | 0.00000 | 10.000 | 23.100 |
| modular | 0.324 | **0.567** | 0.559 | 0.431 | 0.277 | 0.432 | 0.938 | 0.888 | 0.00000 | 30.000 | 44.000 |
| naive | 0.279 | 0.506 | 0.579 | 0.316 | 0.301 | 0.396 | 0.912 | 0.634 | 0.00000 | 5.000 | 17.000 |
| self_rag | 0.267 | 0.524 | 0.563 | 0.432 | 0.120 | 0.381 | 0.925 | 0.852 | 0.00000 | 15.000 | 23.050 |
| vectorless | 0.291 | 0.471 | 0.231 | 0.165 | 0.031 | 0.238 | 0.400 | 0.138 | 0.00000 | 8.000 | 22.000 |
| auto | 0.278 | 0.483 | 0.399 | 0.459 | 0.301 | 0.384 | 0.838 | 0.688 | 0.00000 | 19.000 | 48.050 |
| oracle | 0.335 | 0.567 | 0.579 | 0.459 | 0.333 | 0.455 | 0.925 | 0.868 | 0.00000 | 29.500 | 53.350 |

## Winner per question type

| type | best strategy | score | hit@5 | $/q |
|---|---|---|---|---|
| factoid | advanced | 0.335 | 0.938 | 0.00000 |
| multi_hop | modular | 0.567 | 1.000 | 0.00000 |
| long_doc | corrective | 0.579 | 1.000 | 0.00000 |
| aggregate | agentic | 0.459 | 0.938 | 0.00000 |
| ambiguous | agentic | 0.333 | 0.750 | 0.00000 |

## Router

| setup | score | hit@5 | $/q | p95 ms |
|---|---|---|---|---|
| router (auto, rules) | 0.384 | 0.838 | 0.00000 | 48.050 |
| always hybrid | 0.398 | 0.950 | 0.00000 | 23.100 |
| oracle (best per type) | 0.455 | 0.925 | 0.00000 | - |

Router question-type accuracy: 77.5% on 80 questions.

## Dataset

80 questions: 54 curated, 26 generated from structured corpus data (see `eval/build_golden.py`).

