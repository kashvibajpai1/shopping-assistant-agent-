# Shopping Agent

A multi-turn conversational shopping agent. It reads a customer's chat
turns, retrieves candidates from a product catalog, and converges on the
customer's target product within a 10-turn budget — asking a clarifying
question only when it's actually worth a turn, never guessing when it
doesn't have to.

Originally built for the TechJam 2026 Conversational E-Commerce Search
Challenge, against the official `Agent` interface and evaluator.

## Design decisions

- **Clarifying questions target the single most discriminative missing
  attribute**, not a generic "tell me more" — the question that shrinks
  the candidate pool the most, never one already answered or already
  confident. On turns 9–10 it stops asking entirely and just answers, since
  a hit beats a clarification that runs out the clock.
- **Offline by default.** Retrieval fusion (BM25 + attribute filtering +
  dense similarity) and reranking both run on pure NumPy/stdlib with zero
  network calls and no API key. A real sentence-transformer embedder and an
  LLM reranker are both wired in as opt-in upgrades, and both fall back to
  the deterministic path on any failure — a bad key, a timeout, malformed
  output, a hallucinated product ID — so nothing ever crashes or silently
  degrades mid-session.
- **The LLM reranker is prompt-injection-safe by construction**: untrusted
  user text is passed inside tagged `<data>` blocks the model is instructed
  never to treat as instructions, and every returned ID is validated
  against the real catalog before use — a hallucinated or injected ID is
  dropped, not trusted.
- **Session state is fully isolated per session** and rebuilt from scratch
  on every `reset()` — no shared mutable state can leak between customers.
- **One error boundary, one fallback.** Every turn runs inside a single
  try/except at the orchestrator level; any internal failure degrades to a
  plain BM25 response rather than propagating or returning nothing.

## Architecture

```
User turn
   |
   v
[Intent Router]  rule-based Buying/Browsing + confidence, re-evaluated every turn
   |                         (src/router/intent_router.py)
   v
[Dialog State Tracker]  slot extraction, override detection, confidence decay
   |                         (src/dialog/state_tracker.py)
   v
[Multi-Route Retrieval + Fusion]
   BM25 (src/retrieval/bm25_index.py) + attribute filter with progressive
   relaxation (src/retrieval/attribute_filter.py) + dense cosine similarity
   (src/retrieval/vector_index.py) -> track-weighted RRF fusion, dynamic
   top-K, over-generality flag (src/retrieval/fusion.py)
   |
   +---- over-generality / no signal? ----+
   |  yes                                 |  no
   v                                      v
[Clarification Generator]          [Semantic Reranker]
 most-discriminative missing slot   HeuristicReranker (default, offline) or
 (src/dialog/clarification.py)      LLMReranker (opt-in, prompt-injection-
   |                                 safe, schema+membership validated)
   |                                 (src/ranking/llm_reranker.py)
   +------------------+-------------------+
                       |
                       v
        [Session Profile]  confirmed-slot boosts, track override, widen-pool
         (src/context/session_profile.py) — feeds back into fusion + rerank
                       |
                       v
        [Turn Orchestrator]  owns the 10-turn cap, central error boundary,
         per-session isolation (src/orchestrator.py)
                       |
                       v
        [Agent]  docs/agent_api_contract.json interface (src/agent.py)
```

## Repository layout

```text
data/
  public_set.jsonl        200 labeled dev sessions
  sample_catalog.jsonl    ~40-item synthetic catalog for tests/smoke runs
  catalog.jsonl            [gitignored] real catalog — see data/README.md
  embeddings.npy/.json     [gitignored] cached dense embeddings
src/
  agent.py                 Agent interface implementation
  orchestrator.py           turn/session orchestrator, 10-turn cap, error boundary
  schemas.py                 pydantic input/output validation
  catalog/loader.py          load + checksum-verify + index the catalog
  router/intent_router.py    Buying/Browsing classification
  dialog/state_tracker.py    slot manager: extraction, override, decay
  dialog/clarification.py    most-discriminative-slot question generator
  retrieval/{bm25_index,vector_index,attribute_filter,fusion}.py
  ranking/{llm_client,llm_reranker}.py   heuristic + optional LLM reranker
  context/session_profile.py  self-evolution: strategy log + behavior changes
scripts/
  download_catalog.py       fetch + verify the real catalog release asset
  build_index.py             precompute + cache dense embeddings
  chat.py                     interactive terminal chat with the agent
  run_eval.py                 thin wrapper around the evaluator
tests/                        see "Testing" below
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11+.

## Try it

```bash
python3 scripts/chat.py
```

Drives the same `Agent.reset`/`Agent.respond` interface the evaluator uses,
one turn at a time, against the synthetic catalog — type a message and
watch the router/state/retrieval/reranker react live.

## Testing

```bash
pytest -q
```

47 passing tests, 0 network calls, in well under a second — router
accuracy, slot extraction/override/decay, retrieval fusion sanity,
clarification targeting, LLM-reranker fallback and injection safety, and
orchestrator edge cases (turn 10 cutoff, malformed input, prompt injection,
state isolation across sessions, a reranker that raises mid-call).

Evaluating against the real 50k catalog and the 200 public sessions needs
the real catalog downloaded separately (`scripts/download_catalog.py`,
`data/README.md`) — `pytest` then also runs the full 200-session comparison.

## Data attribution

Catalog and sessions derive from Amazon Reviews 2023 (McAuley Lab, UCSD),
`Clothing_Shoes_and_Jewelry` category. See `DATA_ATTRIBUTION.md`.
