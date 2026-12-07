# Strata

**Multi-Tier Semantic LLM Gateway & Fault-Tolerant Proxy**

## What does Strata do?

Strata sits between your application and a large language model (LLM). Instead of paying
for the model to answer the same question repeatedly, Strata checks whether it already
has a reusable answer. This can reduce API costs and response times for repeated requests.

- **Reuse identical requests:** L1 Redis caching returns previously stored responses.
  Chat requests are identified by the complete payload, including the model, conversation,
  tools, and generation options.
- **Recognize similar questions:** for eligible single-turn text requests, L2 vector search
  can reuse a fresh answer to a semantically similar question. For example, "What is the
  capital of France?" and "France's capital city?" may share a cached answer.
- **Protect conversational context:** multi-message conversations and requests with tools
  skip semantic caching. Only an identical full request can reuse an L1 response, preventing
  follow-up questions from accidentally receiving an answer from a different conversation.
- **Call the model when needed:** cache misses go to the configured provider. Concurrent
  identical misses are coalesced, while retries and a circuit breaker help handle provider
  failures. An optional fallback router switches to a local Ollama model or mock provider
  when the primary circuit is open or retries exhaust on HTTP 429/5xx.
- **Work with existing clients:** `/v1/chat/completions` supports JSON and SSE streaming
  OpenAI-compatible requests, while `/api/query` provides the simple query API.
- **Show the results:** the built-in `/dashboard` displays cache hits, latency, and estimated
  cost savings; `/metrics` exposes Prometheus metrics.

Use Strata for applications with repeated questions, chat integrations, and tool-bearing
agent requests where you want caching without treating conversational follow-ups as
independent questions. It forwards tool definitions and tool-call responses through an
OpenAI-compatible provider; it does not execute tools itself. The default mock provider
lets you explore the gateway without an LLM API key, but Redis is still required.

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?style=for-the-badge&logo=qdrant&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)
![Anthropic](https://img.shields.io/badge/Anthropic-191919?style=for-the-badge&logo=anthropic&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?style=for-the-badge&logo=prometheus&logoColor=white)

A tiered caching layer that sits in front of an LLM and avoids redundant calls by detecting
semantically similar prior questions, not just identical ones.

## OpenAI-compatible chat gateway

`POST /v1/chat/completions` accepts OpenAI chat requests, with JSON responses by default:

```json
{
  "model": "gpt-4o-mini",
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "stream": false
}
```

Responses use the OpenAI `chat.completion` shape, including `id`, `created`, `model`,
`choices` (assistant messages and finish reasons), and `usage`. With `LLM_PROVIDER=openai`,
the requested model, full message history, tools, and other options are forwarded unchanged
to the configured OpenAI-compatible upstream. Configure `OPENAI_BASE_URL` for another gateway.
The default mock provider returns simulated responses, not real tool execution.

**Multi-Turn Agentic Bypass:** requests with more than one message or a supplied `tools`
field (including an empty list) use only L1 exact-hash caching. On a miss they go directly
through coalescing and the resilient LLM call, with no embedding, L2 lookup, or L2 write.
L1 keys hash the complete request, including ordered messages, roles, model, tools, and
generation options; chat and legacy query caches are isolated. Single text user messages
may use L2, but only entries with the same model and options can match.

`/api/query` and `/dashboard` retain their existing behavior and response contracts.
Set `stream: true` for OpenAI-compatible SSE events instead. The Anthropic adapter supports
text system/user/assistant chat plus `max_tokens`, `temperature`, `top_p`,
and `stop`; unsupported options or tools return HTTP 400 rather than being silently dropped.

Run regression tests with `python -m pytest tests` after installing `.[dev]`.

## RAG collections

Upload pre-chunked text through `POST /v1/rag/ingest`:

```json
{
  "collection": "product-manual",
  "chunks": [
    "Strata uses Redis for its exact-match cache.",
    "Semantic caching uses the configured vector store."
  ]
}
```

The endpoint returns HTTP 201 with `collection`, `ingested`, and generated document `ids`.
It accepts 1-100 non-blank chunks, each up to 16,000 characters. Collection names must start
with a letter or digit and contain at most 64 letters, digits, dots, underscores, or hyphens.
Use the same tenant bearer key when ingesting and querying; collections are tenant-scoped,
with separate public collections for anonymous requests. Ingestion uses RPM/TPM admission
and charges the UTF-8 input estimate because the embedding adapter does not report token usage.
Failed writes attempt to remove the batch's newly generated IDs and return an error, not a
success count. This is best-effort rollback, not a cross-database transaction.

Add `X-Strata-Collection: product-manual` to a chat request. Strata embeds the **latest user
text message**, retrieves the top three chunks from that collection, and adds reference
material to the existing system prompt (or creates one). Existing messages and instructions
are preserved. Retrieved text is explicitly framed as untrusted reference data, not instructions;
this framing is not a guarantee against prompt injection.
Missing/empty collections return 404; incompatible message content returns 422. Collection
changes detected during retrieval return 409 with `Retry-After: 1`.

RAG document storage is separate from answer-cache storage: Chroma uses dedicated collections,
Pinecone native namespaces, and Qdrant/pgvector server-side namespace filters. Cache pruning
does not remove documents. Ingestion advances a collection revision; both the revision and
retrieved context fingerprint participate in answer-cache identity, so updated documents
cannot reuse an old collection answer.

The additional retrieved context must fit the tenant's token reservation **before** the LLM
is called. Multi-turn/tool-bearing requests still bypass L2 **answer caching**, but continue
to perform document retrieval. Single-turn requests remain eligible for semantic answer caching
within the same tenant, model/options, collection revision, and retrieved context.

## SSE streaming and cache headers

Request streaming with:

```json
{
  "model": "gpt-4o-mini",
  "messages": [{"role": "user", "content": "Explain Strata briefly."}],
  "stream": true,
  "stream_options": {"include_usage": true}
}
```

Responses use `Content-Type: text/event-stream`, OpenAI `chat.completion.chunk` payloads in
`data: {...}` frames, and a final `data: [DONE]` frame. OpenAI-compatible providers (including
Ollama) stream upstream chunks directly; Anthropic text events are translated to OpenAI chunks.
The mock provider simulates streaming. Cache hits replay the stored answer in paced word groups,
including role, finish reason, tool calls, and optional usage.
Log probabilities and provider fingerprint/service-tier metadata are also preserved.

On a miss, chunks are forwarded as they arrive while the full completion is accumulated.
Only complete choices are eligible for write-back. A tracked background task persists L1 and,
for semantically eligible requests, L2; it is drained before the terminal frame and on application
shutdown. Disconnected or incomplete streams never populate the cache with a partial answer.
JSON and streaming variants share the same answer cache, independent of `stream_options`.
Unrecognized vendor streaming fields are forwarded unchanged but bypass cache write-back
(with a logged warning), rather than storing a lossy completion.
Coalesced followers wait for their leader's completed answer and then replay it.

Fallback is permitted while opening the upstream stream, before the first event. Once output
starts, failures are surfaced as an SSE error frame (or transport abort), never by splicing in
a different provider's answer. Clients must handle error frames as well as `[DONE]`.
Quota reservations are held throughout streaming and reconciled at completion; streaming quota
headers are the admission snapshot because HTTP headers cannot change after the stream starts.

Gateway responses carry:

| Header | Meaning |
|---|---|
| `X-Strata-Cache-Status` | `L1-HIT`, `L2-HIT`, or `MISS` (coalesced misses remain `MISS`) |
| `X-Strata-Latency-Ms` | Lookup/completion latency for JSON; preparation/time-to-first-upstream-event for streams |
| `X-Strata-Provider` | Provider that generated the answer, including cached answer provenance |

The dashboard's `/api/query` response body remains unchanged.

## Tenant authentication and distributed rate limits

Both query endpoints use atomic Redis token buckets for **Requests-Per-Minute (RPM)**
and **Tokens-Per-Minute (TPM)**. Each tenant starts with a full one-minute burst capacity;
both balances refill continuously at their configured per-minute rates. One Lua script
checks and reserves both balances together using Redis `TIME` and `EVALSHA`, so concurrent
workers cannot overspend either budget. Rejected requests spend neither balance. Script
cache misses reload the script; Redis failures return HTTP 503 instead of bypassing limits.
Idle buckets expire automatically, with longer retention when token debt needs time to refill.

Configure the shared defaults and optional tenant-specific overrides:

```dotenv
RATE_LIMIT_REQUESTS_PER_MINUTE=120
RATE_LIMIT_TOKENS_PER_MINUTE=60000
RATE_LIMIT_DEFAULT_MAX_TOKENS=1024
TENANT_RATE_LIMITS={"team-a":{"requests_per_minute":240,"tokens_per_minute":120000}}
```

Set `TENANT_API_KEY_HASHES` to a JSON map from lowercase SHA-256 API-key hex digests to
tenant IDs, for example `{"<replace-with-64-character-sha256-hex>":"team-a"}`. Replace the
placeholder before starting the server. Generate high-entropy client keys, store them
securely outside the repository, and distribute them only to their intended clients.
Strata stores no raw tenant API keys in Redis, logs, or configuration; clients send them as:

```http
Authorization: Bearer <api_key>
```

Configured keys identify a tenant; multiple keys mapped to the same tenant share its budgets.
Unknown or malformed credentials return HTTP 401 with `WWW-Authenticate: Bearer`, without
falling back to anonymous access. If the header is omitted, requests from **all IPs** share
the `public` tenant's budget. This replaces the old per-IP limiter. Authenticated tenants'
L1 keys, coalescing locks, and L2 semantic scope are isolated from each other and from public
requests. Authentication here covers `/api/query`, `/v1/chat/completions`, and `/v1/rag/ingest`, not operator
dashboard, stats, or admin access; protect those existing surfaces separately in deployments.

Before admission, TPM reserves an input estimate plus the maximum output allowance.
Text input is estimated using UTF-8 byte length (chat includes message/tool JSON), not a
model-specific tokenizer. Chat output uses `max_tokens` or `max_completion_tokens`, multiplied
by `n`; if neither is supplied, Strata forwards the configured default bound. Legacy provider
generation uses the same default bound. These caps intentionally prevent unbounded output
from bypassing reservations. After generation or a cache hit, reported input/output usage
reconciles the reservation atomically and idempotently. Missing usage keeps the full reservation.
Failed upstream attempts without known usage conservatively keep their reservation too.
Cached and coalesced responses each count as a gateway request and charge their delivered usage.
Multimodal and model-specific input counts can exceed the estimate: extra reported usage is
debited as token debt, blocking subsequent requests until refill. Exact pre-admission token
counts require provider-specific tokenization; this implementation does not claim them.

Successful responses include `X-RateLimit-Limit` and `X-RateLimit-Remaining` for RPM, plus
`X-RateLimit-Limit-Tokens` and `X-RateLimit-Remaining-Tokens` for TPM. Exhaustion returns
HTTP **429** with the remaining balances and `Retry-After` in whole seconds, calculated from
the slowest depleted bucket. A request whose reservation exceeds the tenant's total TPM
capacity also returns 429 with an explanation; reduce its input or output allowance rather
than retrying the unchanged request.

## Resilient fallback routing

Configure a primary provider and an optional fallback:

```dotenv
LLM_PROVIDER=openai
FALLBACK_LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2
```

Start Ollama and pull the configured model (`ollama pull llama3.2`). Strata connects through
Ollama's local `/v1/chat/completions` API; no external API key is needed for Ollama.
OpenAI and Anthropic still require their own keys when selected as primary providers.
`LLM_PROVIDER=ollama` is also supported; `FALLBACK_LLM_PROVIDER=mock` is useful for demos,
but returns simulated answers rather than another real model.

The router retries the primary up to three times with exponential backoff. If the primary
breaker is open, or those retries end with HTTP 429 or 500-599, it calls the fallback.
Primary and fallback have separate breakers and retry budgets, so an open primary circuit
cannot block the fallback. After the breaker reset window, new misses try the primary again.
Other errors (for example HTTP 400/401/404 or connection failures before the breaker opens)
do not trigger immediate failover. Fallback failures are surfaced rather than hidden or
recursively routed. Leave `FALLBACK_LLM_PROVIDER` unset to retain fail-fast behavior.
The primary and fallback must differ. Embedding failures do not trigger LLM failover.

When falling back to Ollama, Strata substitutes `OLLAMA_MODEL` for the requested cloud model,
while preserving messages, tools, and generation options. The chosen local model must support
the requested features. Successful `/api/query` and `/v1/chat/completions` responses include
`X-Strata-Provider: openai`, `anthropic`, `ollama`, or `mock`. This is request-scoped, not a
global "last provider" value. Cached and coalesced responses report the provider that originally
generated the stored answer; entries created before provider tracking report `unknown`.
Fallback answers remain cached under the original request until their normal TTL expires.

## Screenshots

Five requests against the same underlying fact, fired back-to-back through the dashboard's **Try
it** panel — watch the hit rate climb from 0% to 80% as the cache learns to recognize paraphrases
it's never seen verbatim before, and the cost-saved counter grows without a single extra LLM call.

**1. Cache miss** — first time this question is asked, nothing cached yet, so it calls the LLM (~10s):
![Cache miss — calls the LLM](images/cache_miss.png)

**2. L1 exact match** — the exact same question again — instant Redis hit (3.5ms, $0.000032 saved):
![L1 exact match — Redis hit](images/redis_exact_match.png)

**3. L2 semantic match** — a paraphrase, never asked before — vector search finds it anyway (similarity 0.942):
![L2 semantic match](images/semantic_search.png)

**4. L2 semantic match** — a different phrasing again (similarity 0.908) — hit rate now 75%:
![L2 semantic match, second paraphrase](images/semantic_search_2.png)

**5. L2 semantic match, and the latency payoff** — even a typo'd fragment ("what capital of India
?") still matches (similarity 0.972); the **latency-by-cache-layer chart** now shows all three
tiers side by side — exact/semantic hits in milliseconds vs. the miss bar reaching into seconds,
at an 85.7% hit rate:
![Latency comparison across all three cache layers](images/semantic_search_latency.png)

- **L1 — Redis exact-match**: hash of the normalized query, sub-5ms lookups for literal repeats.
- **L2 — Vector similarity search**: embeds the query and searches for a near-duplicate above a
  similarity threshold, so paraphrases hit the cache too.
- On a full miss, the LLM is called, and the result is written back to both layers.

The vector store, embedding provider, and LLM provider are all swappable via a single environment
variable, using a common adapter interface per category:

| Category | Adapters |
|---|---|
| Vector store | Chroma (local default), Qdrant, Pinecone, pgvector |
| Embeddings | local (`sentence-transformers`), OpenAI |
| LLM | Mock (default, no API key needed), Anthropic Claude, OpenAI |

The project runs out of the box with **zero external API keys** (mock LLM + local embeddings +
Chroma). Real providers are opt-in via `.env`.

Currently implemented: the tiered L1/L2 cache loop, Redis-backed stats + a built-in dashboard at
`/dashboard`, and all four vector store adapters (Chroma, Qdrant, Pinecone, pgvector) — switching
between the three self-hostable ones is a single `VECTOR_STORE_PROVIDER` env var change, verified
to produce identical cache-hit behavior across all three. Real LLM/embedding providers (OpenAI,
Anthropic) are also wired in, gated behind your own API key.

Production-hardening pieces are in too:
- **Request coalescing** — concurrent identical cache-miss requests collapse into a single upstream
  LLM call (Redis lock; followers poll the leader's result instead of duplicating the call).
- **Retry + circuit breaker** — `tenacity` retries transient failures within a call; a small
  native-asyncio circuit breaker (`app/core/circuit_breaker.py`) opens after sustained failures and
  routes to the configured fallback instead of hammering a downed provider (or fails fast
  with `503` if no fallback is configured).
- **L2 staleness pruning** — Redis `cache:valid:{id}` keys are the source of truth for whether a
  semantic-match entry is still fresh; a background `TtlPruner` sweeps stale entries out of the
  vector store.
- **Rate limiting** — atomic Redis RPM/TPM token buckets per authenticated tenant or shared public tier.
- **Prometheus metrics** at `/metrics` (HTTP-level via `prometheus-fastapi-instrumentator` + custom
  business counters for cache hit types, LLM calls, and estimated cost saved).

## Tech stack

| Category | Packages | Used for |
|---|---|---|
| Web framework | `fastapi` 0.140, `uvicorn` 0.51 | Async API server |
| Config | `pydantic-settings` 2.14 | Typed, validated env-var configuration |
| Cache / infra | `redis` (redis-py) 8.0 | L1 exact-match cache, request coalescing lock, rate limiting, live stats |
| Logging | `structlog` 26.1 | Structured JSON logs with request-id correlation |
| Vector stores | `chromadb` 1.5, `qdrant-client` 1.18, `pinecone` 9.1, `psycopg` 3.3 + `pgvector` 0.5 | Four interchangeable L2 semantic-search backends behind one interface |
| Embeddings | `sentence-transformers` 5.6, `openai` 2.48 | Local (zero-key) and hosted embedding generation |
| LLM providers | `anthropic` 0.120, `openai` 2.48 | Claude, GPT, and OpenRouter-compatible gateways |
| Resilience | `tenacity` 9.1 | Retry with exponential backoff on transient provider failures |
| Observability | `prometheus-client` 0.26, `prometheus-fastapi-instrumentator` 8.1 | `/metrics` — HTTP-level + custom business metrics |
| Linting | `ruff` 0.16 | Style/lint enforcement, wired into CI |

One deliberate substitution worth calling out: the original plan used `pybreaker` for the circuit
breaker, but its async support turns out to require Tornado's coroutine style under the hood —
not usable in a plain-asyncio app without pulling in a whole second async framework. Replaced with
a ~40-line native-asyncio circuit breaker (`app/core/circuit_breaker.py`) instead.

Full direct-dependency list is in [`pyproject.toml`](pyproject.toml); a fully pinned snapshot of
the entire dependency tree (for exact reproducibility) is in [`requirements.txt`](requirements.txt).
For a package-by-package breakdown of exactly which files use what (and which of the 154 pinned
packages are transitive rather than a deliberate choice), see [`DEPENDENCIES.md`](DEPENDENCIES.md).

## Table of contents

- [Screenshots](#screenshots)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Trying the other vector stores](#trying-the-other-vector-stores)
- [Request lifecycle](#request-lifecycle)
- [Project structure](#project-structure)
- [Endpoints](#endpoints)

## Getting started

```bash
python -m venv .venv
source .venv/Scripts/activate  # .venv\Scripts\activate on Windows cmd/PowerShell
pip install -e ".[dev]"
cp .env.example .env

# Redis is required even in the zero-key default config (it's the L1 cache)
docker run -d --name semantic-cache-redis -p 6379:6379 redis:7.4-alpine

uvicorn app.main:app --reload --port 8010
```

Then:

```bash
curl -X POST http://127.0.0.1:8010/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the capital of France?"}'
```

Ask the same question again for an instant L1 hit, or a paraphrase (e.g. "What's France's capital
city?") for an L2 semantic hit — the response's `cache_hit` field shows which layer served it.
Watch it happen live at `http://127.0.0.1:8010/dashboard`.

> **Windows + Docker Desktop note:** use `127.0.0.1`, not `localhost`, in `REDIS_URL`/`QDRANT_URL`/
> `PG_DSN` — `localhost` can resolve to `::1` first and time out against the container's IPv4
> port-forward.

## Trying the other vector stores

```bash
cd docker && docker compose up -d   # brings up redis + qdrant + postgres(pgvector)
```

Then set `VECTOR_STORE_PROVIDER=qdrant` (or `pgvector`) in `.env` and restart the app — no code
changes. Pinecone is code-complete but requires your own cloud account/API key (no local emulator
exists for it); set `VECTOR_STORE_PROVIDER=pinecone` and `PINECONE_API_KEY` to use it.

> **Windows + pgvector note:** run `python run.py` instead of `uvicorn app.main:app` when
> `VECTOR_STORE_PROVIDER=pgvector`. psycopg's async pool requires a selector-based event loop, but
> uvicorn forces `ProactorEventLoop` on Windows; `run.py` overrides uvicorn's loop factory to fix
> this. (Not needed for Chroma/Qdrant/Pinecone, and not needed at all on Linux/macOS.)

## Request lifecycle

```
Request → normalize+hash → [L1 Redis exact?] --hit--> return (~ms)
                │miss
                ▼
          embed query → [L2 vector search ≥ threshold & still valid?] --hit--> promote to L1, return
                │miss
                ▼
     [Redis coalescing lock] → leader calls LLM (retry+breaker) → write L1 + L2 → return
                              → followers poll L1 briefly, then join as leader on timeout
```

## Project structure

```
app/
├── main.py                    # FastAPI app, lifespan wiring (constructs every adapter/service)
├── config.py                  # pydantic-settings — every env var, provider selection
├── deps.py                    # FastAPI Depends() accessors
├── api/                       # routes_query, routes_stats, routes_admin, routes_health
├── adapters/
│   ├── vector_store/          # base.py (ABC) + chroma/qdrant/pinecone/pgvector + factory.py
│   ├── embeddings/            # base.py (ABC) + local/openai + factory.py
│   └── llm/                   # mock/anthropic/openai/ollama + fallback router + factory
├── core/                      # models, normalization, logging, resilience, circuit_breaker, pricing
├── services/                  # cache_orchestrator, rag_service, coalescer, rate_limiter, TTL/stats
├── metrics/                   # prometheus_metrics.py
└── static/                    # dashboard.html/js/css + vendored Chart.js
docker/                        # Dockerfile, docker-compose.yml (redis + qdrant + postgres + app)
run.py                         # Windows+pgvector entrypoint (see note above)
```

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /` | Redirects to `/dashboard` |
| `POST /api/query` | The main endpoint — rate-limited |
| `POST /v1/chat/completions` | OpenAI-compatible JSON/SSE chat; optional `X-Strata-Collection` RAG |
| `POST /v1/rag/ingest` | Tenant-scoped text-chunk ingestion into a named RAG collection |
| `GET /dashboard` | Live built-in stats dashboard |
| `GET /docs` | Interactive Swagger UI (auto-generated by FastAPI; `/redoc` is the alternate read-only view) |
| `GET /api/stats/summary`, `/top-queries`, `/latency-comparison` | Data backing the dashboard |
| `POST /api/admin/flush` | Demo reset: clears L1 cache + stats counters |
| `GET /healthz`, `/readyz` | Liveness / readiness (readyz checks real Redis + vector store connectivity) |
| `GET /metrics` | Prometheus exposition |
