# Strata

**Multi-Tier Semantic LLM Gateway & Fault-Tolerant Proxy**

Strata sits between applications and LLM providers. It reuses identical responses with Redis,
recognizes eligible paraphrases with vector similarity search, and routes cache misses through
coalescing, retries, circuit breakers, and an optional fallback provider. Conversational and
tool-bearing requests bypass semantic answer caching to avoid stale follow-up answers.

The gateway supports OpenAI-compatible JSON/SSE chat, tenant-scoped RAG collections, and
distributed RPM/TPM admission control. The existing `/api/query` API and `/dashboard` remain
available. The default mock LLM lets you explore the system without cloud API keys; Redis and
an embedding/vector backend are still required.

## Four-layer architecture

The four layers are processing stages, **not four cache tiers**. Only L1 and L2 are answer caches.

```text
 Applications / OpenAI clients / Dashboard
                    |
                    v
 +---------------------------------------------------------------+
 | Layer 1: Ingress and policy                                   |
 | FastAPI -> tenant bearer auth -> atomic Redis RPM/TPM buckets   |
 | Optional RAG: latest user prompt -> top-3 chunks -> system text |
 +---------------------------------------------------------------+
                    |
                    v
 +---------------------------------------------------------------+
 | Layer 2: L1 exact cache                                        |
 | Hash full request + tenant + model/options + RAG context       |
 | Redis lookup ------------------------ HIT -> JSON / SSE replay |
 +---------------------------------------------------------------+
                    | MISS
                    v
 +---------------------------------------------------------------+
 | Layer 3: L2 semantic cache                                    |
 | Eligible single-turn text -> embed -> scoped vector search    |
 | Fresh HIT -> promote to L1 ----------------> JSON / SSE replay |
 | Multi-turn / supplied tools -------- bypass L2 ------+        |
 +-----------------------------------------------------|---------+
                    | MISS                             |
                    v                                  v
 +---------------------------------------------------------------+
 | Layer 4: Resilient provider routing                            |
 | Coalesce identical misses -> primary LLM + retry + breaker     |
 | OPEN / exhausted 429 or 5xx -> optional Ollama / mock fallback |
 | Complete result -> L1 + eligible L2 write-back -> JSON / SSE   |
 +---------------------------------------------------------------+
                    |
       Cache/provider/latency headers, dashboard and metrics
```

RAG document retrieval is independent of L2 **answer** caching: a multi-turn request can retrieve
documents while still bypassing semantic answers. Retrieved context and collection revisions
participate in cache identity. Incomplete or disconnected streams do not cache partial answers.

## Setup

### Docker Compose

Install Docker with Compose. From the repository root, using PowerShell:

```powershell
Copy-Item .env.example .env
docker compose -f docker\docker-compose.yml up --build -d
Invoke-RestMethod http://127.0.0.1:8000/readyz
```

Edit `.env` before starting if you want non-default providers. The default is mock LLM + local
sentence-transformer embeddings + Chroma. The first embedding-model download can take time.
Compose also starts Redis, Qdrant, and PostgreSQL/pgvector; only the selected vector backend is
used. Open [the dashboard](http://127.0.0.1:8000/dashboard) or
[interactive API docs](http://127.0.0.1:8000/docs) after readiness succeeds.

### Local Python

Python 3.11+ and Docker for Redis are required:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
docker compose -f docker\docker-compose.yml up -d redis
uvicorn app.main:app --reload --port 8010
```

Local examples use port **8010**; the container publishes **8000**. Use `127.0.0.1` for local
Redis/Qdrant/Postgres connections on Windows to avoid IPv6 `localhost` resolution issues.
For local Windows + pgvector, use `python run.py` instead of the uvicorn CLI: psycopg's async
pool needs the selector-based event loop configured by that entrypoint.

### Provider selection

| Setting | Supported values | Requirements |
|---|---|---|
| `LLM_PROVIDER` | `mock`, `openai`, `anthropic`, `ollama` | Cloud providers require their own API keys |
| `EMBEDDING_PROVIDER` | `local`, `openai` | Local model download, or `OPENAI_API_KEY` |
| `VECTOR_STORE_PROVIDER` | `chroma`, `qdrant`, `pgvector`, `pinecone` | Pinecone requires its own account/key |
| `FALLBACK_LLM_PROVIDER` | `ollama`, `mock`, or unset | Must differ from the primary |

See [configuration defaults](.env.example), [dependencies](DEPENDENCIES.md),
[the package manifest](pyproject.toml), and [the pinned dependency snapshot](requirements.txt).

## Resilient fallback routing

Ollama is an **optional Compose profile**; the default stack does not start it or pull models:

```powershell
docker compose -f docker\docker-compose.yml --profile ollama up -d ollama
docker compose -f docker\docker-compose.yml exec ollama ollama pull llama3.2
```

Set these values in `.env`, plus your primary provider's API key:

```dotenv
LLM_PROVIDER=openai
FALLBACK_LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
```

Then rebuild/recreate the app:

```powershell
docker compose -f docker\docker-compose.yml --profile ollama up --build -d
```

Inside Compose, the app connects to `http://ollama:11434`; the port exposed to the host is
`http://127.0.0.1:11434`. For a locally running Python app, set
`OLLAMA_BASE_URL=http://127.0.0.1:11434`. You can also select `LLM_PROVIDER=ollama` directly.
The profile uses CPU-compatible defaults; GPU configuration is deployment-specific.

The router makes up to three primary attempts. An open breaker or exhausted HTTP 429/5xx
retries triggers fallback; other errors do not trigger immediate failover. Primary and fallback
have independent breakers/retry budgets. Ollama uses `OLLAMA_MODEL` instead of the requested
cloud model. Unsupported local-model features and fallback failures are surfaced, not hidden.
Leave fallback unset for fail-fast behavior. Mock fallback produces simulated answers.

Failover is only permitted **before the first streaming event**. After output starts, the
gateway reports an SSE error or aborts the transport rather than splicing providers together.
Cached answers retain the provenance of the provider that originally generated them.

## OpenAI-compatible chat gateway

Send `POST /v1/chat/completions`:

```json
{
  "model": "gpt-4o-mini",
  "messages": [{"role": "user", "content": "What is a circuit breaker?"}],
  "stream": false,
  "max_tokens": 64
}
```

Responses use the OpenAI `chat.completion` shape. OpenAI-compatible providers forward the
requested messages, tools, model, and options; `OPENAI_BASE_URL` supports compatible upstreams.
Strata forwards tool calls but does not execute tools.

**Multi-Turn Agentic Bypass:** more than one incoming message, or a supplied `tools` field
(including `[]` or `null`), disables embedding/L2 answer reads and writes. L1 still hashes the
full request. Eligible single-turn text requests use tenant/model/options-scoped semantic search.
The Anthropic bridge supports text chat and selected generation options, not arbitrary
OpenAI extensions/tools; unsupported options return HTTP 400.

## Tenant authentication and distributed rate limits

Query, chat, and ingestion clients can send `Authorization: Bearer <api_key>`. Configure
`TENANT_API_KEY_HASHES` as a JSON map of lowercase SHA-256 key digests to tenant IDs; never
commit raw keys. Missing credentials share the `public` budget across all IPs. Malformed or
unrecognized credentials return 401 instead of falling back to public access.

```dotenv
RATE_LIMIT_REQUESTS_PER_MINUTE=120
RATE_LIMIT_TOKENS_PER_MINUTE=60000
RATE_LIMIT_DEFAULT_MAX_TOKENS=1024
TENANT_RATE_LIMITS={"team-a":{"requests_per_minute":240,"tokens_per_minute":120000}}
```

Atomic Redis Lua scripts enforce both token buckets using Redis time. Admission reserves
estimated input plus capped output; actual reported usage reconciles the reservation afterward.
Input estimates use UTF-8 bytes, not provider-specific tokenizers. Missing usage/failed attempts
retain reservations; excess usage creates debt. Cache hits also count toward delivered usage.
RAG context reserves additional input before the LLM is called. Redis errors fail closed.

Exhaustion returns **429**, remaining RPM/TPM balances, and `Retry-After`. Successful requests
also expose `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and their `-Tokens` counterparts.
Protect dashboard, stats, admin, and other operator surfaces separately; tenant auth does not
secure those endpoints.

## RAG collections

Upload pre-chunked text with `POST /v1/rag/ingest`:

```json
{
  "collection": "product-manual",
  "chunks": ["Strata uses Redis for exact caching.", "Semantic answers use vector search."]
}
```

Ingestion returns 201 with document IDs and the accepted count. Supply
`X-Strata-Collection: product-manual` on chat requests, using the same tenant identity.
Strata embeds the latest user text, retrieves the top three chunks, and appends untrusted
reference material to the system prompt without replacing existing instructions. This framing
is not a guarantee against prompt injection.

Collections accept 1-100 non-blank chunks, each at most 16,000 characters. Names are 1-64
letters/digits/dots/underscores/hyphens and start with a letter or digit. Missing/empty collections
return 404; incompatible messages return 422; detected revision changes return 409.
Documents use separate namespaces/collections and are excluded from answer-cache pruning.
Failed ingestion attempts best-effort rollback, not a cross-database transaction.

## SSE streaming and cache headers

Use `"stream": true`, optionally with `"stream_options": {"include_usage": true}`. Misses forward
live upstream chunks; hits replay cached text in paced groups. SSE uses OpenAI chunk objects
in `data: {...}` frames and terminates with `data: [DONE]`. Handle error frames/transport aborts
as failures even if `[DONE]` follows.

Complete streams accumulate text/tool calls/usage and persist L1 plus eligible L2 through
tracked background writes, drained before the terminal frame and on shutdown. JSON/SSE share
answer caches. Log probabilities and provider metadata are preserved; unrecognized vendor
streaming extensions are forwarded but skip lossy cache write-back with a logged warning.
Streaming quota headers are admission snapshots; usage is settled after streaming.

| Header | Meaning |
|---|---|
| `X-Strata-Cache-Status` | `L1-HIT`, `L2-HIT`, or `MISS`; coalesced misses remain `MISS` |
| `X-Strata-Latency-Ms` | Cache/completion latency for JSON; preparation/first-event latency for SSE |
| `X-Strata-Provider` | Original generating provider, including cached provenance |

## k6 benchmark

Install [k6](https://grafana.com/docs/k6/latest/set-up/install-k6/). Run against an **isolated
test deployment**, not a production service: warmup and cache misses can incur provider costs.
Raise the benchmark tenant's RPM/TPM budgets before testing. For an isolated public/mock demo,
these `.env` values comfortably exceed the default workload's admission requirements:

```dotenv
RATE_LIMIT_REQUESTS_PER_MINUTE=12000
RATE_LIMIT_TOKENS_PER_MINUTE=2000000
```

Recreate/restart the app after changing settings. If authenticating, configure the same budgets
under that tenant's `TENANT_RATE_LIMITS` instead. Keep cache TTLs longer than the run.

```powershell
k6 run -e BASE_URL=http://127.0.0.1:8000 -e VUS=10 -e ITERATIONS=1000 -e P95_MS=1500 --summary-export=benchmark-summary.json loadtest\benchmark.js
```

Use port 8010 for local Python. `MODEL` defaults to `gpt-4o-mini`; configure it for your upstream.
An optional `STRATA_API_KEY` environment variable supplies bearer auth without embedding a key
in the script. `MAX_DURATION` defaults to `2m`; `REQUEST_TIMEOUT` defaults to `30s`.

The shared-iterations executor uses **global**, not per-VU, iteration IDs to send precisely:

| Workload | Share | Verification |
|---|---:|---|
| Exact repeats | 35% | Eight canonical requests are warmed before measurement; require `L1-HIT` |
| Natural paraphrases | 40% | Non-repeating combinations; accept `L2-HIT` or `MISS`, never count L1 repeats as semantic |
| Unique multi-turn support conversations | 25% | Unique order references/history; require `MISS`, verifying agentic L2 bypass |

Warmup is excluded from measured latency/failure/check thresholds and custom cache statistics.
A per-run standard OpenAI `user` identifier scopes the cache without altering prompt semantics,
so previous runs cannot turn paraphrases into L1 hits. Use mock/OpenAI/Ollama for this benchmark;
the limited Anthropic text bridge rejects that OpenAI option. The script never flushes caches.

`ITERATIONS` must be a multiple of 20, at least `VUS`, and at most 2880 with the current unique
paraphrase pool. Extend the pool for larger runs. A 0.2-second per-VU think time models client
pacing. Thresholds enforce measured HTTP **p95 < P95_MS**, all status/header/path checks passing,
and exact workload counts; failures or incomplete runs exit nonzero. Semantic hit rate depends
on your embeddings, similarity threshold, and data: paraphrases are not guaranteed cache hits.

Output includes total/semantic cache-hit rates, workload/cache counters, and gateway-reported
L1/L2/miss latency trends. The SLO uses client-observed HTTP latency, not just the gateway header.

### Benchmark results template

No performance claims are implied by this template. Fill it with measurements from your own
deployment; record unavailable cache paths as `N/A`, not zero.

| Date / commit | Host / CPU / RAM | LLM / model / image digest | Embeddings / vector store | VUs / iterations | SLO p95 (ms) | HTTP p95 (ms) | L1 / L2 / MISS p95 (ms) | Cache hit % | Semantic hit % | Req/s | Errors / checks | Result |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---|---|
| TBD | TBD | TBD | TBD | 10 / 1000 | 1500 | TBD | TBD / TBD / TBD | TBD | TBD | TBD | TBD | NOT RUN |

Record warmup policy, quotas, cache TTLs, similarity threshold, fallback activity, output cap,
and k6 version with each run. Per-layer trends come from gateway headers; HTTP p95 includes
network/request overhead. Mock-provider results demonstrate gateway behavior, not cloud LLM speed.
Compose pins Ollama to `0.40.21`; record the resolved digest for reproducible comparisons.

## Endpoints and development

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible JSON/SSE chat and optional RAG |
| `POST /v1/rag/ingest` | Tenant-scoped document ingestion |
| `POST /api/query` | Legacy query endpoint used by the dashboard |
| `GET /dashboard`, `/docs`, `/metrics` | UI, interactive documentation, Prometheus metrics |
| `GET /healthz`, `/readyz` | Liveness and dependency readiness |
| `GET /api/stats/summary`, `/api/stats/top-queries`, `/api/stats/latency-comparison` | Cache/latency/cost statistics |
| `POST /api/admin/flush` | Operator-only demo reset of L1 and stats, not L2 documents |

```powershell
python -m pytest tests -q
python -m ruff check .
```

See [USAGE.md](USAGE.md) for the task-oriented guide. Source lives under [app/](app/);
deployment files under [docker/](docker/) and the load test under [loadtest/](loadtest/).
Distributed quotas and resilience do not remove the need for deployment-specific security,
provider feature validation, observability, and live-service testing.

## License

Distributed under the [MIT license](LICENSE). Required notices are retained in `LICENSE`.
