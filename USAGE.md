# Using Strata

Strata is a Multi-Tier Semantic LLM Gateway & Fault-Tolerant Proxy. For OpenAI-compatible
clients, use `POST /v1/chat/completions` with a model and messages. Use `stream: false`
for JSON or `stream: true` for SSE chunks ending with `data: [DONE]`.
Multi-message requests and requests supplying tools bypass semantic caching and use only
full-request L1 exact hashes. See [README.md](README.md#openai-compatible-chat-gateway) for
the request contract and provider limitations. The dashboard still uses `/api/query`.

Query/chat clients can supply `Authorization: Bearer <api_key>` for a configured tenant.
Without a header, all callers share the `public` RPM/TPM token buckets; changing IP does not
reset the budget. Configure `TENANT_API_KEY_HASHES`, `TENANT_RATE_LIMITS`, and
`RATE_LIMIT_TOKENS_PER_MINUTE` as described in the
[tenant rate-limit guide](README.md#tenant-authentication-and-distributed-rate-limits).
Inspect `X-RateLimit-Remaining` (requests) and `X-RateLimit-Remaining-Tokens` (tokens);
HTTP 429 includes `Retry-After`. Requests without an explicit output cap now use
`RATE_LIMIT_DEFAULT_MAX_TOKENS` (1024 by default), with actual token usage reconciled afterward.

For RAG, upload `{"collection":"manual","chunks":["First document chunk","Second chunk"]}`
to `POST /v1/rag/ingest`, then send `X-Strata-Collection: manual` on chat requests.
Use the same tenant key for both operations. Strata retrieves the top three chunks and injects
reference context into the system prompt. See [RAG collections](README.md#rag-collections).

Streaming responses forward live upstream chunks on misses and replay cached answers on hits.
Read `X-Strata-Cache-Status` (`L1-HIT`, `L2-HIT`, `MISS`), `X-Strata-Latency-Ms`, and
`X-Strata-Provider`. Request `stream_options: {"include_usage": true}` for the final usage chunk.
Usage is reconciled after streaming; quota headers are the initial reservation snapshot.
Disconnected/incomplete answers are not cached, and mid-stream failures must be handled as
SSE error frames or transport aborts. See [streaming details](README.md#sse-streaming-and-cache-headers).

A practical, task-oriented guide to running and interacting with the app. For architecture and
project layout, see [README.md](README.md).

## 1. Start it up

```bash
python -m venv .venv
source .venv/Scripts/activate      # .venv\Scripts\activate on Windows cmd/PowerShell
pip install -e ".[dev]"
cp .env.example .env

docker run -d --name semantic-cache-redis -p 6379:6379 redis:7.4-alpine

uvicorn app.main:app --reload --port 8010      # app now on http://127.0.0.1:8010
```

No API keys needed — the default config is `LLM_PROVIDER=mock`, `EMBEDDING_PROVIDER=local`,
`VECTOR_STORE_PROVIDER=chroma`. Redis is the one thing that's always required, even in the
zero-key setup, since it's the L1 cache.

## 2. Ask it questions

The only endpoint you need for the core feature:

```bash
curl -X POST http://127.0.0.1:8010/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the capital of France?"}'
```

Try these three in sequence to see all three cache paths:

| # | Query | What happens |
|---|---|---|
| 1 | `What is the capital of France?` | Nothing cached yet → calls the LLM (mock: ~400ms) |
| 2 | `What is the capital of France?` (same, again) | **L1 exact hit** — instant (~2ms) |
| 3 | `What's the capital city of France?` (paraphrase) | **L2 semantic hit** — embeds + searches (~50-100ms), reuses query 1's answer |

### Response fields

```json
{
  "answer": "...",
  "cache_hit": "exact",
  "similarity_score": 0.886,
  "latency_ms": 2.05,
  "source": "l1_redis"
}
```

| Field | Meaning |
|---|---|
| `cache_hit` | `"exact"`, `"semantic"`, or `"none"` (full miss, or a coalesced follower — see `source`) |
| `similarity_score` | Cosine similarity of the L2 match, `null` unless `cache_hit == "semantic"` |
| `latency_ms` | Total time this request took to handle |
| `source` | Where the answer actually came from: `l1_redis`, `l2_vector_store`, `llm_<model>`, or `coalesced` (a concurrent duplicate request that piggybacked on someone else's in-flight LLM call) |

## 3. Watch it happen — the dashboard

Open `http://127.0.0.1:8010/dashboard` in a browser. It polls every 3 seconds and shows:

- Hit rate, total requests, exact/semantic/miss counts, estimated cost saved
- Avg latency by cache layer (bar chart) — this is the number that sells the whole project
- Top repeated queries
- How many stale L2 entries the background pruner has cleaned up

Fire a few queries via curl (or the coalescing burst in §7) and watch the tiles update live.

## 4. Switch providers

Every swap below is a `.env` change + restart — no code changes. Set the value, then:

```bash
uvicorn app.main:app --reload --port 8010   # Ctrl+C and re-run, or let --reload pick up the .env change
```

> `--reload` does **not** re-read `.env` automatically for provider swaps that need reconnecting to
> a different service — stop and restart the process to be safe.

### Vector store (`VECTOR_STORE_PROVIDER`)

| Value | Setup needed |
|---|---|
| `chroma` (default) | None — local, embedded, persists to `./data/chroma` |
| `qdrant` | `docker compose up -d` from `docker/` (or run Qdrant yourself), set `QDRANT_URL` |
| `pgvector` | `docker compose up -d`, set `PG_DSN`. **On Windows, run `python run.py` instead of `uvicorn` directly** — see §8 |
| `pinecone` | Your own Pinecone account + `PINECONE_API_KEY`; no local emulator exists, so this is the one backend you can't fully self-host |

Changing the vector store while keeping the same query set should produce **the same
`cache_hit`/`similarity_score` behavior** — that's the whole point of the adapter pattern here.

### Embeddings (`EMBEDDING_PROVIDER`)

| Value | Setup needed |
|---|---|
| `local` (default) | None — downloads `sentence-transformers/all-MiniLM-L6-v2` once, then fully offline |
| `openai` | `OPENAI_API_KEY` |

### LLM (`LLM_PROVIDER`)

| Value | Setup needed |
|---|---|
| `mock` (default) | None — deterministic canned answers, configurable latency via `MOCK_LLM_LATENCY_MS` |
| `anthropic` | `ANTHROPIC_API_KEY` |
| `openai` | `OPENAI_API_KEY` |

## 5. Bring up the full Docker stack

```bash
cd docker
docker compose up -d     # redis + qdrant + postgres(pgvector), then the app itself
```

This builds and runs the app in a container too, wired to talk to the other containers by
service name. Useful for proving the whole thing works with zero locally-installed dependencies
beyond Docker.

## 6. Admin & observability endpoints

| Endpoint | Purpose |
|---|---|
| `GET /` | Redirects to `/dashboard` |
| `GET /docs` | Interactive Swagger UI — try any endpoint from the browser (`/redoc` is the alternate read-only view) |
| `GET /healthz` | Liveness — process is up |
| `GET /readyz` | Readiness — actually pings Redis and the active vector store |
| `GET /metrics` | Prometheus exposition (HTTP-level metrics + `semantic_cache_*` business metrics) |
| `GET /api/stats/summary` | Same numbers the dashboard shows, as JSON |
| `GET /api/stats/top-queries?limit=10` | Most-repeated normalized queries |
| `GET /api/stats/latency-comparison` | Raw latency samples per cache layer |
| `POST /api/admin/flush` | Demo reset — clears the L1 cache and stats counters (does not touch L2 vector store entries) |

```bash
curl http://127.0.0.1:8010/metrics | grep semantic_cache
curl -X POST http://127.0.0.1:8010/api/admin/flush
```

## 7. Prove request coalescing

Fire the same brand-new question concurrently and watch them collapse into a single upstream
LLM call:

```bash
for i in $(seq 1 8); do
  curl -s -X POST http://127.0.0.1:8010/api/query \
    -H "Content-Type: application/json" \
    -d '{"query": "brand new question nobody has asked yet"}' &
done
wait
```

Expect exactly one response with `source: "llm_mock-llm"` and the rest `source: "coalesced"`.

## 8. Troubleshooting

- **Everything hangs / times out talking to Redis, Qdrant, or Postgres on Windows** — use
  `127.0.0.1`, not `localhost`, in the corresponding URL/DSN. On Windows + Docker Desktop,
  `localhost` can resolve to `::1` first and stall against the container's IPv4 port-forward.
- **pgvector: `psycopg.InterfaceError: ... ProactorEventLoop ...`** — run `python run.py` instead
  of `uvicorn app.main:app` directly. psycopg's async pool needs a selector-based event loop, but
  uvicorn forces `ProactorEventLoop` on Windows; `run.py` overrides uvicorn's loop factory to fix
  this. Not needed for Chroma/Qdrant/Pinecone, and not needed at all on Linux/macOS.
- **`database is locked` from Chroma** — only one process can hold the `./data/chroma` SQLite file
  at a time. Stop any other running instance of the app before starting a new one against the same
  persist directory.
- **Every query returns `cache_hit: "exact"` right after a fresh install** — you're probably
  reusing a Redis instance with data left over from a previous run. `docker exec
  semantic-cache-redis redis-cli FLUSHALL` (and delete `./data/chroma` if using Chroma) for a
  clean slate, or just use `POST /api/admin/flush`.
- **Testing the circuit breaker** — set `MOCK_LLM_FAIL_TIMES=999` in `.env` and restart. The first
  5 requests will fail (each retrying 3 times internally via `tenacity`); the 6th+ will fail fast
  with `503` in milliseconds instead of retrying if no fallback is configured, since the circuit
  breaker has opened. To try failover instead, use `LLM_PROVIDER=openai` or `anthropic` with
  `FALLBACK_LLM_PROVIDER=ollama` (or `mock`). Exhausted HTTP 429/5xx retries or an open primary
  breaker trigger fallback. Inspect `X-Strata-Provider` on successful query/chat responses to
  see which provider generated the answer. See the
  [fallback configuration](README.md#resilient-fallback-routing). Set `MOCK_LLM_FAIL_TIMES`
  back to `0` afterward.

## Full configuration reference

Every setting, with defaults and comments, lives in [`.env.example`](.env.example).
