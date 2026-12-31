# llm-gateway

LLM API proxy with semantic caching, cost control, and observability — unified proxy to OpenAI and Anthropic with Redis cache, per-tenant rate limiting, model fallback, and PostgreSQL audit/usage dashboard.

## Design

**Idea.** Apps should code against one OpenAI-compatible endpoint instead of
one SDK per provider. The gateway sits in front of OpenAI and Anthropic and
adds the four things every team ends up rebuilding around raw provider
calls: cost control, safety checks, reliability, and a record of what was
spent. The proxy itself stays thin — it routes, checks, and records; it
never re-implements model behaviour.

**Request pipeline.** Every chat request runs the same steps, in this order.
Before any of them, the request body is validated at the API boundary
(non-blank model, at least one message, only the roles the gateway can
route, content or tool calls on every message, temperature within 0-2,
positive `max_tokens`, and `tool_choice` only alongside tools): a
malformed request is rejected with 422 before authentication, so it
consumes no rate-limit budget, triggers no fallback attempt, and writes
no audit row, instead of failing at the provider where it would look
like a provider outage.

0. **Authenticate** (per-tenant API key). A caller sends
   `Authorization: Bearer <key>`; the key identifies the tenant, so a
   valid key is enough on its own, and an `X-Tenant-ID` header sent
   alongside must name the same tenant. A tenant with no key configured
   still works on the header alone, but once a key is set for a tenant
   the header alone is no longer enough for that tenant. Keys are
   stored only as SHA-256 hashes. Authentication runs first so an
   unauthenticated caller never consumes rate-limit budget or reaches
   a provider.
1. **Rate limit** (Redis fixed window, per tenant, default 60 rpm). Cheap
   and early, so an abusive tenant is stopped before any embedding or
   provider call is paid for. A rejection is a 429 carrying a
   `Retry-After` header read from the window key's TTL, so a client
   knows when the window resets instead of guessing and retrying at
   once; the TTL is read only on the rejection path.
2. **Model allowlist.** The requested model must be in the tenant's
   `allowed_models` list in `tenant_config`, or the request is rejected
   with 403. The check is free — the config is already loaded — so a
   disallowed model is stopped before the gateway spends a database
   read on the cap. An entry matches the model itself or a dated
   variant of it (`claude-3-opus` allows `claude-3-opus-20240229`),
   but never a new model family (`gpt-4` does not allow `gpt-4o`).
   A tenant with no list stored may call any model.
3. **Per-request max_tokens cap.** A tenant with a `max_tokens_limit`
   set in `tenant_config` gets any request asking for more rejected
   with 403; a request that omits `max_tokens` is sent to the provider
   with the limit as its value, so the cap cannot be bypassed by
   leaving the field out. The check is free — the config is already
   loaded — so it runs before the database read for the spend cap.
   A tenant with no limit stored is unaffected.
4. **Daily spend cap.** A tenant with a `daily_spend_limit_usd` set in
   `tenant_config` is rejected with 402 once today's spend in
   `usage_aggregates` reaches the cap. It runs after the rate limit so
   an over-budget tenant cannot hammer the database, and before the
   cache and the provider so no further provider spend can follow.
5. **Prompt injection scan** (pattern list over the messages). Rejected
   requests never reach a provider or the cache.
6. **Tenant scoping.** Tool calls are stripped when the tenant is not
   allowed them, and the tenant's system prompt override is merged in
   front of the caller's system messages, so one tenant's instructions
   can never leak into another tenant's request.
7. **Semantic cache lookup** (non-streaming only, and only for requests
   with no explicit `temperature`, `top_p`, or `stop` and no JSON
   `response_format`). The prompt is embedded
   with `text-embedding-3-small` and compared by cosine similarity
   against stored prompts for the same tenant and the same model; a
   match at 0.95 or above returns the stored response without calling
   a provider. Any failure in the lookup — the embedding call, Redis,
   or a malformed stored entry — is treated as a miss, never an error.
8. **Provider call with fallback.** The model name picks the provider
   (`claude-*` → Anthropic, everything else → OpenAI); Anthropic
   responses are converted to OpenAI shape so clients see one format.
   On a provider error the gateway retries once with a cheaper fallback
   model from a fixed map (e.g. `gpt-4` → `gpt-3.5-turbo`), but only
   when that fallback model is also in the tenant's allowlist — a
   failure never lands a tenant on a model it is not allowed to use.
9. **Audit + cache write.** Token counts, latency, estimated cost,
   cache hits, and the caller's end-user identifier (`user` in the
   request body) are written to PostgreSQL; successful responses are stored
   in the cache, best-effort: a failed cache write never turns a
   successful provider response into an error. A request that fails at
   the provider is audit-logged too, with the error and zero tokens,
   so the dashboard error counts cover provider outages and not only
   streams that died mid-response. The audit write itself is
   best-effort: if it fails, the request keeps the outcome it already
   had instead of erroring over the record of it.

**Tool calling.** `tools` and `tool_choice` are forwarded to the
provider in OpenAI format. For Anthropic they are converted:
function tools become `{name, description, input_schema}`, and
`tool_choice` maps `auto`/`none`/`required`/a named function to
Anthropic's `auto`/`none`/`any`/named-tool form. Anthropic `tool_use`
blocks come back as OpenAI `tool_calls` with `finish_reason:
"tool_calls"`, and multi-turn tool conversations work both ways:
assistant messages carrying `tool_calls` and `tool`-role messages are
converted to Anthropic `tool_use`/`tool_result` blocks, with
consecutive tool results merged into one user message because
Anthropic requires strictly alternating turns. Tool requests skip the
semantic cache — a stored plain-text answer would be wrong for a
request that asked the model to call a tool — and a response that
contains tool calls is never written to the cache.

**Streaming.** `stream: true` returns OpenAI-style SSE chunks ending with
`data: [DONE]`, for both providers — Anthropic stream events are
converted to the same chunk format, including `tool_use` blocks, which
stream as `tool_calls` deltas (`content_block_start` opens one with its
id and name, `input_json_delta` events append fragments of the
arguments JSON). Streams skip the cache (a cached answer is a complete
response, and replaying it would misreport latency and cost). Fallback
only happens before the first event: the gateway opens the provider
stream and pulls its first event before sending any bytes, so a dead
provider still fails cleanly with a 502; once bytes are flowing, the
provider cannot be swapped mid-stream. Usage for the audit row comes
from the provider when it reports it (OpenAI's final chunk with
`stream_options: include_usage`, Anthropic's `message_start` /
`message_delta` events); if a provider reports nothing, the row records
zero tokens, the same convention as a cache hit.

**Decisions and trade-offs.**

- *Two stores on purpose.* PostgreSQL holds the audit log and daily
  usage aggregates because the dashboard needs durable relational
  queries; Redis holds the cache and rate-limit counters because they
  are fast, ephemeral, and TTL-driven. The cache is an optimization,
  not a control, so it fails open: an embedding or Redis failure on
  lookup is a miss and degrades to a plain provider call, and a failed
  store after a successful response is logged and skipped. Rate
  limiting is the opposite — a control, so it fails closed, which is
  why the readiness probe reports not-ready when Redis is down. A
  cache outage should cost money, not correctness or availability.
- *Similarity threshold 0.95, index capped at 500 entries.* The
  threshold is deliberately high — a wrong cached answer costs more
  than a provider call saves. The index is a linear scan, which is
  fine at 500 entries; past that it needs a real vector index.
- *The cache is scoped to tenant and model.* A prompt alone does not
  identify a reusable answer, so an entry only hits for the tenant
  that produced it and the model that actually ran. A fallback
  response is stored under the fallback model, so it is never served
  to a request that asked for the primary model, and one tenant's
  cached answer is never served to another. Scoping costs some hit
  rate — the same prompt on two models is two entries — and that is
  the right trade: serving the wrong model's answer is a correctness
  bug, not a saving. Entries written before scoping carry no tenant
  or model and never match; they age out with the index TTL.
- *Sampling controls are forwarded, and they bypass the cache.*
  `temperature`, `top_p`, and `stop` reach the provider (`stop` becomes
  Anthropic's `stop_sequences`; a single string is normalized to a
  one-item list at the boundary, at most four sequences). A request
  that sets any of them skips the semantic cache in both directions:
  the stored answer was produced under the provider defaults, so
  serving it would ignore the caller's sampling and could return text
  past a stop sequence, and storing a stopped or re-sampled answer
  would hand it to a later default caller. The cost is hit rate on
  tuned requests; the alternative is silently not honouring the
  controls, which is how they behaved before they were wired through.
- *Structured output is forwarded, never faked.* `response_format`
  (`json_object`, or `json_schema` with a name and schema) reaches
  OpenAI on the regular, fallback, and streaming paths, and such
  requests skip the semantic cache in both directions: a stored
  plain-text answer is not the JSON the caller asked for, and storing
  the JSON would hand it to a later caller who asked for text. `text`
  is the provider default and normalizes to unset. Anthropic has no
  equivalent control, so a JSON format on a `claude-*` model is
  rejected with 422 at the boundary instead of being approximated
  with a prompt instruction that promises a structure nothing
  enforces. The fallback map never crosses providers, so a format
  accepted for the requested model stays valid for its fallback.
- *Fixed-window rate limiting, not sliding window.* Simpler to explain
  and to test; the known weakness is a burst straddling a window
  boundary. The window key's TTL doubles as the `Retry-After` value on
  a 429, clamped to the window length; a counter found with no expiry
  gets one set on the spot, because it would otherwise never reset.
- *Estimated, not exact, cost.* Prices are a hardcoded per-1K-token
  table, so cost figures are approximate and go stale when providers
  reprice. Good enough for a dashboard; not a billing source.
- *Keys authenticate the tenant; the header only scopes it.* A bearer
  API key proves which tenant is calling, and a tenant with a key set
  cannot be called on the `X-Tenant-ID` header alone. Keys are stored
  as SHA-256 hashes, never plaintext, and the hash is what the
  database looks up — the gateway never sees a stored key in the clear.
- *One key per tenant, enforced once set.* A tenant with no key still
  works on the header alone, so local development needs no setup; but
  that also means a keyless tenant is only as safe as the secrecy of
  its tenant id. Keys are single per tenant with no rotation or expiry
  built in — rotate by issuing a new key and updating the stored hash.
- *Model allowlist is per tenant, and the fallback respects it.* A
  tenant's `allowed_models` is the set of models the operator approved
  for that tenant; a request for anything else is rejected with 403
  before any provider spend. Entries match by family prefix, so the
  list can name `claude-3-opus` without tracking every dated release,
  and the fallback map is gated the same way, so a provider failure
  cannot quietly move a tenant onto a model it is not allowed to use.
  A tenant with no list stored is unrestricted, which keeps local
  development working without setup. Change a tenant's list with:
  `UPDATE tenant_config SET allowed_models = ARRAY['gpt-3.5-turbo']
  WHERE tenant_id = 'acme';`
- *Per-request max_tokens cap is a ceiling, not a default.* A tenant
  with no `max_tokens_limit` set is never capped. When set, a request
  asking for more is rejected with 403, and a request that omits
  `max_tokens` is sent to the provider with the limit as its value —
  otherwise the cap could be bypassed by leaving the field out and
  letting the provider run to its own default. The cap bounds one
  request's completion, not a tenant's total usage; the daily spend
  cap is what bounds the day. Set it with:
  `UPDATE tenant_config SET max_tokens_limit = 1000 WHERE tenant_id = 'acme';`
  and clear it with `NULL`.
- *Daily spend cap is a daily on/off switch, not a budget ledger.* A
  tenant with no `daily_spend_limit_usd` set is never capped. When set,
  the gateway rejects the tenant's requests with 402 for the rest of
  the day once today's spend reaches the cap — including requests that
  would have hit the cache, because the check runs in the pre-flight
  before the cache lookup. Spend is read from `usage_aggregates`, which
  the audit logger updates per request, so the figure lags at most one
  request behind reality. Set or raise a cap with:
  `UPDATE tenant_config SET daily_spend_limit_usd = 10.00 WHERE tenant_id = 'acme';`
  and clear it with `NULL`. The cap is per calendar day (server date)
  and resets automatically at midnight; there is no monthly cap.
- *One audit row per request, final outcome only.* A request that
  fails at the provider (including a stream that never opens) writes
  one audit row with the error, zero tokens, and the model attempted
  last — the fallback model when one was tried, the same convention
  as a fallback success. Logging every attempt instead would count
  one client request as two in the usage aggregates. The write is
  best-effort on every path, not only the failure path: a failure to
  write the row never replaces the provider's 502 with a different
  error, and never discards a response the provider already produced
  and was paid for — erroring there would make the caller retry and
  pay for a second call to replace an answer it never received. The
  same holds for a cache hit and for a finished stream, whose closing
  `[DONE]` is not replaced by an audit error. A failed write is
  logged as a warning, and the usage aggregates and daily spend
  figure lag until writes succeed again; that is the smaller harm,
  and a database down outright never reaches this point, because
  authentication reads it in the pre-flight and readiness reports
  not-ready.
- *The end-user identifier is recorded, not trusted.* A caller may
  send OpenAI's `user` field naming its own end user; the gateway
  forwards it to the provider (`user` on OpenAI, `metadata.user_id`
  on Anthropic) and writes it to the audit row's `user_id` column on
  every path — provider success, cache hit, provider failure, and
  finished stream — so a tenant can attribute usage and errors to
  its own users. It scopes nothing: tenant isolation and the cache
  stay keyed by tenant, because the identifier is caller-supplied
  and only as trustworthy as the tenant itself. A blank value means
  unset, and one longer than the audit column (255 characters) is
  rejected with 422 at the boundary rather than failing the audit
  write after a paid provider call.
- *Dashboard auth is one shared admin key.* Set `GATEWAY_ADMIN_KEY`
  and every dashboard request must carry it as an `X-Admin-Key`
  header; the check runs before any database query, so a rejected
  caller learns nothing about the tables. With no key set the
  dashboard stays open for local development. One shared secret means
  no per-user accounts and no audit of who viewed the dashboard —
  rotate it by restarting with a new value.
- *Liveness and readiness are separate probes.* `GET /health` only
  proves the process is up, so an orchestrator never restarts the
  gateway because a dependency is down. `GET /health/ready` pings
  PostgreSQL (`SELECT 1`) and Redis (`PING`) with a two-second timeout
  each and returns 503 with a per-dependency status when either fails:
  both sit on the serving path (auth and audit read PostgreSQL, rate
  limiting reads Redis), so either one down means chat requests would
  fail and traffic should go elsewhere. The response carries no error
  detail, which could otherwise leak connection strings.
- *Errors on the /v1 surface use the OpenAI shape.* Clients code
  against the gateway as an OpenAI-compatible endpoint, so they parse
  failures as `{"error": {"message", "type", "code", "param"}}`, not
  FastAPI's default `{"detail": ...}` — with the default body, every
  rejection the gateway raises itself (bad key, rate limit,
  disallowed model, spend cap, provider failure) would reach such a
  client as an empty error. Each status maps to a type and code a
  client can branch on (`429` → `rate_limit_error` /
  `rate_limit_exceeded`, keeping its `Retry-After` header; `502` →
  `api_error` / `provider_error`), a validation failure names the
  offending field as `param`, and an unhandled error returns a plain
  500 in the same shape with the exception text kept in the log, where
  a connection string cannot leak to the caller. The dashboard and
  health routes are the gateway's own interface, not an OpenAI one,
  so they keep the default body.
- *The model list answers for the calling tenant.* OpenAI-compatible
  clients ask `GET /v1/models` what they may call before calling it,
  so a tenant with an `allowed_models` list sees exactly that list
  (an empty list sees none), and only an unrestricted tenant sees
  the gateway's known catalog. Advertising a model the allowlist
  would reject with 403 would just move the failure to the first
  chat request. The catalog is derived from the providers' cost
  tables rather than a second hand-maintained list, so pricing a
  model lists it and the two cannot drift apart. Both model
  endpoints authenticate exactly like chat, so an allowlist is never
  public, but they take no rate-limit budget and write no audit
  row: they read the tenant's own config and spend nothing at a
  provider. `GET /v1/models/{id}` returns a model the tenant may
  call — including a dated variant of a listed family — and a 404
  in the OpenAI shape for anything else. Entries carry `created: 0`
  because the gateway does not track provider release dates and an
  invented timestamp would be worse than a placeholder.

**Limitations.** The injection scanner is a pattern list, not a
classifier, and will miss novel phrasings.

## Structure

```
llm-gateway/
├── app/
│   ├── main.py              # FastAPI app
│   ├── proxy.py             # Core proxy logic + provider routing
│   ├── providers/
│   │   ├── openai_provider.py
│   │   └── anthropic_provider.py
│   ├── cache/
│   │   ├── semantic_cache.py
│   │   └── redis_client.py
│   ├── security/
│   │   ├── admin_auth.py        # dashboard admin-key authentication
│   │   ├── api_keys.py          # per-tenant API-key authentication
│   │   ├── injection_scanner.py
│   │   ├── permissions.py       # tool permissions + model allowlist + max_tokens cap
│   │   └── prompt_isolation.py
│   ├── observability/
│   │   ├── audit_logger.py
│   │   ├── usage_tracker.py   # daily spend cap + cost tracking helpers
│   │   └── dashboard.py
│   ├── rate_limiter.py
│   ├── errors.py            # OpenAI-shaped error body for the /v1 surface
│   ├── model_catalog.py     # tenant-scoped model list for GET /v1/models
│   ├── fallback.py
│   ├── schemas.py
│   └── db.py
├── db/
│   └── init.sql
├── tests/
│   ├── conftest.py            # in-memory fake Redis + fixtures
│   ├── test_admin_auth.py     # dashboard admin key: open/401 paths, DB untouched on reject
│   ├── test_api_keys.py       # API-key auth: hashing, bearer parsing, 401 paths
│   ├── test_cache.py          # semantic cache (tenant/model scoping, failure degradation) + cosine similarity + Redis helpers
│   ├── test_dashboard.py      # dashboard endpoints with a fake pool
│   ├── test_error_format.py   # OpenAI-shaped /v1 errors, dashboard body unchanged
│   ├── test_fallback.py       # fallback mapping + provider routing
│   ├── test_health.py         # liveness/readiness probes + dependency pings
│   ├── test_injection_scanner.py
│   ├── test_max_tokens_limit.py  # per-tenant max_tokens cap: 403 over the limit, limit applied when omitted
│   ├── test_models.py        # tenant-scoped model list/retrieve, auth, shaped 404
│   ├── test_model_allowlist.py  # allowlist: matching, 403 in pre-flight, fallback gating
│   ├── test_providers.py      # provider conversion, cost estimates, client setup
│   ├── test_proxy.py          # proxy flow with providers/DB mocked
│   ├── test_rate_limiter.py
│   ├── test_response_format.py  # response_format: validation, forwarding, cache bypass, Anthropic rejection
│   ├── test_sampling_params.py  # top_p/stop forwarding, validation, cache bypass
│   ├── test_schemas.py        # request validation at the API boundary, 422 before the handler
│   ├── test_spend_cap.py    # daily spend cap: unit, DB read, pre-flight 402
│   ├── test_streaming.py      # SSE streaming + fallback before first chunk
│   ├── test_tenant_scoping.py # tool permissions + system prompt isolation
│   ├── test_tools.py          # tool calling: conversion, forwarding, cache rules, streaming tool_use
│   └── test_user_id.py        # end-user identifier: validation, provider forwarding, audit rows
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Issuing API keys

A tenant works without a key until one is set; once set, the key is
required for that tenant. Generate the stored hash and save it — the
key itself is never stored:

```bash
python -m app.security.api_keys <the-new-key>
# prints the SHA-256 hex digest
```

```sql
UPDATE tenant_config SET api_key_hash = '<digest>' WHERE tenant_id = 'acme';
```

Then call with `Authorization: Bearer <the-new-key>`. The key alone
identifies the tenant; `X-Tenant-ID` is optional, and must match the
key's tenant when sent.

## Protecting the dashboard

The dashboard shows usage and cost for every tenant. Set an admin key
and it is required on every dashboard request:

```bash
GATEWAY_ADMIN_KEY=<a-long-random-secret>
```

```bash
curl -H "X-Admin-Key: <a-long-random-secret>" http://localhost:8000/dashboard/usage
```

Without the key set, the dashboard stays open for local development.
A request with a missing or wrong key is rejected with 401 before any
database query runs. `/health` and `/` stay public either way.

## How to run

1. Copy `.env.example` to `.env` and set `OPENAI_API_KEY` (and optionally `ANTHROPIC_API_KEY`).
2. Start dependencies and app:
   ```bash
   docker-compose up -d postgres redis
   # Create DB and run init.sql if needed, then:
   docker-compose up --build app
   ```
   Or run everything: `docker-compose up --build`
3. API: http://localhost:8000  
   - Docs: http://localhost:8000/docs  
   - Chat: `POST /v1/chat/completions` (OpenAI-compatible body; use header `X-Tenant-ID` for tenant, or `Authorization: Bearer <key>` for a tenant with a key set).  
   - Models: `GET /v1/models` and `GET /v1/models/{id}` (same authentication as chat; a tenant with an `allowed_models` list sees exactly that list, an unrestricted tenant sees the known catalog)  
   - Dashboard: `GET /dashboard/usage`, `/dashboard/latency`, `/dashboard/cache`, `/dashboard/errors` (send `X-Admin-Key` when `GATEWAY_ADMIN_KEY` is set)  
   - Probes: `GET /health` (liveness), `GET /health/ready` (readiness: 503 until PostgreSQL and Redis both answer)

## API documentation

Swagger UI: http://localhost:8000/docs

Note: `stream: true` returns server-sent events in OpenAI chunk format,
ending with `data: [DONE]`. Streams are never served from the semantic
cache.

## Tests

323 pytest tests covering structured output (`response_format`
validation, forwarding to OpenAI on the regular and streaming paths,
the cache bypass for JSON formats, and rejection on Anthropic models),
the end-user identifier (`user` validation
and normalization, forwarding to both providers, and the audit row on
the success, cache-hit, failure, and streaming paths), sampling controls (`top_p`/`stop` validation
and normalization, forwarding to both providers, and the cache bypass
for explicit sampling), the tenant-scoped model list (allowlist
exactly as stored, known catalog when unrestricted, dated-variant
retrieve, shaped 404, authentication on both endpoints), the
OpenAI-shaped error body on the /v1
surface (validation failures naming the offending field, 404/405 and
unhandled errors in the same shape with nothing leaked, Retry-After
preserved on a 429, and the dashboard keeping its default body),
request validation at the API boundary
(malformed bodies rejected with 422 before authentication, rate
limiting, or any provider call), the semantic cache (including tenant/model
scoping, so a fallback or another tenant's answer never hits, and
cache failures degrading to a miss or a skipped store instead of an
error),
fallback/provider routing,
the liveness/readiness probes (503 per dependency, ping timeout and
error paths),
the injection scanner, per-tenant rate limiting, per-tenant model
allowlist (matching rules, the 403 in the pre-flight for both the
regular and streaming paths, and fallback gating), per-tenant
max_tokens cap (the 403 over the limit on both paths, the limit
applied when the request omits max_tokens, and no cap configured),
per-tenant daily spend
caps (unit, database read, and the 402 in the pre-flight for both the
regular and streaming paths), API-key authentication
(hashing, bearer parsing, and the 401 paths at the proxy), dashboard
admin-key authentication (open when unset, 401 before any query when
set), the full proxy flow (including audit logging of provider
failures on both paths, and an audit outage never masking the 502,
discarding a paid response or a cache hit, or breaking a finished
stream),
provider response conversion, tenant scoping, tool calling (including
Anthropic conversion and streamed tool_use), and the dashboard
endpoints. They run with **no external services**: Redis is replaced by an in-memory
fake, and the database and provider APIs are mocked, so no API keys are
needed.

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
```

## License

MIT — see [LICENSE](LICENSE).
