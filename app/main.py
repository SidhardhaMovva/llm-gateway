"""
FastAPI app: proxy endpoint + dashboard routes.
"""
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.errors import register_error_handlers
from app.model_catalog import get_model_for_tenant, list_models_for_tenant
from app.proxy import proxy_chat, open_chat_stream, stream_chat_response
from app.security.api_keys import authenticate_request
from app.observability.dashboard import router as dashboard_router
from app.db import init_db, close_db, ping_db
from app.cache.redis_client import close_redis, get_redis, ping_redis
from app.schemas import ChatRequest


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    # Create the Redis client at startup too, so the readiness probe
    # has something to ping before the first chat request arrives.
    # Creating the client does not connect; the ping does.
    await get_redis()
    yield
    await close_db()
    await close_redis()


app = FastAPI(
    title="LLM Gateway",
    description="API proxy with semantic caching, rate limiting, and observability",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(dashboard_router)

# /v1 errors use the OpenAI error shape clients parse; the dashboard
# and health routes keep FastAPI's default body. See app/errors.py.
register_error_handlers(app)


@app.get("/health")
async def health():
    """Liveness: the process is up. Deliberately checks nothing else,
    so an orchestrator does not restart the gateway just because a
    dependency is down; that is what /health/ready reports."""
    return {"status": "ok"}


@app.get("/health/ready")
async def health_ready():
    """Readiness: PostgreSQL and Redis both answer within a timeout.

    Both are on the serving path — auth and the audit log read
    PostgreSQL, rate limiting reads Redis — so either one down means
    chat requests would fail. Returns 503 with a per-dependency status
    (no error detail, which could carry connection strings) so a load
    balancer can stop sending traffic until both recover.
    """
    db_ok, redis_ok = await asyncio.gather(ping_db(), ping_redis())
    checks = {
        "postgres": "ok" if db_ok else "error",
        "redis": "ok" if redis_ok else "error",
    }
    if db_ok and redis_ok:
        return {"status": "ready", "checks": checks}
    return JSONResponse(
        status_code=503, content={"status": "not_ready", "checks": checks}
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, body: ChatRequest):
    """OpenAI-compatible chat completion endpoint. Use X-Tenant-ID header for tenant.

    With "stream": true the response is server-sent events in OpenAI chunk
    format, ending with `data: [DONE]`; otherwise a single JSON object.
    """
    if body.stream:
        session = await open_chat_stream(request, body.model_dump())
        return StreamingResponse(
            stream_chat_response(session), media_type="text/event-stream"
        )
    return await proxy_chat(request, body.model_dump())


@app.get("/v1/models")
async def list_models(request: Request):
    """Models the calling tenant may use, in OpenAI list shape.

    Authenticated exactly like the chat endpoint, so a tenant's
    allowlist is never public and a keyed tenant cannot be listed on
    the header alone. No rate limit, spend check, or audit row: this
    reads the tenant's own config and spends nothing at a provider,
    so there is no budget to protect and no usage to record.
    """
    auth = await authenticate_request(request)
    return {"object": "list", "data": list_models_for_tenant(auth.config)}


@app.get("/v1/models/{model_id}")
async def retrieve_model(request: Request, model_id: str):
    """One model the calling tenant may use, or a 404 in OpenAI shape."""
    auth = await authenticate_request(request)
    entry = get_model_for_tenant(auth.config, model_id)
    if entry is None:
        raise HTTPException(
            status_code=404, detail=f"The model '{model_id}' does not exist"
        )
    return entry


@app.get("/")
async def root():
    return {
        "service": "LLM Gateway",
        "docs": "/docs",
        "health": "/health",
        "ready": "/health/ready",
        "chat": "POST /v1/chat/completions",
        "models": "GET /v1/models",
        "dashboard": "/dashboard/usage | /dashboard/latency | /dashboard/cache | /dashboard/errors",
    }
