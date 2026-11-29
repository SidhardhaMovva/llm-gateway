"""
FastAPI app: proxy endpoint + dashboard routes.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.proxy import proxy_chat, open_chat_stream, stream_chat_response
from app.observability.dashboard import router as dashboard_router
from app.db import init_db, close_db
from app.cache.redis_client import close_redis
from app.schemas import ChatRequest


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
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


@app.get("/health")
async def health():
    return {"status": "ok"}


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


@app.get("/")
async def root():
    return {
        "service": "LLM Gateway",
        "docs": "/docs",
        "health": "/health",
        "chat": "POST /v1/chat/completions",
        "dashboard": "/dashboard/usage | /dashboard/latency | /dashboard/cache | /dashboard/errors",
    }
