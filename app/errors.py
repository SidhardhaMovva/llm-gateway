"""
OpenAI-shaped error responses for the /v1 surface.

Clients code against this gateway as an OpenAI-compatible endpoint, so
they parse failures the OpenAI way: ``{"error": {"message", "type",
"code", "param"}}``. FastAPI's default ``{"detail": ...}`` body would
make every such client report an empty or unknown error for the
rejections the gateway itself raises (bad key, rate limit, disallowed
model, spend cap, provider failure), even though the status code and
message were right.

Only the /v1 surface gets this shape. The dashboard and health routes
are the gateway's own interface, not an OpenAI one, so they keep the
default FastAPI body their callers already read.
"""
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

# Status -> (error type, error code), following the names OpenAI uses
# for the same failures where it has one. The message still carries
# the specifics (which model, how much budget), so the code only has
# to name the class of failure a client might branch on.
_ERROR_KINDS: dict[int, tuple[str, str]] = {
    400: ("invalid_request_error", "invalid_request"),
    401: ("authentication_error", "invalid_api_key"),
    402: ("billing_error", "daily_spend_cap_exceeded"),
    403: ("permission_error", "forbidden"),
    404: ("invalid_request_error", "not_found"),
    405: ("invalid_request_error", "method_not_allowed"),
    422: ("invalid_request_error", "invalid_request"),
    429: ("rate_limit_error", "rate_limit_exceeded"),
    501: ("api_error", "not_implemented"),
    502: ("api_error", "provider_error"),
}


def _is_openai_surface(request: Request) -> bool:
    path = request.url.path
    return path == "/v1" or path.startswith("/v1/")


def openai_error_response(
    status_code: int,
    message: str,
    param: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """One error in the shape OpenAI clients parse.

    Headers pass through untouched, so a 429 keeps the Retry-After
    the rate limiter computed.
    """
    error_type, code = _ERROR_KINDS.get(
        status_code,
        ("api_error" if status_code >= 500 else "invalid_request_error",
         "api_error" if status_code >= 500 else "invalid_request"),
    )
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
        headers=headers,
    )


async def _http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    if not _is_openai_surface(request):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers,
        )
    message = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return openai_error_response(exc.status_code, message, headers=exc.headers)


async def _validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    if not _is_openai_surface(request):
        return JSONResponse(status_code=422, content={"detail": exc.errors()})
    # Name the first offending field as the param, the way OpenAI
    # points at the field a client has to fix, and keep every error
    # in the message so nothing the validator found is hidden.
    parts: list[str] = []
    param: str | None = None
    for error in exc.errors():
        field = ".".join(str(p) for p in error["loc"] if p != "body") or None
        if param is None:
            param = field
        text = error["msg"].removeprefix("Value error, ")
        parts.append(f"{field}: {text}" if field else text)
    return openai_error_response(422, "; ".join(parts), param=param)


async def _unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    # The exception text can carry connection strings or provider
    # internals, so it goes to the log, never to the caller.
    logger.exception("Unhandled error on %s", request.url.path)
    if not _is_openai_surface(request):
        return JSONResponse(
            status_code=500, content={"detail": "Internal Server Error"}
        )
    return openai_error_response(500, "Internal server error")


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)
    app.add_exception_handler(
        RequestValidationError, _validation_exception_handler
    )
    app.add_exception_handler(Exception, _unhandled_exception_handler)
