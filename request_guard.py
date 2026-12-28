"""Checks that run before a request body is read.

FastAPI reads and parses the whole body before it resolves dependencies, so an
auth dependency alone lets an anonymous caller fill memory. This middleware
authenticates internal routes first and caps every body.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Awaitable, Callable, Optional

import structlog
from fastapi import HTTPException, Request
from google.auth import exceptions as google_exceptions
from google.auth.transport import requests as google_requests
from starlette.responses import JSONResponse
from starlette.routing import Match

logger = structlog.get_logger(__name__)

# The largest legitimate bodies: an assistant run with history and tool results,
# and an MCP chapter write (100,000 characters, JSON-escaped).
INTERNAL_BODY_LIMIT = 4 * 1024 * 1024
MCP_BODY_LIMIT = 1024 * 1024
DEFAULT_BODY_LIMIT = 64 * 1024

CERT_FETCH_TIMEOUT_SECONDS = 5
CERT_DEFAULT_TTL_SECONDS = 300
CERT_MAX_TTL_SECONDS = 24 * 3600
CERT_FAILURE_TTL_SECONDS = 5


class CachedCertsRequest:
    """A google-auth transport that caches signing certificates per URL.

    google-auth fetches them on every verification, so without this any made-up
    bearer token costs an outbound request. Failures are cached briefly for the
    same reason. Only certificate GETs go through this object.
    """

    def __init__(
        self,
        transport: Optional[Callable[..., Any]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._transport = transport or google_requests.Request()
        self._clock = clock
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, Any]] = {}

    def __call__(self, url: str, method: str = "GET", **_kwargs: Any) -> Any:
        with self._lock:
            entry = self._cache.get(url)
            if entry is None or self._clock() >= entry[0]:
                entry = self._fetch(url, method)
                self._cache[url] = entry
        if entry[1] is None:
            raise google_exceptions.TransportError("signing certificates unavailable")
        return entry[1]

    def _fetch(self, url: str, method: str) -> tuple[float, Any]:
        try:
            response = self._transport(
                url, method=method, timeout=CERT_FETCH_TIMEOUT_SECONDS
            )
        except Exception as exc:
            logger.warning("cert_fetch_failed", error_type=type(exc).__name__)
            return self._clock() + CERT_FAILURE_TTL_SECONDS, None
        ttl = CERT_FAILURE_TTL_SECONDS
        if response.status == 200:
            headers = {k.lower(): v for k, v in dict(response.headers).items()}
            match = re.search(r"max-age=(\d+)", headers.get("cache-control", ""))
            ttl = int(match[1]) if match else CERT_DEFAULT_TTL_SECONDS
            ttl = min(ttl, CERT_MAX_TTL_SECONDS)
        return self._clock() + ttl, response


def _error(status: int, code: str, message: str, details: Any = None) -> JSONResponse:
    return JSONResponse(
        {
            "success": False,
            "data": None,
            "error": {"code": code, "message": message, "details": details},
        },
        status_code=status,
    )


class RequestGuardMiddleware:
    """Authenticate internal routes, then bound the body, then call the app."""

    def __init__(
        self, app: Any, *, verify_internal: Callable[[Request], Awaitable[None]]
    ) -> None:
        self._app = app
        self._verify_internal = verify_internal

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["method"] == "OPTIONS":
            await self._app(scope, receive, send)
            return

        request = Request(scope)
        internal = any(
            route.matches(scope)[0] is not Match.NONE
            for route in request.app.state.internal_routes
        )
        if internal:
            try:
                await self._verify_internal(request)
            except HTTPException as exc:
                detail: dict[str, Any] = (
                    exc.detail if isinstance(exc.detail, dict) else {}
                )
                response = _error(
                    exc.status_code,
                    detail.get("code", "HTTP_ERROR"),
                    detail.get("message", "Request refused"),
                )
                await response(scope, receive, send)
                return
            request.state.internal_caller_verified = True

        if scope["method"] in ("GET", "HEAD"):
            await self._app(scope, receive, send)
            return

        limit = DEFAULT_BODY_LIMIT
        if internal:
            limit = INTERNAL_BODY_LIMIT
        elif scope["path"].rstrip("/") == "/mcp":
            limit = MCP_BODY_LIMIT

        messages = await _read_body(request, receive, limit)
        if messages is None:
            logger.warning("request_body_too_large", path=scope["path"], limit=limit)
            response = _error(413, "PAYLOAD_TOO_LARGE", "Request body too large")
            await response(scope, receive, send)
            return

        async def replay():
            return messages.pop(0) if messages else await receive()

        await self._app(scope, replay, send)


async def _read_body(request: Request, receive, limit: int) -> Optional[list]:
    """Every body message, or None once the body is known to exceed the limit."""
    declared = request.headers.get("content-length")
    if declared is not None and (not declared.isdigit() or int(declared) > limit):
        return None
    messages, size = [], 0
    while True:
        message = await receive()
        messages.append(message)
        if message["type"] != "http.request":
            return messages
        size += len(message.get("body", b""))
        if size > limit:
            return None
        if not message.get("more_body", False):
            return messages
