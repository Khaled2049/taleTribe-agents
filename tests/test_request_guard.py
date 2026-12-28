"""Anonymous callers must be refused before their body is read, cheaply."""

import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import anyio
import httpx
import pytest

os.environ.setdefault("CREDIT_PROXY_URL", "http://localhost:8080")
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "test-project")
os.environ.setdefault("MAX_REQUESTS_PER_MINUTE_PER_USER", "1000")
os.environ.setdefault("ENABLE_LOCAL_IMAGE_GENERATION", "false")

import server
from request_guard import (
    DEFAULT_BODY_LIMIT,
    INTERNAL_BODY_LIMIT,
    CachedCertsRequest,
)

TRUSTED_SA = "trusted@project.iam.gserviceaccount.com"
AGENT_URL = "https://agents.example.run.app"
VERIFY = "server.google_id_token.verify_oauth2_token"


@pytest.fixture
def secured(monkeypatch):
    monkeypatch.setattr(server.app.state, "oidc_audience", AGENT_URL)
    monkeypatch.setattr(server.app.state, "allowed_callers", frozenset({TRUSTED_SA}))
    return server.app


async def call(app, path, *, headers=(), chunks=(b"{}",), method="POST"):
    """Drive the ASGI app directly and count the body chunks it consumed."""
    pending, sent, read = list(chunks), [], 0

    async def receive():
        nonlocal read
        if not pending:
            return {"type": "http.disconnect"}
        read += 1
        body = pending.pop(0)
        return {"type": "http.request", "body": body, "more_body": bool(pending)}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "https",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), *headers],
        "client": ("203.0.113.9", 1),
        "server": ("test", 443),
    }
    await app(scope, receive, send)
    body = b"".join(m.get("body", b"") for m in sent)
    return sent[0]["status"], body, read


def test_every_internal_route_is_guarded():
    paths = {route.path for route in server.app.state.internal_routes}
    assert {
        "/agent/execute",
        "/credits/balance",
        "/ai/providers",
        "/ai/providers/validate",
        "/assistant/run",
        "/voice-learning/pass",
    } <= paths


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/agent/execute", "/assistant/run"])
async def test_missing_credentials_are_refused_without_reading_the_body(secured, path):
    status, body, read = await call(secured, path, chunks=[b"x" * 1024] * 50)
    assert (status, read) == (401, 0)
    assert json.loads(body)["error"]["code"] == "UNAUTHORIZED"


@pytest.mark.asyncio
async def test_authorized_body_reaches_the_route(secured):
    auth = [(b"authorization", b"Bearer good")]
    with patch(VERIFY, return_value={"email": TRUSTED_SA}) as verify:
        status, body, _ = await call(
            secured, "/agent/execute", headers=auth, chunks=[b'{"action":', b'"no"}']
        )
    assert status == 422
    assert json.loads(body)["error"]["code"] == "VALIDATION_ERROR"
    assert verify.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,limit",
    [("/agent/execute", INTERNAL_BODY_LIMIT), ("/oauth/complete", DEFAULT_BODY_LIMIT)],
)
async def test_oversized_bodies_are_refused(secured, path, limit):
    auth = (b"authorization", b"Bearer good")
    with patch(VERIFY, return_value={"email": TRUSTED_SA}):
        declared = (b"content-length", str(limit + 1).encode())
        status, _, read = await call(secured, path, headers=[auth, declared])
        assert (status, read) == (413, 0)
        # No declared length: stop as soon as the limit is crossed.
        chunk = b"x" * (limit // 2 + 1)
        status, _, read = await call(secured, path, headers=[auth], chunks=[chunk] * 9)
        assert (status, read) == (413, 2)


@pytest.mark.asyncio
async def test_token_verification_does_not_block_the_event_loop(secured):
    loop_thread, seen = threading.get_ident(), []

    def slow(*_args, **_kwargs):
        seen.append(threading.get_ident())
        time.sleep(0.2)
        raise ValueError("bad token")

    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await anyio.sleep(0.01)
            ticks += 1

    with patch(VERIFY, side_effect=slow):
        async with anyio.create_task_group() as group:
            group.start_soon(tick)
            status, _, _ = await call(
                secured, "/agent/execute", headers=[(b"authorization", b"Bearer bad")]
            )
            group.cancel_scope.cancel()
    assert status == 401
    assert seen and loop_thread not in seen
    assert ticks >= 5


class FakeTransport:
    def __init__(self, status=200, headers=None, error=None):
        self.calls, self.error = 0, error
        self.response = SimpleNamespace(
            status=status,
            data=b"{}",
            headers=headers or {"cache-control": "public, max-age=600"},
        )

    def __call__(self, url, method="GET", **kwargs):
        self.calls += 1
        self.timeout = kwargs.get("timeout")
        time.sleep(0.01)
        if self.error:
            raise self.error
        return self.response


def test_signing_certificates_are_cached_until_they_expire():
    now = [0.0]
    transport = FakeTransport()
    request = CachedCertsRequest(transport, clock=lambda: now[0])
    for _ in range(5):
        assert request("https://certs", method="GET").status == 200
    assert transport.calls == 1
    assert transport.timeout <= 10
    request("https://other")
    assert transport.calls == 2
    now[0] = 601
    request("https://certs")
    assert transport.calls == 3


def test_concurrent_verifications_share_one_fetch():
    transport = FakeTransport()
    request = CachedCertsRequest(transport)
    threads = [
        threading.Thread(target=request, args=("https://certs",)) for _ in range(20)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert transport.calls == 1


@pytest.mark.parametrize(
    "transport", [FakeTransport(error=OSError("down")), FakeTransport(status=503)]
)
def test_a_failed_fetch_is_not_repeated_for_every_caller(transport):
    now = [0.0]
    request = CachedCertsRequest(transport, clock=lambda: now[0])
    for _ in range(5):
        try:
            assert request("https://certs").status == 503
        except Exception:
            assert transport.error
    assert transport.calls == 1
    now[0] = 60
    try:
        request("https://certs")
    except Exception:
        pass
    assert transport.calls == 2
