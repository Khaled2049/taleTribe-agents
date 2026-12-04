"""Tests for creditProxy HTTP error classification and retry bounds.

Covers the classification gaps found while debugging a real prod incident
(a 402 from a credit reservation failure wasn't being classified as
InsufficientCreditsError) and the retry policy that guards against
retrying non-idempotent / non-retryable failures forever.
"""

import asyncio
import json
import os

import httpx
import pytest

os.environ.setdefault("CREDIT_PROXY_URL", "http://localhost:8080")
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "test-project")

from agents.storyAgent.llm_provider import (  # noqa: E402
    ACTION_FEATURES,
    USAGE_FEATURES,
    BackendUnavailableError,
    BillingCommitError,
    CreditProxyProvider,
    InsufficientCreditsError,
    InvalidRequestError,
    LLMTimeoutError,
    ModelNotAvailableError,
    ProviderAuthError,
    ProviderNotFoundError,
    RateLimitedError,
    _byok_config,
    _classify_http_error,
    _firebase_token,
    _selected_model,
    _usage_feature,
)

# --- _classify_http_error ----------------------------------------------------


class TestClassifyHttpError:

    def test_insufficient_credits_body_text_also_matches(self):
        # Fallback path for any caller that DOES echo the reason in the body.
        err = _classify_http_error(500, "insufficient credits", None)
        assert isinstance(err, InsufficientCreditsError)

    def test_401_is_provider_auth_error(self):
        err = _classify_http_error(401, "generation failed (ref llm_1)", None)
        assert isinstance(err, ProviderAuthError)

    def test_403_is_provider_auth_error(self):
        err = _classify_http_error(
            403, "user_id does not match firebase identity", None
        )
        assert isinstance(err, ProviderAuthError)

    def test_404_with_model_config_is_provider_not_found(self):
        err = _classify_http_error(
            404,
            "generation failed (ref llm_2)",
            {"provider": "openai", "model": "gpt-9"},
        )
        assert isinstance(err, ProviderNotFoundError)
        assert err.provider == "openai"
        assert err.model == "gpt-9"

    def test_404_without_model_config_is_backend_unavailable(self):
        err = _classify_http_error(404, "not found", None)
        assert isinstance(err, BackendUnavailableError)


# --- retry policy shape (no network involved) --------------------------------


# --- retry behavior against a mocked transport --------------------------------


def _provider_with_transport(
    handler: "httpx.MockTransport | callable",
) -> CreditProxyProvider:
    provider = CreditProxyProvider(base_url="http://creditproxy.test")
    transport = (
        handler
        if isinstance(handler, httpx.MockTransport)
        else httpx.MockTransport(handler)
    )
    provider._client = httpx.AsyncClient(transport=transport)
    return provider


@pytest.fixture(autouse=True)
def _no_real_gcp_metadata_call(monkeypatch):
    """CreditProxyProvider probes the GCE metadata server on every call; keep
    tests hermetic and fast by short-circuiting it like local dev would see."""

    async def fake_token(_audience: str) -> str:
        return ""

    monkeypatch.setattr(
        "agents.storyAgent.llm_provider._gcp_id_token_async", fake_token
    )


@pytest.fixture(autouse=True)
def _fast_retries(monkeypatch):
    """Skip real backoff sleeps so retry tests run in milliseconds, not seconds."""

    async def fast_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)


@pytest.mark.asyncio
async def test_retries_on_backend_unavailable_up_to_three_attempts():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, text="usage service unreachable")

    provider = _provider_with_transport(handler)
    with pytest.raises(BackendUnavailableError):
        await provider.generate_content_async("hello")
    assert calls == 3


@pytest.mark.asyncio
async def test_recovers_after_transient_failure_within_retry_budget():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 2:
            return httpx.Response(503, text="temporarily down")
        return httpx.Response(200, json={"response": {"output": "hello world"}})

    provider = _provider_with_transport(handler)
    result = await provider.generate_content_async("hello")
    assert result == "hello world"
    assert calls == 2


@pytest.mark.asyncio
async def test_network_error_is_retried_as_backend_unavailable():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("connection refused", request=request)

    provider = _provider_with_transport(handler)
    with pytest.raises(BackendUnavailableError):
        await provider.generate_content_async("hello")
    assert calls == 3


@pytest.mark.asyncio
async def test_timeout_is_not_retried():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out", request=request)

    provider = _provider_with_transport(handler)
    with pytest.raises(LLMTimeoutError):
        await provider.generate_content_async("hello")
    assert calls == 1


@pytest.mark.asyncio
async def test_insufficient_credits_is_not_retried():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(402, text="unable to reserve credits (ref req_1)")

    provider = _provider_with_transport(handler)
    with pytest.raises(InsufficientCreditsError):
        await provider.generate_content_async("hello")
    assert calls == 1


@pytest.mark.asyncio
async def test_billing_commit_error_is_never_retried():
    """A 409 must never be retried: the LLM call already succeeded upstream,
    so retrying would generate (and pay for) new content and reserve credits
    a second time on top of an already-failed billing commit."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(409, text="commit reservation failed (ref req_2)")

    provider = _provider_with_transport(handler)
    with pytest.raises(BillingCommitError):
        await provider.generate_content_async("hello")
    assert calls == 1


@pytest.mark.asyncio
async def test_invalid_request_is_not_retried():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, text="prompt must be <= 8000 characters")

    provider = _provider_with_transport(handler)
    with pytest.raises(InvalidRequestError):
        await provider.generate_content_async("hello")
    assert calls == 1


@pytest.mark.asyncio
async def test_rate_limited_is_not_retried():
    """429s are surfaced immediately rather than retried blindly — retrying
    without a real Retry-After signal risks compounding provider throttling."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, text="rate limit exceeded")

    provider = _provider_with_transport(handler)
    with pytest.raises(RateLimitedError):
        await provider.generate_content_async("hello")
    assert calls == 1


# --- credit balance / purchase ------------------------------------------------


@pytest.mark.asyncio
async def test_get_balance_returns_usage_payload():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v1/users/user123/balance"
        assert request.headers.get("X-Firebase-Token") == "fb-token"
        return httpx.Response(
            200, json={"user_id": "user123", "available_credits": 1749}
        )

    provider = _provider_with_transport(handler)
    data = await provider.get_balance("user123", firebase_token="fb-token")
    assert data["available_credits"] == 1749


@pytest.mark.asyncio
async def test_get_balance_maps_5xx_to_backend_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="usage down")

    provider = _provider_with_transport(handler)
    with pytest.raises(BackendUnavailableError):
        await provider.get_balance("user123")


@pytest.mark.asyncio
async def test_get_provider_catalog_forwards_auth_and_returns_catalog():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v1/providers"
        assert request.headers.get("X-Firebase-Token") == "fb-token"
        return httpx.Response(
            200,
            json={"version": 1, "providers": [{"id": "gemini", "models": []}]},
        )

    provider = _provider_with_transport(handler)
    data = await provider.get_provider_catalog(firebase_token="fb-token")
    assert data["providers"][0]["id"] == "gemini"


@pytest.mark.asyncio
async def test_validate_provider_posts_key_without_logging_or_transforming_it():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1/providers/validate"
        assert body == {
            "user_id": "user123",
            "provider": "anthropic",
            "api_key": "secret-key",
            "model": "claude-sonnet-4-6",
        }
        return httpx.Response(
            200,
            json={"valid": True, "provider": "anthropic", "model": "claude-sonnet-4-6"},
        )

    provider = _provider_with_transport(handler)
    data = await provider.validate_provider(
        "user123", "anthropic", "secret-key", "claude-sonnet-4-6"
    )
    assert data["valid"] is True


@pytest.mark.asyncio
async def test_purchase_credits_posts_amount_and_returns_new_balance():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/credits/purchase"
        import json as _json

        body = _json.loads(request.content)
        assert body == {"user_id": "user123", "credits": 10000}
        return httpx.Response(
            200,
            json={
                "user_id": "user123",
                "purchased_credits": 10000,
                "available_credits": 11749,
            },
        )

    provider = _provider_with_transport(handler)
    data = await provider.purchase_credits("user123", 10000)
    assert data["available_credits"] == 11749


@pytest.mark.asyncio
async def test_purchase_credits_disabled_maps_to_backend_unavailable():
    # gateway returns 503 when the usage purchase API is disabled
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unable to purchase credits (ref req_1)")

    provider = _provider_with_transport(handler)
    with pytest.raises(BackendUnavailableError):
        await provider.purchase_credits("user123", 10000)


# --- per-tool max_output_tokens ----------------------------------------------


@pytest.mark.asyncio
async def test_generate_forwards_max_output_tokens():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        captured.update(_json.loads(request.content))
        return httpx.Response(200, json={"response": {"output": "ok"}})

    provider = _provider_with_transport(handler)
    await provider.generate_content_async("hello", max_output_tokens=1024)
    assert captured["max_output_tokens"] == 1024


@pytest.mark.asyncio
async def test_structured_content_forwards_max_output_tokens():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        captured.update(_json.loads(request.content))
        return httpx.Response(200, json={"response": {"output": "[]"}})

    provider = _provider_with_transport(handler)
    await provider.generate_structured_content(
        "sys", "user", {"type": "array"}, max_output_tokens=512
    )
    assert captured["max_output_tokens"] == 512


# --- streaming chat ----------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_stream_forwards_contract_and_parses_sse():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        captured["firebase"] = request.headers.get("X-Firebase-Token")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text=(
                'data: {"type":"text_delta","text":"Hello"}\n\n'
                'data: {"type":"done","finish_reason":"stop"}\n\n'
            ),
        )

    provider = _provider_with_transport(handler)
    byok = _byok_config.set(
        {
            "user_id": "uid-1",
            "provider": "gemini",
            "api_key": "secret",
            "model": "gemini-test",
        }
    )
    firebase = _firebase_token.set("firebase-token")
    try:
        events = [
            event
            async for event in provider.chat_stream(
                [{"role": "user", "parts": [{"type": "text", "text": "Hi"}]}],
                [{"name": "get_story_overview", "parameters": {"type": "object"}}],
                max_output_tokens=512,
                idempotency_key="run-1:0",
            )
        ]
    finally:
        _firebase_token.reset(firebase)
        _byok_config.reset(byok)
        await provider.aclose()

    assert [event["type"] for event in events] == ["text_delta", "done"]
    assert captured == {
        "user_id": "uid-1",
        "byok_provider": "gemini",
        "byok_api_key": "secret",
        "byok_model": "gemini-test",
        "feature": "other",
        "version": 1,
        "messages": [{"role": "user", "parts": [{"type": "text", "text": "Hi"}]}],
        "tools": [{"name": "get_story_overview", "parameters": {"type": "object"}}],
        "tool_choice": {"mode": "auto"},
        "max_output_tokens": 512,
        "stream": True,
        "idempotency_key": "run-1:0",
        "firebase": "firebase-token",
    }


@pytest.mark.asyncio
async def test_chat_stream_can_require_one_named_tool():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text='data: {"type":"done","finish_reason":"tool_calls"}\n\n',
        )

    provider = _provider_with_transport(handler)
    events = [
        event
        async for event in provider.chat_stream(
            [{"role": "user", "parts": [{"type": "text", "text": "Rewrite"}]}],
            [{"name": "propose_editor_edit", "parameters": {"type": "object"}}],
            max_output_tokens=512,
            idempotency_key="run-1:1",
            required_tool="propose_editor_edit",
        )
    ]
    await provider.aclose()

    assert [event["type"] for event in events] == ["done"]
    assert captured["tool_choice"] == {
        "mode": "required",
        "name": "propose_editor_edit",
    }


@pytest.mark.asyncio
async def test_chat_stream_does_not_retry_a_failed_request():
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, text="unavailable")

    provider = _provider_with_transport(handler)
    with pytest.raises(BackendUnavailableError):
        async for _ in provider.chat_stream(
            [{"role": "user", "parts": [{"type": "text", "text": "Hi"}]}],
            [],
            max_output_tokens=512,
            idempotency_key="run-1:0",
        ):
            pass
    await provider.aclose()
    assert calls == 1


@pytest.mark.asyncio
async def test_chat_stream_rejects_non_sse_success():
    provider = _provider_with_transport(
        lambda _request: httpx.Response(200, json={"not": "a stream"})
    )
    with pytest.raises(BackendUnavailableError):
        async for _ in provider.chat_stream(
            [{"role": "user", "parts": [{"type": "text", "text": "Hi"}]}],
            [],
            max_output_tokens=512,
            idempotency_key="run-1:0",
        ):
            pass
    await provider.aclose()


@pytest.mark.asyncio
async def test_calls_report_the_feature_set_by_their_entry_point():
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body["feature"])
        if request.url.path == "/v1/chat":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                text='data: {"type":"done","finish_reason":"stop"}\n\n',
            )
        return httpx.Response(200, json={"response": {"output": "ok"}})

    provider = _provider_with_transport(handler)
    await provider.generate_content_async("hello")
    token = _usage_feature.set("wizard_enhance")
    try:
        await provider.generate_content_async("hello")
        async for _ in provider.chat_stream(
            [],
            [],
            max_output_tokens=16,
            idempotency_key="k",
            feature="assistant_drafting",
        ):
            pass
    finally:
        _usage_feature.reset(token)
        await provider.aclose()

    # Unset means "other"; an explicit chat feature beats the ambient one.
    assert captured == ["other", "wizard_enhance", "assistant_drafting"]


def test_every_action_reports_a_known_feature():
    from agents.storyAgent.action_schemas import _ACTION_SCHEMAS

    assert set(ACTION_FEATURES) == set(_ACTION_SCHEMAS)
    assert set(ACTION_FEATURES.values()) <= USAGE_FEATURES


def test_400_model_not_available_is_its_own_error():
    err = _classify_http_error(400, '{"error":"model_not_available"}', None)
    assert isinstance(err, ModelNotAvailableError)
    assert isinstance(_classify_http_error(400, "bad", None), InvalidRequestError)
    assert not isinstance(
        _classify_http_error(400, "bad", None), ModelNotAvailableError
    )


async def _chat_payload(byok=None, selected="", feature=None):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text='data: {"type":"done","finish_reason":"stop"}\n\n',
        )

    provider = _provider_with_transport(handler)
    byok_token = _byok_config.set(byok)
    model_token = _selected_model.set(selected)
    try:
        async for _ in provider.chat_stream(
            [], [], max_output_tokens=16, idempotency_key="k", feature=feature
        ):
            pass
    finally:
        _selected_model.reset(model_token)
        _byok_config.reset(byok_token)
        await provider.aclose()
    return captured


@pytest.mark.asyncio
async def test_selected_model_goes_to_creditproxy_for_platform_runs():
    payload = await _chat_payload(
        selected="anthropic/claude-sonnet-4-6", feature="assistant_drafting"
    )
    # The route alias still travels; creditProxy ranks the chosen model above it.
    assert payload["model"] == "anthropic/claude-sonnet-4-6"
    assert payload["route_alias"] == "prose_draft_v1"
    assert payload["byok_api_key"] == ""

    unset = await _chat_payload()
    assert "model" not in unset


@pytest.mark.asyncio
async def test_selected_model_overrides_byok_model_without_reaching_platform():
    byok = {
        "user_id": "u1",
        "provider": "gemini",
        "api_key": "k",
        "model": "gemini-2.5-flash",
    }
    payload = await _chat_payload(byok=byok, selected="gemini/gemini-2.5-pro")
    assert payload["byok_model"] == "gemini-2.5-pro"
    assert "model" not in payload


@pytest.mark.asyncio
async def test_selected_model_does_not_leak_into_inline_generation():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"response": {"output": "ok"}})

    provider = _provider_with_transport(handler)
    token = _selected_model.set("anthropic/claude-opus-4-7")
    try:
        await provider.generate_content_async("hello")
    finally:
        _selected_model.reset(token)
        await provider.aclose()
    assert "model" not in captured
