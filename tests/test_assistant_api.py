"""HTTP trust boundary for POST /assistant/run."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from agents.storyAgent.llm_provider import (
    _byok_config,
    _firebase_token,
    _selected_model,
)
from assistant.api import register_assistant
from assistant.events import validate_event_sequence
from config import Settings
from mcp_server.story_data import NotFound, StoryDataError
from rate_limit import PerUserRateLimiter

BODY = {
    "v": 1,
    "userId": "u1",
    "storyId": "s1",
    "clientMessageId": "c1",
    "message": {"role": "user", "parts": [{"type": "text", "text": "hello"}]},
}


class TextProvider:
    def __init__(self):
        self.calls = 0
        self.context = None

    async def chat_stream(self, *_args, **_kwargs):
        self.calls += 1
        self.context = (_byok_config.get(), _firebase_token.get())
        self.model = _selected_model.get()
        yield {"type": "text_delta", "text": "Hello."}
        yield {
            "type": "usage",
            "provider": "mock",
            "model": "mock-1",
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "total_tokens": 7,
            },
        }
        yield {"type": "done", "finish_reason": "stop"}


def settings(**kwargs):
    return Settings(
        _env_file=None,
        google_cloud_project="test",
        environment="test",
        enable_mcp=False,
        enable_mcp_writes=False,
        story_data_url="http://story-data",
        **kwargs,
    )


def client(*, enabled=True, authorized=True, provider=None, **flags):
    app = FastAPI()
    app.state.rate_limiter = PerUserRateLimiter(20)
    app.state.agent = SimpleNamespace(
        llm_provider=provider or TextProvider(),
        postgres_context=None,
        embedding_provider=None,
    )

    async def verify():
        if not authorized:
            raise HTTPException(401)

    register_assistant(app, settings(assistant_api_enabled=enabled, **flags), verify)
    return TestClient(app), app.state.agent.llm_provider


def owned(factory):
    factory.return_value.get_story = AsyncMock(
        return_value={"id": "s1", "ownerId": "u1"}
    )
    factory.return_value.close = AsyncMock()


def test_voice_learning_endpoint_checks_identity_and_forwards_byok():
    app = FastAPI()
    pool = SimpleNamespace(execute=AsyncMock())
    app.state.agent = SimpleNamespace(
        postgres_context=SimpleNamespace(pool=pool), llm_provider=TextProvider()
    )

    async def verify():
        return None

    register_assistant(app, settings(assistant_api_enabled=True), verify)
    api = TestClient(app)
    body = {
        "userId": "u1",
        "storyId": "143d1f5f-07b7-46ab-8c76-775e8c8c6f84",
        "chapterId": "baadf72d-f646-47bb-a45b-1f8528645745",
        "sourceRevision": 2,
    }
    with (
        patch("assistant.api.story_data_from_settings") as factory,
        patch("assistant.voice_learning.VoiceLearningWorker") as worker,
    ):
        factory.return_value.get_story = AsyncMock(
            return_value={"id": body["storyId"], "ownerId": "u1"}
        )
        factory.return_value.close = AsyncMock()
        claim = "6f1d7a52-2b7c-4c5e-9b4e-2f0c8a1d3e10"
        worker.return_value.claim = AsyncMock(return_value=claim)
        worker.return_value._process = AsyncMock(return_value="updated")
        assert api.post("/voice-learning/pass?preflight=true", json=body).json() == {
            "claim_id": claim
        }
        assert api.post("/voice-learning/pass", json=body).status_code == 401
        no_claim = api.post(
            "/voice-learning/pass",
            json=body,
            headers={"X-Firebase-Token": "firebase-token"},
        )
        assert no_claim.status_code == 400
        worker.return_value._process.assert_not_awaited()
        response = api.post(
            "/voice-learning/pass",
            json={
                **body,
                "claim_id": claim,
                # The Function canonicalizes a Claude key to "anthropic".
                "provider_config": {
                    "provider": "anthropic",
                    "api_key": "writer-key",
                    "model": "claude-sonnet-4-6",
                },
            },
            headers={"X-Firebase-Token": "firebase-token"},
        )
        assert response.status_code == 200
        assert response.json() == {"status": "updated"}
        args = worker.return_value._process.call_args.args
        assert args[1] == claim
        assert args[2] == {
            "provider": "anthropic",
            "api_key": "writer-key",
            "model": "claude-sonnet-4-6",
        }
        assert args[3] == "firebase-token"


@pytest.mark.parametrize(
    "enabled,authorized,status", [(False, True, 404), (True, False, 401)]
)
def test_gates(enabled, authorized, status):
    api, _ = client(enabled=enabled, authorized=authorized)
    if not enabled:
        with patch("assistant.api.story_data_from_settings") as factory:
            owned(factory)
            assert api.post("/assistant/run", json=BODY).status_code == status
    else:
        assert api.post("/assistant/run", json=BODY).status_code == status


def test_room_mode_needs_no_flag():
    provider = TextProvider()
    api, _ = client(provider=provider)
    with patch("assistant.api.story_data_from_settings") as factory:
        owned(factory)
        response = api.post("/assistant/run", json={**BODY, "mode": "room"})
    assert response.status_code == 200
    assert provider.calls >= 1


def test_unowned_story_is_refused_before_the_model():
    provider = TextProvider()
    api, _ = client(provider=provider)
    with patch("assistant.api.story_data_from_settings") as factory:
        factory.return_value.get_story = AsyncMock(side_effect=NotFound())
        factory.return_value.close = AsyncMock()
        assert api.post("/assistant/run", json=BODY).status_code == 403
    assert provider.calls == 0


def test_published_story_owned_by_someone_else_is_refused_before_the_model():
    provider = TextProvider()
    api, _ = client(provider=provider)
    with patch("assistant.api.story_data_from_settings") as factory:
        factory.return_value.get_story = AsyncMock(
            return_value={"id": "s1", "ownerId": "someone-else", "published": True}
        )
        factory.return_value.close = AsyncMock()
        assert api.post("/assistant/run", json=BODY).status_code == 403
    assert provider.calls == 0


def test_story_service_failure_is_not_reported_as_denial():
    api, _ = client()
    with patch("assistant.api.story_data_from_settings") as factory:
        factory.return_value.get_story = AsyncMock(side_effect=StoryDataError("boom"))
        factory.return_value.close = AsyncMock()
        assert api.post("/assistant/run", json=BODY).status_code == 503


def test_owned_story_streams_a_valid_run_with_request_context():
    provider = TextProvider()
    api, _ = client(provider=provider)
    with patch("assistant.api.story_data_from_settings") as factory:
        owned(factory)
        response = api.post(
            "/assistant/run",
            json=BODY,
            headers={"X-Firebase-Token": "firebase-token"},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache, no-transform"

    frames = [frame for frame in response.text.split("\n\n") if frame.strip()]
    events = [json.loads(frame.removeprefix("data: ")) for frame in frames]
    parsed = validate_event_sequence(events)
    assert [event.type for event in parsed] == [
        "run.started",
        "text.delta",
        "usage",
        "text.done",
        "run.completed",
    ]
    assert provider.context == (
        {"user_id": "u1", "provider": "", "api_key": "", "model": ""},
        "firebase-token",
    )


@pytest.mark.parametrize(
    "body",
    [
        {**BODY, "apiKey": "fake"},
        {key: value for key, value in BODY.items() if key != "userId"},
        {**BODY, "message": {"role": "user", "parts": []}},
    ],
)
def test_malformed_requests_are_rejected(body):
    api, _ = client()
    assert api.post("/assistant/run", json=body).status_code == 422


def test_unsupported_protocol_version_is_a_stable_conflict():
    api, _ = client()
    response = api.post("/assistant/run", json={**BODY, "v": 2})
    assert response.status_code == 409
    assert response.json() == {
        "detail": {
            "code": "unsupported_protocol_version",
            "message": "This version of the app is out of date. Reload to continue.",
        }
    }


def test_byok_credentials_reach_the_provider_context():
    """A run carrying the gateway's resolved key must bill that key, not the
    platform. The provider reads it from the ContextVar, so that is where it
    has to arrive."""
    provider = TextProvider()
    api, _ = client(provider=provider)
    with patch("assistant.api.story_data_from_settings") as factory:
        owned(factory)
        response = api.post(
            "/assistant/run",
            json={
                **BODY,
                "providerConfig": {
                    "provider": "anthropic",
                    "apiKey": "user-supplied-key",
                    "model": "claude-sonnet-4-6",
                },
            },
            headers={"X-Firebase-Token": "firebase-token"},
        )

    assert response.status_code == 200
    assert provider.context == (
        {
            "user_id": "u1",
            "provider": "anthropic",
            "api_key": "user-supplied-key",
            "model": "claude-sonnet-4-6",
        },
        "firebase-token",
    )


@pytest.mark.parametrize(
    "provider_config",
    [
        {"provider": "gemini"},
        {"provider": "gemini", "apiKey": ""},
        {"provider": "not-a-provider", "apiKey": "k"},
        {"provider": "gemini", "apiKey": "k", "extra": "field"},
    ],
)
def test_malformed_provider_config_is_rejected(provider_config):
    api, _ = client()
    response = api.post(
        "/assistant/run", json={**BODY, "providerConfig": provider_config}
    )
    assert response.status_code == 422


def test_selected_model_reaches_the_provider_and_is_reset_after():
    provider = TextProvider()
    api, _ = client(provider=provider)
    with patch("assistant.api.story_data_from_settings") as factory:
        owned(factory)
        response = api.post(
            "/assistant/run", json={**BODY, "model": "anthropic/claude-sonnet-4-6"}
        )
    assert response.status_code == 200
    assert provider.model == "anthropic/claude-sonnet-4-6"
    assert _selected_model.get() == ""


def test_byok_run_with_another_providers_model_is_refused_before_any_work():
    provider = TextProvider()
    api, _ = client(provider=provider)
    with patch("assistant.api.story_data_from_settings") as factory:
        owned(factory)
        response = api.post(
            "/assistant/run",
            json={
                **BODY,
                "model": "anthropic/claude-sonnet-4-6",
                "providerConfig": {"provider": "gemini", "apiKey": "k"},
            },
        )
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "model_not_available"
    assert provider.calls == 0


@pytest.mark.parametrize(
    "model",
    [
        "claude-sonnet-4-6",
        "mistral/large",
        "gemini/",
        "gemini/../../etc",
        "gemini/" + "x" * 200,
    ],
)
def test_malformed_model_is_rejected(model):
    api, _ = client()
    assert api.post("/assistant/run", json={**BODY, "model": model}).status_code == 422
