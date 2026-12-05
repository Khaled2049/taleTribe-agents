"""Authenticated HTTP surface for the streaming assistant run loop."""

from __future__ import annotations

import uuid
from typing import Any, Callable

from fastapi import Depends, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from pydantic import Field, ValidationError

from agents.storyAgent.llm_provider import (
    _byok_config,
    _firebase_token,
    _selected_model,
    _usage_feature,
)
from assistant.errors import ErrorCode, safe_message
from assistant.events import encode_sse
from assistant.history import HistoryLimits
from assistant.protocol import AgentRunRequest, ProviderConfig, StrictModel
from assistant.run import RunLimits, run_assistant
from assistant.version import ASSISTANT_PROTOCOL_VERSION
from mcp_server.data import StoryNotFoundError, get_owned_story
from mcp_server.story_data import StoryDataError
from mcp_server.story_data import from_settings as story_data_from_settings


class VoiceLearningPass(StrictModel):
    user_id: str = Field(min_length=1, max_length=128)
    story_id: str = Field(min_length=1, max_length=128)
    chapter_id: str = Field(min_length=1, max_length=128)
    source_revision: int = Field(ge=1)
    # Returned by the preflight; the pass runs only with a live claim.
    claim_id: str | None = Field(default=None, max_length=64)
    provider_config: ProviderConfig | None = None


def register_assistant(
    app: Any, settings: Any, verify_internal_token: Callable[..., Any]
) -> None:
    @app.post("/voice-learning/pass")
    async def voice_learning_pass(
        body: VoiceLearningPass,
        request: Request,
        preflight: bool = False,
        _: None = Depends(verify_internal_token),
    ):
        if not settings.assistant_api_enabled or not settings.story_data_url.strip():
            raise HTTPException(503, "Voice learning unavailable")
        pool = request.app.state.agent.postgres_context.pool
        if pool is None:
            raise HTTPException(503, "Voice learning unavailable")
        try:
            story_uuid = uuid.UUID(body.story_id)
            chapter_uuid = uuid.UUID(body.chapter_id)
        except ValueError:
            raise HTTPException(400, "Invalid story or chapter ID") from None
        client = story_data_from_settings(settings)
        try:
            await get_owned_story(body.story_id, body.user_id, story_client=client)
        except StoryNotFoundError:
            raise HTTPException(403, "Story access denied") from None
        except StoryDataError:
            raise HTTPException(503, "Story service unavailable") from None
        finally:
            await client.close()
        from assistant.voice_learning import VoiceLearningWorker

        worker = VoiceLearningWorker(pool, request.app.state.agent.llm_provider)
        job = {
            "id": uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{body.story_id}:{body.chapter_id}:{body.source_revision}",
            ),
            "owner_id": body.user_id,
            "story_id": story_uuid,
            "chapter_id": chapter_uuid,
            "source_revision": body.source_revision,
        }
        if preflight:
            return {"claim_id": await worker.claim(job)}
        if not request.headers.get("X-Firebase-Token", "").strip():
            raise HTTPException(401, "Firebase identity required")
        if not body.claim_id:
            raise HTTPException(400, "Learning claim required")
        config = body.provider_config
        result = await worker._process(
            job,
            body.claim_id,
            (
                {
                    "provider": config.provider,
                    "api_key": config.api_key,
                    "model": config.model or "",
                }
                if config
                else None
            ),
            request.headers.get("X-Firebase-Token", "").strip(),
        )
        return {"status": result}

    @app.post("/assistant/run")
    async def assistant_run(
        raw_body: dict[str, Any],
        request: Request,
        _: None = Depends(verify_internal_token),
    ):
        if raw_body.get("v") != ASSISTANT_PROTOCOL_VERSION:
            code = ErrorCode.UNSUPPORTED_PROTOCOL_VERSION
            raise HTTPException(
                409,
                detail={"code": code.value, "message": safe_message(code)},
            )
        try:
            body = AgentRunRequest.model_validate(raw_body)
        except ValidationError as exc:
            raise RequestValidationError(exc.errors(), body=raw_body) from exc

        if not settings.assistant_api_enabled:
            raise HTTPException(404, "Assistant API is disabled")
        if not await request.app.state.rate_limiter.allow(body.user_id):
            raise HTTPException(429, "Too many requests")
        if not settings.story_data_url.strip():
            raise HTTPException(503, "Story service unavailable")

        # The Functions gateway checks ownership first, and agents checks again.
        # story-data permits public reads of published stories, so a 200 alone is
        # not authorization: get_owned_story compares ownerId with the asserted uid.
        client = story_data_from_settings(settings)
        try:
            await get_owned_story(body.story_id, body.user_id, story_client=client)
        except StoryNotFoundError:
            raise HTTPException(403, "Story access denied") from None
        except StoryDataError:
            raise HTTPException(503, "Story service unavailable") from None
        finally:
            await client.close()

        # A BYOK run spends the writer's own key, so a model from another
        # provider can't run; refuse before any work rather than silently swap.
        if (
            body.model
            and body.provider_config
            and body.model.split("/", 1)[0] != body.provider_config.provider
        ):
            code = ErrorCode.MODEL_NOT_AVAILABLE
            raise HTTPException(
                400, detail={"code": code.value, "message": safe_message(code)}
            )

        run_id = uuid.uuid4().hex
        firebase_token = request.headers.get("X-Firebase-Token", "").strip() or None
        limits = RunLimits.from_settings(settings)
        history_limits = HistoryLimits.from_settings(settings)

        async def frames():
            # ContextVars are installed inside the streaming task, not the route
            # task. Starlette may consume StreamingResponse in a child task whose
            # context was copied before the route returns.
            byok = body.provider_config
            byok_context = _byok_config.set(
                {
                    "user_id": body.user_id,
                    "provider": byok.provider if byok else "",
                    "api_key": byok.api_key if byok else "",
                    "model": (byok.model or "") if byok else "",
                }
            )
            firebase_context = _firebase_token.set(firebase_token)
            model_context = _selected_model.set(body.model or "")
            feature_context = _usage_feature.set("assistant")
            try:
                agent = request.app.state.agent
                async for event in run_assistant(
                    body,
                    run_id=run_id,
                    provider=agent.llm_provider,
                    postgres=agent.postgres_context,
                    embedder=agent.embedding_provider,
                    limits=limits,
                    edits_enabled=settings.assistant_edit_proposals_enabled,
                    history_limits=history_limits,
                ):
                    yield encode_sse(event)
            finally:
                _selected_model.reset(model_context)
                _usage_feature.reset(feature_context)
                _firebase_token.reset(firebase_context)
                _byok_config.reset(byok_context)

        return StreamingResponse(
            frames(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )
