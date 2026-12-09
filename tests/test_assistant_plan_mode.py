"""Plan mode: the plan proposal, its approval, and drafting it beat by beat."""

import json

import pytest

from assistant.events import validate_event_sequence
from assistant.protocol import AgentRunRequest, PlanContinuation
from assistant.run import RunLimits, run_assistant
from assistant.scene_plans import beat_brief
from tests import test_assistant_specialists as specialists
from tests.test_assistant_run import BODY, FINAL_ROUND, FakePostgres
from tests.test_assistant_specialists import (
    DRAFT,
    USAGE,
    CastProvider,
    consult_step,
    draft_reply,
)

story = specialists.story

PLAN = {
    "chapter": "The Lamp Room",
    "title": "Mina finds the log",
    "pointOfView": "Mina, close third, past tense",
    "targetWords": 600,
    "beats": [
        {"summary": "Mina climbs to the lamp room in the storm."},
        {"summary": "She finds the keeper's log torn at the last page."},
        {"summary": "Tobias arrives and sees what she holds."},
    ],
}


def plan_step(arguments=PLAN, *, extra=None):
    events = [
        {
            "type": "tool_call_delta",
            "tool_call": {
                "index": 0,
                "tool_call_id": "call-plan",
                "name": "propose_scene_plan",
                "arguments_delta": json.dumps(arguments),
            },
        }
    ]
    if extra is not None:
        events.append(extra)
    return [*events, USAGE, {"type": "done", "finish_reason": "tool_calls"}]


async def run(provider, *, body=None, run_id="run-1", **kwargs):
    request = AgentRunRequest.model_validate(
        {**BODY, "userId": "uid-1", **({"mode": "plan"} if body is None else body)}
    )
    return [
        event
        async for event in run_assistant(
            request,
            run_id=run_id,
            provider=provider,
            postgres=FakePostgres(),
            embedder=None,
            limits=kwargs.pop("limits", RunLimits()),
            specialists_enabled=kwargs.pop("specialists_enabled", True),
            **kwargs,
        )
    ]


async def proposed(story):
    events = await run(CastProvider([plan_step()]))
    part = next(e.part for e in events if e.type == "tool.completed")
    proposal_id = part.result["proposalId"]
    suffix = proposal_id.removeprefix("proposal-")
    return events, {
        "kind": "plan_approval",
        "previousRunId": "run-1",
        "approvalId": f"approval-{suffix}",
        "toolCallId": f"apply-{suffix}",
        "proposalId": proposal_id,
        "proposal": part.arguments,
    }


# -- 3a: the plan is a proposal ---------------------------------------------


async def test_plan_mode_offers_a_plan_and_withholds_writing_tools(story):
    provider = CastProvider([FINAL_ROUND])
    await run(provider)
    tools = provider.requests[0]["tools"]
    assert "propose_scene_plan" in tools and "consult_specialist" in tools
    assert "propose_story_changes" not in tools
    system = provider.requests[0]["messages"][0]["parts"][0]["text"]
    assert "plan mode on" in system


async def test_without_plan_mode_there_is_no_plan_tool(story):
    provider = CastProvider([FINAL_ROUND])
    await run(provider, body={})
    assert "propose_scene_plan" not in provider.requests[0]["tools"]


async def test_plan_mode_without_specialists_is_refused_not_run_as_a_turn(story):
    # A normal turn would offer every proposal tool and might write the scene.
    provider = CastProvider([FINAL_ROUND])
    events = await run(provider, specialists_enabled=False)
    validate_event_sequence(events)
    assert events[-1].type == "run.failed"
    assert provider.requests == []


async def test_a_plan_is_bound_to_its_chapter_and_waits_for_approval(story):
    events, base = await proposed(story)
    validate_event_sequence(events)
    part = next(e.part for e in events if e.type == "tool.completed")
    assert part.arguments["boundChapter"]["id"] == "chapter-1"
    approval = next(e for e in events if e.type == "approval.requested")
    assert approval.tool_call_id == base["toolCallId"]
    assert "Mina finds the log" in approval.summary
    assert events[-1].type == "run.completed"
    assert events[-1].finish_reason == "tool_calls"


async def test_a_plan_for_a_missing_chapter_goes_back_to_the_model(story):
    provider = CastProvider([plan_step({**PLAN, "chapter": "Nowhere"}), FINAL_ROUND])
    events = await run(provider)
    part = next(e.part for e in events if e.type == "tool.completed")
    assert part.result["accepted"] is False
    assert not any(e.type == "approval.requested" for e in events)


async def test_plan_mode_does_not_draft(story):
    provider = CastProvider([consult_step(("call-1", DRAFT)), FINAL_ROUND])
    events = await run(provider)
    assert provider.calls_to("Drafting Agent") == []
    refused = next(e.part for e in events if e.type == "tool.completed").result
    assert refused["accepted"] is False and "propose_scene_plan" in refused["reason"]


@pytest.mark.parametrize(
    "change",
    [
        {"beats": []},
        {"beats": [{"summary": "x"}] * 7},
        {"targetWords": 5000},
        {"storyId": "story-2"},
    ],
)
def test_a_plan_is_bounded(change):
    from assistant.tools import ProposeScenePlanDraft

    with pytest.raises(ValueError):
        ProposeScenePlanDraft.model_validate({**PLAN, **change})


# -- 3b: drafting an approved plan ------------------------------------------


async def test_an_approved_plan_is_drafted_beat_by_beat(story):
    _, base = await proposed(story)
    edited = {
        **base["proposal"],
        "beats": [*base["proposal"]["beats"][:2], {"summary": "Tobias takes the log."}],
    }
    provider = CastProvider(
        [FINAL_ROUND],
        {"Drafting Agent": draft_reply(["Beat prose."])},
    )
    events = await run(
        provider,
        body={"continuation": {**base, "decision": "approved", "plan": edited}},
        run_id="run-2",
    )
    validate_event_sequence(events)
    assert events[1].type == "approval.resolved" and events[1].approved is True
    beats = [e.part for e in events if e.type == "tool.completed"]
    assert [b.name for b in beats] == ["draft_plan_beat"] * 3
    assert [b.arguments["index"] for b in beats] == [0, 1, 2]
    # Each beat is one drafter call, and later beats see the scene so far.
    calls = provider.calls_to("Drafting Agent")
    assert len(calls) == 3
    assert "Tobias takes the log." in calls[2]["messages"][1]["parts"][0]["text"]
    assert "Beat prose." in calls[1]["messages"][1]["parts"][0]["text"]
    text = "".join(e.part.text for e in events if e.type == "text.done")
    assert text == "Beat prose.\n\nBeat prose.\n\nBeat prose."
    # The director is not asked again: the draft is the reply.
    assert all(r["specialist"] == "Drafting Agent" for r in provider.requests)
    assert events[-1].type == "run.completed" and events[-1].finish_reason == "stop"


async def test_a_failed_beat_stops_and_keeps_what_was_written(story):
    _, base = await proposed(story)

    class FailsSecond(CastProvider):
        async def chat_stream(self, messages, tools, **kwargs):
            if kwargs["idempotency_key"].endswith(":plan-beat:1"):
                yield {"type": "error", "error": {"code": "provider_unavailable"}}
                return
            async for event in super().chat_stream(messages, tools, **kwargs):
                yield event

    provider = FailsSecond([FINAL_ROUND], {"Drafting Agent": draft_reply(["One."])})
    events = await run(
        provider,
        body={
            "continuation": {**base, "decision": "approved", "plan": base["proposal"]}
        },
        run_id="run-2",
    )
    validate_event_sequence(events)
    assert [e.type for e in events if e.type.startswith("tool.")].count(
        "tool.failed"
    ) == 1
    assert "".join(e.part.text for e in events if e.type == "text.done") == "One."
    assert events[-1].type == "run.completed"


async def test_a_plan_stops_cleanly_when_model_calls_run_out(story):
    _, base = await proposed(story)
    provider = CastProvider([FINAL_ROUND], {"Drafting Agent": draft_reply(["Beat."])})
    events = await run(
        provider,
        body={
            "continuation": {**base, "decision": "approved", "plan": base["proposal"]}
        },
        run_id="run-2",
        limits=RunLimits(max_model_calls=2),
    )
    validate_event_sequence(events)
    # Each beat is a billed call, so the budget caps them.
    assert len(provider.calls_to("Drafting Agent")) == 2
    text = "".join(e.part.text for e in events if e.type == "text.done")
    assert text.startswith("Beat.\n\nBeat.\n\n(Stopped before beat 3 of 3")
    assert "model calls" in text
    assert (
        events[-1].type == "run.completed" and events[-1].finish_reason == "max_steps"
    )


async def test_a_plan_starts_no_beat_it_has_no_time_to_finish(story):
    _, base = await proposed(story)
    provider = CastProvider([FINAL_ROUND], {"Drafting Agent": draft_reply(["Beat."])})
    events = await run(
        provider,
        body={
            "continuation": {**base, "decision": "approved", "plan": base["proposal"]}
        },
        run_id="run-2",
        limits=RunLimits(timeout_seconds=10),
    )
    validate_event_sequence(events)
    # No beat is opened that the run's timeout would cut off half written.
    assert provider.calls_to("Drafting Agent") == []
    assert not [e for e in events if e.type.startswith("tool.")]
    text = "".join(e.part.text for e in events if e.type == "text.done")
    assert "Stopped before beat 1 of 3" in text and "time" in text
    assert (
        events[-1].type == "run.completed" and events[-1].finish_reason == "max_steps"
    )


async def test_a_rejected_plan_writes_nothing(story):
    _, base = await proposed(story)
    provider = CastProvider([FINAL_ROUND])
    events = await run(
        provider, body={"continuation": {**base, "decision": "rejected"}}, run_id="r2"
    )
    assert [e.type for e in events] == [
        "run.started",
        "approval.resolved",
        "text.done",
        "run.completed",
    ]
    assert provider.requests == []


async def test_a_revision_request_stays_in_plan_mode(story):
    _, base = await proposed(story)
    provider = CastProvider([FINAL_ROUND])
    await run(
        provider,
        body={
            "continuation": {
                **base,
                "decision": "revision_requested",
                "feedback": "Make it Tobias's point of view.",
            }
        },
        run_id="run-2",
    )
    request = provider.requests[0]
    assert "propose_scene_plan" in request["tools"]
    user = request["messages"][-1]["parts"][0]["text"]
    assert "Tobias's point of view" in user and "Mina finds the log" in user


async def test_an_edited_plan_cannot_move_chapters_or_forge_linkage(story):
    _, base = await proposed(story)
    moved = {
        **base["proposal"],
        "boundChapter": {**base["proposal"]["boundChapter"], "id": "chapter-9"},
    }
    with pytest.raises(ValueError):
        PlanContinuation.model_validate({**base, "decision": "approved", "plan": moved})
    with pytest.raises(ValueError):
        PlanContinuation.model_validate({**base, "decision": "approved"})
    forged = {**base, "previousRunId": "run-other", "decision": "rejected"}
    events = await run(CastProvider([FINAL_ROUND]), body={"continuation": forged})
    assert events[-1].type == "run.failed"


def test_a_beat_brief_names_the_beat_and_the_seam():
    from assistant.protocol import ScenePlan

    plan = ScenePlan.model_validate(
        {
            **PLAN,
            "boundChapter": {"id": "chapter-1", "label": "The Lamp Room"},
        }
    )
    first = beat_brief(plan, 0, "")
    assert "beat 1 of 3" in first and "opening of the scene" in first
    later = beat_brief(plan, 2, "x" * 3000 + "THE END SO FAR")
    assert "THE END SO FAR" in later and "x" * 1600 not in later
    assert "3. Tobias arrives and sees what she holds.  <- write this beat" in later
