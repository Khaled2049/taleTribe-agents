"""Edit permission modes: read only withholds every write, and only offered
tools run."""

import json

import pytest

from assistant.run import EDIT_RULES, ENTITY_RULES
from tests import test_assistant_entity_proposals as proposals
from tests.test_assistant_entity_proposals import (
    CREATE_PLACE,
    FakeProvider,
    collect,
    proposal_round,
)
from tests.test_assistant_run import FINAL_ROUND, editor_body, tool_round

story = proposals.story

WRITE_TOOLS = {
    "propose_editor_edit",
    "propose_story_changes",
    "update_story_voice_profile",
}


def offered(provider):
    return {tool["name"] for tool in provider.requests[0]["tools"]}


def system_prompt(provider):
    return provider.requests[0]["messages"][0]["parts"][0]["text"]


@pytest.mark.parametrize("mode", [None, "ask", "auto"])
async def test_ask_and_auto_offer_the_write_tools(story, mode):
    provider = FakeProvider(FINAL_ROUND)
    body = {**editor_body(), **({"editMode": mode} if mode else {})}
    await collect(provider, body=body, edits_enabled=True)
    assert WRITE_TOOLS <= offered(provider)
    assert "read-only mode" not in system_prompt(provider)


async def test_read_only_withholds_every_write_and_says_so(story):
    provider = FakeProvider(FINAL_ROUND)
    await collect(
        provider, body={**editor_body(), "editMode": "read_only"}, edits_enabled=True
    )
    assert not WRITE_TOOLS & offered(provider)
    assert "get_story_overview" in offered(provider)
    prompt = system_prompt(provider)
    assert "read-only mode" in prompt
    assert "update_story_voice_profile" not in prompt
    assert ENTITY_RULES.strip() not in prompt and EDIT_RULES.strip() not in prompt


async def test_a_withheld_tool_named_anyway_does_not_run(story):
    provider = FakeProvider(proposal_round(CREATE_PLACE), FINAL_ROUND)
    events = await collect(
        provider, body={**proposals.BODY, "editMode": "read_only"}, edits_enabled=True
    )
    types = [event.type for event in events]
    assert "tool.failed" in types and "approval.requested" not in types
    assert events[-1].type == "run.completed"


async def test_the_voice_tool_cannot_save_in_read_only(story):
    note = json.dumps({"op": "add_note", "text": "Short sentences."})
    provider = FakeProvider(tool_round("update_story_voice_profile", note), FINAL_ROUND)
    events = await collect(provider, body={**proposals.BODY, "editMode": "read_only"})
    assert "tool.failed" in [event.type for event in events]
    assert story.voice_profiles.get("story-1") is None


async def test_plan_mode_still_plans_in_read_only(story):
    provider = FakeProvider(FINAL_ROUND)
    await collect(
        provider,
        body={**proposals.BODY, "editMode": "read_only", "mode": "plan"},
        specialists_enabled=True,
    )
    assert "propose_scene_plan" in offered(provider)
    assert not WRITE_TOOLS & offered(provider)


def test_an_unknown_mode_is_refused():
    from assistant.protocol import AgentRunRequest

    with pytest.raises(ValueError):
        AgentRunRequest.model_validate(
            {**proposals.BODY, "userId": "uid-1", "editMode": "yolo"}
        )
