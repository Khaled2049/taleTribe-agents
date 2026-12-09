"""Story memory: rendering, the run prompt, proposals and specialist context."""

import pytest
from pydantic import ValidationError

from assistant.entity_changes import ProposalRejected, describe_change
from assistant.protocol import StoryChange, StoryChangeDraft
from assistant.specialists.context_builder import build_context
from assistant.specialists.registry import SPECIALISTS
from assistant.story_memory import load_story_memory, render_story_memory
from assistant.tools import FocusRef
from mcp_server import story_data
from tests import test_assistant_entity_proposals as proposals
from tests.test_assistant_run import FINAL_ROUND, FakeProvider

CTX = proposals.CTX
bind = proposals.bind
collect = proposals.collect
proposal_round = proposals.proposal_round
story = proposals.story  # the shared FakeStoryData fixture

RULE = {"id": "mem-1", "section": "rules", "text": "Mara never swears."}
WORLD = {"id": "mem-2", "section": "world", "text": "The river runs north."}


def system_text(provider) -> str:
    text = provider.requests[0]["messages"][0]["parts"][0]["text"]
    return " ".join(text.split())


# -- rendering ------------------------------------------------------------


def test_memory_renders_by_section_in_a_fixed_order():
    entries = [WORLD, {**RULE, "text": "Mara  never\nswears."}]
    assert render_story_memory(entries, with_ids=False) == (
        "Rules:\n- Mara never swears.\n\nWorld:\n- The river runs north."
    )
    assert "- [mem-1] Mara never swears." in render_story_memory(entries, with_ids=True)
    assert render_story_memory([], with_ids=True) == ""


async def test_memory_is_owner_only_and_an_outage_reads_as_empty(story):
    story.seed_memory("story-1", RULE)
    assert await load_story_memory("uid-1", "story-1") == [
        {**RULE, "origin": "writer", "revision": 1}
    ]
    assert await load_story_memory("uid-2", "story-1") == []
    story_data.configure(None)
    assert await load_story_memory("uid-1", "story-1") == []


# -- the run prompt -------------------------------------------------------


async def test_every_run_carries_the_writers_memory(story):
    story.seed_memory("story-1", RULE, WORLD)
    provider = FakeProvider(FINAL_ROUND)
    await collect(provider)
    text = system_text(provider)
    assert "</story_memory>" in text and "Mara never swears." in text
    assert "Your story memory (Rules) says" in text
    # Ids are only there to name an entry in a proposal.
    assert "[mem-1]" in text


async def test_without_proposals_memory_carries_no_ids(story):
    story.seed_memory("story-1", RULE)
    provider = FakeProvider(FINAL_ROUND)
    await collect(provider, enabled=False)
    text = system_text(provider)
    assert "Mara never swears." in text and "[mem-1]" not in text
    assert "memory.create" not in text


async def test_an_empty_memory_adds_nothing(story):
    provider = FakeProvider(FINAL_ROUND)
    await collect(provider)
    assert "</story_memory>" not in system_text(provider)


# -- proposals ------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"operation": "memory.create", "fields": {"section": "rules"}},
        {"operation": "memory.create", "fields": {"name": "x", "text": "y"}},
        {"operation": "memory.create", "fields": {"text": "x" * 501}},
        {"operation": "memory.create", "fields": {"text": "y", "section": "plot"}},
        {"operation": "memory.update", "fields": {"text": "y"}},
        {"operation": "memory.delete", "entityId": "mem-1", "fields": {"text": "y"}},
    ],
)
def test_malformed_memory_changes_are_rejected_by_the_schema(change):
    with pytest.raises(ValidationError):
        StoryChangeDraft.model_validate(change)


async def test_a_memory_create_binds_without_a_revision(story):
    bound = await bind(
        {"operation": "memory.create", "fields": {"text": "Mara never swears."}}
    )
    change = bound.changes[0]
    assert (change.base_revision, change.label) == (None, "Mara never swears.")


async def test_a_memory_update_binds_the_entrys_own_revision(story):
    story.seed_memory("story-1", {**RULE, "revision": 3}, WORLD)
    for ref in ("mem-1", "mara never swears."):
        bound = await bind(
            {
                "operation": "memory.update",
                "entityId": ref,
                "fields": {"section": "style"},
            }
        )
        change = bound.changes[0]
        assert (change.entity_id, change.base_revision) == ("mem-1", 3)


@pytest.mark.parametrize(
    "changes, fragment",
    [
        (
            [{"operation": "memory.create", "fields": {"text": "MARA NEVER SWEARS."}}],
            "already holds",
        ),
        (
            # Whitespace runs aside too, as the prompt renders it.
            [
                {
                    "operation": "memory.create",
                    "fields": {"text": " Mara  never swears. "},
                }
            ],
            "already holds",
        ),
        (
            [
                {"operation": "memory.create", "fields": {"text": "Same thing."}},
                {"operation": "memory.create", "fields": {"text": "Same  thing. "}},
            ],
            "same memory entry twice",
        ),
        (
            [
                {
                    "operation": "memory.update",
                    "entityId": "mem-404",
                    "fields": {"text": "x"},
                }
            ],
            "No single story memory entry",
        ),
        (
            [
                {"operation": "memory.create", "fields": {"text": "Same."}},
                {"operation": "memory.create", "fields": {"text": "same."}},
            ],
            "same memory entry twice",
        ),
    ],
)
async def test_unbindable_memory_changes_explain_why(story, changes, fragment):
    story.seed_memory("story-1", RULE)
    with pytest.raises(ProposalRejected, match=fragment):
        await bind(*changes)


async def test_a_memory_proposal_pauses_for_approval_and_writes_nothing(story):
    story.seed_memory("story-1", RULE)
    provider = FakeProvider(
        proposal_round(
            {
                "operation": "memory.create",
                "fields": {"text": "The lighthouse is dark.", "section": "world"},
            }
        )
    )
    events = await collect(provider)
    assert events[-1].type == "run.completed"
    assert events[-1].finish_reason == "tool_calls"
    assert any(event.type == "approval.requested" for event in events)
    assert story.memories["story-1"] == [{**RULE, "origin": "writer", "revision": 1}]


# -- specialists ----------------------------------------------------------


async def test_specialists_read_memory_without_ids(story):
    story.seed_memory("story-1", RULE)
    context = await build_context(
        SPECIALISTS["critic"], [FocusRef(kind="character", ref="char-1")], CTX
    )
    assert context["storyMemory"] == "Rules:\n- Mara never swears."


def test_a_saved_memory_change_reads_naturally():
    change = StoryChange(
        operation="memory.create",
        fields={"text": "Mara never swears."},
        label="Mara never swears.",
    )
    assert describe_change(change) == (
        "remembered story memory entry “Mara never swears.”"
    )
