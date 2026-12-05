"""Strict argument schemas for the assistant's tools. Schemas only -- no executors.

Phase 3 ports the read tools, Phase 5 the editor tools, Phase 6 research. What
Phase 1 owns is the shape, the bounds, and one structural invariant.

**No tool argument model declares an identity field.** Not "identity fields are
validated", not "identity fields are overwritten by the server" -- they do not
exist. ``user_id`` and ``story_id`` live on ``ToolContext``, which the
orchestrator constructs from the verified Firebase token and the ownership gate
in stories.py, and which no model output ever touches. Combined with
``extra="forbid"``, a model that tries to assert whose story to read produces a
validation error rather than a read. This is stronger than checking the value
afterwards, because it removes the field a check could be forgotten on, and
``test_assistant_tools.py`` asserts it over every registered schema so it cannot
erode as Phases 3-6 add tools.

Model output is untrusted even when it matches a schema. The bounds here are the
first of two checks; Phase 3 re-validates at the execution boundary, where the
result sizes these arguments imply are also capped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from assistant.protocol import (
    MAX_ENTITY_NAME_CHARS,
    MAX_ID_CHARS,
    MAX_PLAN_BEAT_CHARS,
    MAX_PLAN_BEATS,
    MAX_SELECTION_CHARS,
    MAX_STORY_CHANGES,
    MAX_SUMMARY_CHARS,
    ProposeEditorEditArgs,
    ProposeStoryChangesArgs,
    ScenePlan,
    ScenePlanFields,
    StoryChangeDraft,
    StrictModel,
)
from assistant.specialists.base import FocusKind, SpecialistId

MAX_QUERY_CHARS = 500
MAX_TOOL_RESULTS = 20
MAX_CHAPTER_WINDOW_CHARS = 20_000
MAX_RESEARCH_RESULTS = 5
MAX_BRIEF_CHARS = 1_000
MAX_FOCUS_REFS = 6
MAX_FOCUS_REF_CHARS = 500

EntityKind = Literal["character", "place", "plot"]

# Every spelling of "who is asking" and "which story", in both cases. A tool
# argument model that declares one of these has reopened the hole the
# ToolContext split exists to close.
IDENTITY_FIELD_NAMES = frozenset(
    {
        "uid",
        "user_id",
        "userId",
        "owner_id",
        "ownerId",
        "story_id",
        "storyId",
        "firebase_token",
        "firebaseToken",
    }
)


@dataclass(frozen=True)
class ToolContext:
    """Server-owned execution scope. Never serialized into a model prompt.

    Frozen, and a plain dataclass rather than a pydantic model on purpose: there
    is no ``model_validate`` on it, so there is no code path that builds one
    from parsed JSON.
    """

    user_id: str
    story_id: str


class GetStoryOverviewArgs(StrictModel):
    """Metadata and ordered chapter titles. Scope comes entirely from context."""


class SearchStoryArgs(StrictModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    limit: int = Field(default=8, ge=1, le=MAX_TOOL_RESULTS)


class ListStoryEntitiesArgs(StrictModel):
    kind: EntityKind
    limit: int = Field(default=20, ge=1, le=MAX_TOOL_RESULTS)


class GetStoryEntityArgs(StrictModel):
    kind: EntityKind
    entity_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)


class ReadChapterArgs(StrictModel):
    """A bounded window, so a read cannot pull a whole manuscript into a prompt."""

    chapter_id: str = Field(
        min_length=1,
        max_length=MAX_ID_CHARS,
        description=(
            "Exact chapter_id from the story roster or get_story_overview; "
            "never a title or chapter number."
        ),
    )
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=8_000, ge=1, le=MAX_CHAPTER_WINDOW_CHARS)


class ReadCurrentEditorArgs(StrictModel):
    """The live buffer the browser supplied on the run request, not a fresh read."""

    selection_only: bool = True


class ApplyEditorEditArgs(StrictModel):
    proposal_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)


class ProposeEditorEditDraft(StrictModel):
    """Model-authored content; the server supplies every editor coordinate."""

    summary: str = Field(min_length=1, max_length=MAX_SUMMARY_CHARS)
    replacement_text: str = Field(
        default="", min_length=0, max_length=MAX_SELECTION_CHARS
    )


class ProposeStoryChangesDraft(StrictModel):
    """Propose creating or updating characters, places, plot lines, plot events or
    story memory entries.

    Nothing is saved until the writer approves. Include only the fields that
    change and keep each one concise. Use ids exactly as a read tool returned
    them. Call this tool alone, never alongside another tool.
    """

    summary: str = Field(min_length=1, max_length=MAX_SUMMARY_CHARS)
    reason: Optional[str] = Field(
        default=None, min_length=1, max_length=MAX_SUMMARY_CHARS
    )
    changes: list[StoryChangeDraft] = Field(min_length=1, max_length=MAX_STORY_CHANGES)


class ProposeScenePlanDraft(ScenePlanFields):
    """Propose an outline for one scene: where it goes, whose view, how long,
    and its beats in order. Nothing is written until the writer approves the
    plan; approving it drafts the scene beat by beat. Call this tool alone.
    """

    chapter: str = Field(
        min_length=1,
        max_length=MAX_ENTITY_NAME_CHARS,
        description=(
            "The chapter the scene belongs in: its exact title, its number in "
            "reading order, or its id."
        ),
    )


class DraftScenePlanArgs(StrictModel):
    proposal_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)


class DraftPlanBeatArgs(StrictModel):
    """Progress on an approved plan: one beat being drafted."""

    index: int = Field(ge=0, lt=MAX_PLAN_BEATS)
    summary: str = Field(min_length=1, max_length=MAX_PLAN_BEAT_CHARS)


class ApplyStoryChangesArgs(StrictModel):
    proposal_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)


class FocusRef(StrictModel):
    kind: FocusKind
    ref: str = Field(
        min_length=1,
        max_length=MAX_FOCUS_REF_CHARS,
        description=(
            "The entity's exact name as the story roster shows it, or its id. "
            "For a chapter, its title or its number. For an event, its name."
        ),
    )


class ConsultSpecialistArgs(StrictModel):
    """Ask one specialist for a judgement on this story.

    The specialist sees only the brief and the story material the server
    gathers for what focus names, so name every character, place, plot line or
    chapter the question is about. Names from the roster work; you do not need
    to look ids up first. Its answer is advice for you to weigh, not something
    to forward verbatim.
    """

    specialist: SpecialistId
    brief: str = Field(
        min_length=1,
        max_length=MAX_BRIEF_CHARS,
        description="What you want judged, in your own words. One question.",
    )
    focus: list[FocusRef] = Field(default_factory=list, max_length=MAX_FOCUS_REFS)
    review: bool = Field(
        default=False,
        description=(
            "True to also show this specialist what other specialists found "
            "earlier in this reply, so it can agree or disagree. Once per reply."
        ),
    )


class ResearchWebArgs(StrictModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    max_results: int = Field(default=3, ge=1, le=MAX_RESEARCH_RESULTS)


class UpdateStoryVoiceProfileArgs(StrictModel):
    """Remember one clearly story-wide prose instruction as an assistant note.

    The note must quote the writer's exact words from a story-wide direction
    in the current message. Scene or chapter directions remain local. This
    changes no manuscript text, point of view, tense, or writer-authored note.
    """

    note: str = Field(min_length=8, max_length=240)
    reason: str = Field(min_length=8, max_length=500)


# Read tools are always available; the other two families are gated on the
# server flags declared in P0-T4, which today gate nothing else because no
# executor exists yet.
READ_TOOLS: dict[str, type[BaseModel]] = {
    "get_story_overview": GetStoryOverviewArgs,
    "search_story": SearchStoryArgs,
    "list_story_entities": ListStoryEntitiesArgs,
    "get_story_entity": GetStoryEntityArgs,
    "read_chapter": ReadChapterArgs,
    "read_current_editor": ReadCurrentEditorArgs,
}

EDIT_TOOLS: dict[str, type[BaseModel]] = {
    "propose_editor_edit": ProposeEditorEditArgs,
    "apply_editor_edit": ApplyEditorEditArgs,
}

# Only proposals are provider-facing in Phase 5. The apply schema is retained
# for the synthesized browser approval part and continuation validation.
MODEL_EDIT_TOOLS: dict[str, type[BaseModel]] = {
    "propose_editor_edit": ProposeEditorEditDraft,
}

# Same split as the editor tools: the model drafts, the server binds revisions,
# and the apply half is synthesized for the browser's approval round.
ENTITY_TOOLS: dict[str, type[BaseModel]] = {
    "propose_story_changes": ProposeStoryChangesArgs,
    "apply_story_changes": ApplyStoryChangesArgs,
}

MODEL_ENTITY_TOOLS: dict[str, type[BaseModel]] = {
    "propose_story_changes": ProposeStoryChangesDraft,
}

# The model proposes a plan; the approval and the per-beat progress parts are
# synthesized by the server, never offered to the model.
PLAN_TOOLS: dict[str, type[BaseModel]] = {
    "propose_scene_plan": ScenePlan,
    "draft_scene_plan": DraftScenePlanArgs,
    "draft_plan_beat": DraftPlanBeatArgs,
}

MODEL_PLAN_TOOLS: dict[str, type[BaseModel]] = {
    "propose_scene_plan": ProposeScenePlanDraft,
}

SPECIALIST_TOOLS: dict[str, type[BaseModel]] = {
    "consult_specialist": ConsultSpecialistArgs,
}

RESEARCH_TOOLS: dict[str, type[BaseModel]] = {
    "research_web": ResearchWebArgs,
}

VOICE_TOOLS: dict[str, type[BaseModel]] = {
    "update_story_voice_profile": UpdateStoryVoiceProfileArgs,
}

# Adding a tool here also requires a ``Capability`` in ``assistant/help.py``:
# the browser renders /help from that catalog without asking the model, and
# ``tests/test_assistant_help.py`` asserts the catalog partitions this map, so
# an undescribed tool fails rather than going quietly unmentioned.
TOOL_SCHEMAS: dict[str, type[BaseModel]] = {
    **READ_TOOLS,
    **EDIT_TOOLS,
    **ENTITY_TOOLS,
    **PLAN_TOOLS,
    **SPECIALIST_TOOLS,
    **RESEARCH_TOOLS,
    **VOICE_TOOLS,
}

# Tools whose effect requires explicit user approval before it is applied.
# The propose_* tools are absent on purpose: producing a proposal changes nothing.
APPROVAL_REQUIRED = frozenset(
    {"apply_editor_edit", "apply_story_changes", "draft_scene_plan"}
)


class UnknownToolError(ValueError):
    """The model named a tool outside the server-owned allowlist."""


def available_tools(
    *,
    edits_enabled: bool,
    research_enabled: bool,
    entity_proposals_enabled: bool = True,
    specialists_enabled: bool = True,
    plan_enabled: bool = False,
    voice_enabled: bool = True,
) -> dict[str, type[BaseModel]]:
    """The allowlist for one run. Server-owned; a model cannot widen it."""
    tools = dict(READ_TOOLS)
    if plan_enabled:
        tools.update(MODEL_PLAN_TOOLS)
    if voice_enabled:
        tools.update(VOICE_TOOLS)
    if edits_enabled:
        tools.update(MODEL_EDIT_TOOLS)
    if entity_proposals_enabled:
        tools.update(MODEL_ENTITY_TOOLS)
    if specialists_enabled:
        tools.update(SPECIALIST_TOOLS)
    if research_enabled:
        tools.update(RESEARCH_TOOLS)
    return tools


def validate_tool_arguments(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Validate model-supplied arguments and return the normalized camelCase payload.

    Mirrors ``action_schemas.validate_action_parameters`` so the two validation
    entry points in this service behave the same way.
    """
    schema = TOOL_SCHEMAS.get(name)
    if schema is None:
        raise UnknownToolError(f"Unknown tool: {name}")
    validated = schema.model_validate(arguments)
    return validated.model_dump(by_alias=True, exclude_none=True)
