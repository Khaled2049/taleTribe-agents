"""Scene plans: plan mode's proposal, and drafting an approved plan.

In plan mode the model outlines a scene with ``propose_scene_plan``. The server
binds the chapter the way an event's chapter is bound, so a plan can only point
into this story, and the run pauses for the writer's approval. An approved plan
(possibly edited by the writer) is drafted one beat at a time; each beat is one
drafter call that sees the plan and the end of what has been written so far.
"""

from __future__ import annotations

from assistant.entity_changes import ProposalRejected, _bind_chapter, _StoryReader
from assistant.protocol import PlanContinuation, ScenePlan
from assistant.tools import ProposeScenePlanDraft, ToolContext
from mcp_server import data

# How much of the scene so far each beat sees, to continue without a seam.
PRIOR_TEXT_CHARS = 1_500
# Below this a beat is not worth a model call's framing; above, the plan cap holds.
MIN_BEAT_WORDS = 80


async def bind_scene_plan(draft: ProposeScenePlanDraft, ctx: ToolContext) -> ScenePlan:
    """Resolve the plan's chapter in this story. Raises ``ProposalRejected``."""
    await data.get_owned_story(ctx.story_id, ctx.user_id)
    bound = await _bind_chapter(draft.chapter, _StoryReader(ctx))
    if bound.id is None:
        raise ProposalRejected(
            "A plan needs a chapter to draft into. Name an existing chapter."
        )
    return ScenePlan(**draft.model_dump(), bound_chapter=bound)


def beat_words(plan: ScenePlan) -> int:
    return max(MIN_BEAT_WORDS, plan.target_words // len(plan.beats))


def beat_brief(plan: ScenePlan, index: int, written: str) -> str:
    """The drafter's instructions for one beat: the plan, the beat, the seam."""
    beats = "\n".join(
        f"{number}. {beat.summary}" + ("  <- write this beat" if i == index else "")
        for i, beat in enumerate(plan.beats)
        for number in [i + 1]
    )
    lines = [
        f"Draft beat {index + 1} of {len(plan.beats)} of the writer's approved "
        f"scene plan, about {beat_words(plan)} words. Write only this beat; "
        "later beats come in later calls, so do not reach ahead or conclude "
        "the scene unless this is the last beat.",
        f"Scene: {plan.title}. Chapter: {plan.bound_chapter.label}.",
        f"Point of view: {plan.point_of_view or 'match the chapter'}.",
        f"Beats:\n{beats}",
    ]
    if plan.notes:
        lines.append(f"Writer's notes: {plan.notes}")
    if written.strip():
        tail = written[-PRIOR_TEXT_CHARS:]
        lines.append(
            "Continue directly from the scene so far, without repeating it. "
            f"It ends:\n{tail}"
        )
    else:
        lines.append("This is the opening of the scene.")
    return "\n\n".join(lines)


def decision_text(continuation: PlanContinuation) -> str:
    """The persisted reply for a plan the writer declined."""
    return "Set the plan aside. Nothing was written."
