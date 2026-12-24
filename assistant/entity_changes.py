"""Story-change proposals: binding a model's draft to the story as it is now.

The model writes *what* should change. Everything that says *which row, at
which revision* is read here from story-data, inside the run's server-owned
scope, so a proposal can never name an entity outside the story or carry a
revision the model made up. Nothing in this module writes: an approved proposal
is applied by the browser with the writer's own token and ``If-Match``.

A draft the server cannot bind is the model's recoverable mistake, so it comes
back as ``ProposalRejected`` and the loop hands the reason to the model as a
tool result rather than failing the run.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from assistant.plot_links import chapter_labels
from assistant.protocol import (
    MAX_ENTITY_NAME_CHARS,
    MAX_STORY_CHANGES,
    STORY_CHANGE_FIELDS,
    UNASSIGNED_CHAPTER,
    BoundReference,
    EntityContinuation,
    InlineTarget,
    ProposeStoryChangesArgs,
    StoryChange,
    StoryChangeDraft,
    StoryChangeFields,
)
from assistant.tools import ProposeStoryChangesDraft, ToolContext
from mcp_server import data, story_data

COLLECTION_BY_KIND = {"character": "characters", "place": "places", "plot": "plots"}
MAX_LISTED_NAMES = 12


class ProposalRejected(Exception):
    """The draft cannot be bound. The message is safe to show the model."""


def _label(value: Any) -> str:
    text = str(value or "").strip() or "Unnamed"
    return text[:MAX_ENTITY_NAME_CHARS]


def _revision(record: dict[str, Any]) -> int:
    revision = record.get("revision")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
        raise story_data.StoryDataError("entity has no revision")
    return revision


class _StoryReader:
    """Per-proposal read cache, so five changes do not mean five roster reads."""

    def __init__(self, ctx: ToolContext) -> None:
        self._ctx = ctx
        self._client = story_data.client()
        self._rosters: dict[str, list[dict[str, Any]]] = {}
        self._plots: dict[str, Optional[dict[str, Any]]] = {}
        self._chapters: Optional[list[dict[str, Any]]] = None
        self._memory: Optional[list[dict[str, Any]]] = None

    async def memory(self) -> list[dict[str, Any]]:
        if self._memory is None:
            doc = await self._client.get_story_memory(
                self._ctx.user_id, self._ctx.story_id
            )
            entries = doc.get("entries") if isinstance(doc, dict) else None
            self._memory = [e for e in entries or [] if isinstance(e, dict)]
        return self._memory

    async def chapters(self) -> list[dict[str, Any]]:
        if self._chapters is None:
            rows = await self._client.list_chapter_index(
                self._ctx.user_id, self._ctx.story_id
            )
            self._chapters = [row for row in rows or [] if isinstance(row, dict)]
        return self._chapters

    async def roster(self, collection: str) -> list[dict[str, Any]]:
        if collection not in self._rosters:
            rows = await self._client.list_entities(
                self._ctx.user_id, self._ctx.story_id, collection
            )
            self._rosters[collection] = [row for row in rows if isinstance(row, dict)]
        return self._rosters[collection]

    async def entity(self, collection: str, entity_id: str) -> Optional[dict[str, Any]]:
        try:
            return await self._client.get_entity(
                self._ctx.user_id, self._ctx.story_id, collection, entity_id
            )
        except story_data.NotFound:
            return None

    async def plot(self, plot_line_id: str) -> Optional[dict[str, Any]]:
        if plot_line_id not in self._plots:
            self._plots[plot_line_id] = await self.entity("plots", plot_line_id)
        return self._plots[plot_line_id]


async def inline_context(
    target: InlineTarget, ctx: ToolContext
) -> Optional[dict[str, Any]]:
    """Read the exact row the writer saw. Exclude unrelated and private fields."""
    await data.get_owned_story(ctx.story_id, ctx.user_id)
    reader = _StoryReader(ctx)
    if target.kind == "event":
        lines = await reader.roster("plots")
        line = next((p for p in lines if p.get("id") == target.plot_line_id), None)
        rows = (line or {}).get("events") or []
    else:
        rows = await reader.roster(COLLECTION_BY_KIND[target.kind])
    row = next((e for e in rows if e.get("id") == target.entity_id), None)
    if not row or _revision(row) != target.revision:
        return None
    keys = {
        StoryChangeFields.model_fields[k].alias or k
        for k in STORY_CHANGE_FIELDS[target.kind]
    }
    if target.kind == "event":
        keys.add("chapterId")
    return {
        k: str(v)[:1500] if isinstance(v, str) else v
        for k, v in row.items()
        if k in keys
    }


async def _check_event_references(
    change: StoryChangeDraft, reader: _StoryReader
) -> None:
    for collection, ids in (
        ("characters", change.fields.character_ids or []),
        ("places", [change.fields.location_id] if change.fields.location_id else []),
    ):
        if not ids:
            continue
        known = {str(row.get("id")) for row in await reader.roster(collection)}
        missing = [entity_id for entity_id in ids if entity_id not in known]
        if missing:
            raise ProposalRejected(
                f"Unknown {collection} id(s): {', '.join(missing)}. An event can "
                "only reference entities that already exist; create them in an "
                "earlier proposal."
            )


def _find(rows: list[dict[str, Any]], ref: str) -> list[dict[str, Any]]:
    """Rows a reference could mean: an exact id, else a case-insensitive name."""
    by_id = [row for row in rows if str(row.get("id")) == ref]
    if by_id:
        return by_id
    wanted = ref.strip().casefold()
    return [
        row for row in rows if str(row.get("name") or "").strip().casefold() == wanted
    ]


def _names(rows: list[dict[str, Any]]) -> str:
    return ", ".join(_label(row.get("name")) for row in rows[:MAX_LISTED_NAMES])


def _one(rows: list[dict[str, Any]], ref: str, noun: str) -> Optional[dict[str, Any]]:
    matches = _find(rows, ref)
    if len(matches) > 1:
        raise ProposalRejected(
            f"More than one {noun} is called {ref!r}. Use an id: "
            + ", ".join(str(row.get("id")) for row in matches[:MAX_LISTED_NAMES])
            + "."
        )
    return matches[0] if matches else None


def _plot_holding_event(
    plots: list[dict[str, Any]], ref: str
) -> Optional[tuple[dict[str, Any], dict[str, Any]]]:
    """The (plot line, event) a reference names, when exactly one event matches."""
    found = [
        (line, event)
        for line in plots
        for event in _find(
            [e for e in line.get("events") or [] if isinstance(e, dict)], ref
        )
    ]
    return found[0] if len(found) == 1 else None


_CHAPTER_NUMBER = re.compile(r"^(?:chapter\s*)?(\d+)$", re.IGNORECASE)


async def _bind_chapter(ref: str, reader: _StoryReader) -> BoundReference:
    """A chapter by id, exact title or number in reading order; or unassigned."""
    if ref.strip().casefold() == UNASSIGNED_CHAPTER:
        return BoundReference(id=None, label="Unassigned")
    chapters = await reader.chapters()
    labels = chapter_labels(chapters)
    ordered = list(labels)  # chapter ids in reading order
    listing = ", ".join(list(labels.values())[:MAX_LISTED_NAMES]) or "none yet"

    matches = [c for c in chapters if str(c.get("id")) == ref]
    if not matches:
        wanted = ref.strip().casefold()
        matches = [
            c
            for c in chapters
            if str(c.get("title") or "").strip().casefold() == wanted
        ]
    if len(matches) > 1:
        raise ProposalRejected(
            f"More than one chapter is called {ref!r}. Name it by number: "
            + ", ".join(labels[str(c.get("id"))] for c in matches[:MAX_LISTED_NAMES])
            + "."
        )
    if not matches:
        number = _CHAPTER_NUMBER.match(ref.strip())
        if number and 1 <= int(number.group(1)) <= len(ordered):
            chapter_id = ordered[int(number.group(1)) - 1]
            return BoundReference(id=chapter_id, label=labels[chapter_id])
        raise ProposalRejected(
            f"No chapter is called {ref!r}. This story's chapters: {listing}. "
            'Use "unassigned" to take the event out of its chapter.'
        )
    chapter_id = str(matches[0].get("id"))
    return BoundReference(id=chapter_id, label=labels[chapter_id])


def memory_key(entry_text: str) -> str:
    """Memory text as compared for duplicates: case and whitespace runs aside,
    as the prompt renders it."""
    return " ".join(entry_text.split()).casefold()


def _memory_label(entry_text: str) -> str:
    text = " ".join(entry_text.split())
    return text if len(text) <= 120 else text[:119] + "…"


async def _bind_memory(change: StoryChangeDraft, reader: _StoryReader) -> StoryChange:
    """A memory entry by id or exact text, bound to that entry's own revision."""
    entries = await reader.memory()
    wanted = memory_key(change.fields.text or "")
    if change.is_create:
        if any(memory_key(str(e.get("text") or "")) == wanted for e in entries):
            raise ProposalRejected(
                "Story memory already holds that entry. Propose an update instead."
            )
        return StoryChange(
            operation=change.operation,
            fields=change.fields,
            label=_memory_label(change.fields.text or ""),
        )
    assert change.entity_id is not None  # enforced by the schema
    ref = change.entity_id.strip()
    matches = [e for e in entries if str(e.get("id")) == ref] or [
        e for e in entries if memory_key(str(e.get("text") or "")) == memory_key(ref)
    ]
    if len(matches) != 1:
        raise ProposalRejected(
            f"No single story memory entry is {ref!r}. Name it by the id shown "
            "in <story_memory>."
        )
    entry = matches[0]
    return StoryChange(
        operation=change.operation,
        entity_id=str(entry.get("id")),
        fields=change.fields,
        base_revision=_revision(entry),
        label=_memory_label(str(entry.get("text") or "")),
    )


def normalize_plot_draft(arguments: dict[str, Any]) -> dict[str, Any]:
    """Recover a chapter event submitted as a line, before strict validation."""
    changes = arguments.get("changes")
    if not isinstance(changes, list):
        return arguments
    normalized = []
    for change in changes:
        if isinstance(change, dict) and change.get("plotLineId"):
            fields = change.get("fields")
            operation = change.get("operation")
            if isinstance(fields, dict) and (
                operation == "event.create"
                or (operation == "plot.create" and fields.get("chapter"))
            ):
                fields = fields.copy()
                for source, target in (
                    ("description", "content"),
                    ("significance", "notes"),
                ):
                    if fields.get(source) and not fields.get(target):
                        fields[target] = fields.pop(source)
                change = {**change, "operation": "event.create", "fields": fields}
        normalized.append(change)
    return {**arguments, "changes": normalized}


async def _bind_change(
    change: StoryChangeDraft, reader: _StoryReader, new_line: Optional[str] = None
) -> StoryChange:
    """Resolve one change's targets.

    A reference may be an id or an exact name. The model works from a roster of
    names and from search hits whose id is the *event's*, so insisting on the
    right kind of id sent it in circles; the server knows which row was meant.
    """
    if change.kind == "memory":
        return await _bind_memory(change, reader)
    base_revision: Optional[int] = None
    label = _label(change.fields.name)
    entity_id = change.entity_id
    plot_line_id = change.plot_line_id
    bound_chapter: Optional[BoundReference] = None

    if change.kind == "event":
        assert plot_line_id is not None  # enforced by the schema
        plots = await reader.roster("plots")
        plot = (
            {"id": new_line, "events": []}
            if new_line
            else _one(plots, plot_line_id, "plot line")
        )
        held = None
        if not change.is_create:
            assert entity_id is not None  # enforced by the schema
            held = _plot_holding_event(plots, entity_id)
            # An event names its own plot line, so a wrong plotLineId is fixable.
            if plot is None and held is not None:
                plot = held[0]
        if plot is None:
            raise ProposalRejected(
                f"No plot line is called {plot_line_id!r}. This story's plot "
                f"lines: {_names(plots) or 'none yet'}."
            )
        plot_line_id = str(plot.get("id"))
        await _check_event_references(change, reader)
        events = [e for e in plot.get("events") or [] if isinstance(e, dict)]
        if change.is_create:
            if any(
                str(event.get("name") or "").strip().casefold() == label.casefold()
                for event in events
            ):
                raise ProposalRejected(
                    f"An event named {label!r} already exists in plot line "
                    f"{_label(plot.get('name'))!r}. Propose an update to it instead."
                )
        else:
            assert entity_id is not None
            event = _one(events, entity_id, "event")
            if event is None:
                raise ProposalRejected(
                    f"No event is called {entity_id!r} in plot line "
                    f"{_label(plot.get('name'))!r}. Its events: "
                    f"{_names(events) or 'none yet'}."
                )
            entity_id = str(event.get("id"))
            base_revision = _revision(event)
            label = _label(event.get("name"))
        if change.fields.chapter is not None:
            bound_chapter = await _bind_chapter(change.fields.chapter, reader)
    else:
        collection = COLLECTION_BY_KIND[change.kind]
        rows = await reader.roster(collection)
        if change.is_create:
            wanted = label.casefold()
            for row in rows:
                if str(row.get("name") or "").strip().casefold() == wanted:
                    raise ProposalRejected(
                        f"A {change.kind} named {label!r} already exists. "
                        "Propose an update to it instead."
                    )
        else:
            assert entity_id is not None  # enforced by the schema
            noun = "plot line" if change.kind == "plot" else change.kind
            current = _one(rows, entity_id, noun)
            if current is None:
                hint = ""
                if change.kind == "plot":
                    held = _plot_holding_event(rows, entity_id)
                    if held is not None:
                        hint = (
                            f" That is the event {_label(held[1].get('name'))!r} in "
                            f"plot line {_label(held[0].get('name'))!r}: use "
                            "event.update for the event, or name the plot line."
                        )
                raise ProposalRejected(
                    f"No {noun} is called {entity_id!r}.{hint} This story's "
                    f"{noun}s: {_names(rows) or 'none yet'}."
                )
            entity_id = str(current.get("id"))
            base_revision = _revision(current)
            label = _label(current.get("name"))

    return StoryChange(
        operation=change.operation,
        entity_id=entity_id,
        plot_line_id=plot_line_id,
        fields=change.fields,
        base_revision=base_revision,
        label=label,
        bound_chapter=bound_chapter,
    )


async def bind_story_changes(
    draft: ProposeStoryChangesDraft, ctx: ToolContext
) -> ProposeStoryChangesArgs:
    """Resolve every target against story-data and attach its current revision."""
    await data.get_owned_story(ctx.story_id, ctx.user_id)
    reader = _StoryReader(ctx)

    # A new line and its events are reviewed and saved as one contiguous group.
    # The temporary reference never goes to story-data.
    changes: list[StoryChange] = []
    new_lines: dict[str, str] = {}
    for change in draft.changes:
        ref = None
        if change.operation == "event.create" and change.plot_line_id:
            name = change.plot_line_id.strip()
            line_key = name.casefold()
            if not new_lines and not await reader.roster("plots") and name:
                # First event on an empty board: make the implied line explicit.
                if (
                    len(draft.changes) >= MAX_STORY_CHANGES
                    or len(name) > MAX_ENTITY_NAME_CHARS
                ):
                    raise ProposalRejected("Include a plot.create before its events.")
                line = StoryChangeDraft(operation="plot.create", fields={"name": name})
                new_lines[line_key] = f"new-plot:{len(changes)}"
                changes.append(await _bind_change(line, reader))
            ref = new_lines.get(line_key)
            if (
                ref
                and ref != f"new-plot:{len(changes) - 1}"
                and changes[-1].plot_line_id != ref
            ):
                raise ProposalRejected(
                    "Group each new line's events immediately after plot.create."
                )
        bound = await _bind_change(change, reader, ref)
        if change.operation == "plot.create":
            new_lines[bound.label.casefold()] = f"new-plot:{len(changes)}"
        changes.append(bound)

    # Checked on resolved ids, so a name and an id for one row still collide.
    created: set[tuple[str, str, str]] = set()
    targets: set[tuple[str, str]] = set()
    for bound in changes:
        if bound.is_create:
            if bound.kind == "memory":
                name = memory_key(bound.fields.text or "")
            else:
                name = (bound.label or "").casefold()
            create_key = (bound.kind, bound.plot_line_id or "", name)
            if create_key in created:
                if bound.kind == "memory":
                    raise ProposalRejected(
                        "The proposal adds the same memory entry twice."
                    )
                scope = " in the same plot line" if bound.kind == "event" else ""
                raise ProposalRejected(
                    f"The proposal creates two {bound.kind}s with the same name{scope}."
                )
            created.add(create_key)
            continue
        key = (bound.kind, str(bound.entity_id))
        if key in targets:
            # The first update moves the revision, so the second would be stale.
            raise ProposalRejected(
                f"The proposal updates {bound.kind} {bound.label!r} twice. "
                "Combine the fields into one change."
            )
        targets.add(key)

    return ProposeStoryChangesArgs(
        summary=draft.summary, reason=draft.reason, changes=changes
    )


def validate_entity_continuation(
    continuation: EntityContinuation, *, expected_proposal_id: str
) -> None:
    """Check the decision and the per-change results agree with each other."""
    if continuation.proposal_id != expected_proposal_id:
        raise ValueError("proposal linkage is invalid")
    results = continuation.results
    count = len(continuation.proposal.changes)
    if continuation.decision in ("applied", "apply_failed"):
        if results is None or [item.index for item in results] != list(range(count)):
            raise ValueError("apply continuations report every change in order")
        all_applied = all(item.status == "applied" for item in results)
        if all_applied != (continuation.decision == "applied"):
            raise ValueError("decision does not match the reported results")
    elif results is not None:
        raise ValueError("non-apply continuation cannot carry results")
    if continuation.decision == "revision_requested" and not continuation.feedback:
        raise ValueError("revision feedback is required")


def _noun(change: StoryChange) -> str:
    if change.kind == "memory":
        return f"story memory entry “{change.label}”"
    kind = "plot line" if change.kind == "plot" else change.kind
    return f"{kind} {change.label}"


def describe_change(change: StoryChange) -> str:
    if change.kind == "memory":
        verb = "remembered" if change.is_create else "updated"
        return f"{verb} {_noun(change)}"
    verb = "created" if change.is_create else "updated"
    return f"{verb} {_noun(change)}"


def resolution_text(continuation: EntityContinuation) -> str:
    """The persisted reply for a settled approval.

    History replays text parts only, so this sentence is how the next turn
    knows what was proposed and what actually landed.
    """
    changes = continuation.proposal.changes
    if continuation.decision == "rejected":
        return "Left the story unchanged."
    results = continuation.results or []
    applied = [
        describe_change(changes[item.index])
        for item in results
        if item.status == "applied"
    ]
    if continuation.decision == "applied":
        return f"Saved: {'; '.join(applied)}."
    reasons = {
        "stale": "it changed since I proposed this",
        "failed": "the save failed",
        "skipped": "an earlier change did not save",
    }
    missed = [
        f"{_noun(changes[item.index])} ({reasons[item.status]})"
        for item in results
        if item.status != "applied"
    ]
    saved = f"Saved: {'; '.join(applied)}. " if applied else ""
    return f"{saved}Not saved: {'; '.join(missed)}."
