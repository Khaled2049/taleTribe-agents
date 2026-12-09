"""The writer's story memory, rendered for the assistant's prompts.

Memory is owner-only story data the writer keeps (story-data
``/v1/stories/{id}/memory``). It is read on every run and handed to the model
as data, grouped by section, with each entry's id so a proposal can name it.
"""

from __future__ import annotations

import logging
from typing import Any

from agents.storyAgent.utils import sanitize_for_prompt
from assistant.protocol import MEMORY_SECTIONS
from mcp_server import story_data

logger = logging.getLogger(__name__)

SECTION_LABELS = {
    "rules": "Rules",
    "world": "World",
    "timeline": "Timeline",
    "style": "Style",
    "notes": "Notes",
}
# story-data caps memory at 6,000 characters; ids and headings add the rest.
MAX_MEMORY_PROMPT_CHARS = 9_000


async def load_story_memory(uid: str, story_id: str) -> list[dict[str, Any]]:
    """The memory entries, or none when story-data cannot be reached."""
    try:
        doc = await story_data.client().get_story_memory(uid, story_id)
    except Exception:  # A memory outage must not stop a run.
        logger.warning("assistant_story_memory_unavailable")
        return []
    entries = doc.get("entries") if isinstance(doc, dict) else None
    return [e for e in entries or [] if isinstance(e, dict) and e.get("text")]


def render_story_memory(entries: list[dict[str, Any]], *, with_ids: bool) -> str:
    """Entries grouped by section in a fixed order; empty when there are none."""
    blocks: list[str] = []
    for section in MEMORY_SECTIONS:
        lines = [
            (f"- [{entry.get('id')}] " if with_ids else "- ")
            + " ".join(str(entry.get("text")).split())
            for entry in entries
            if entry.get("section") == section
        ]
        if lines:
            blocks.append(f"{SECTION_LABELS[section]}:\n" + "\n".join(lines))
    return sanitize_for_prompt("\n\n".join(blocks), MAX_MEMORY_PROMPT_CHARS)
