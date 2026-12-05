"""`/compact`: one tool-free call whose summary is stored and used later."""

import pytest

from assistant.events import validate_event_sequence
from tests.test_assistant_run import owned_story  # noqa: F401
from tests.test_assistant_run import (
    BODY,
    FINAL_ROUND,
    FakeProvider,
    collect,
)

THREAD = "11111111-1111-4111-8111-111111111111"
SUMMARY_ROUND = [
    {"type": "text_delta", "text": "- Mina wants the lamp lit."},
    *FINAL_ROUND[1:],
]


def compact_body():
    return {
        **BODY,
        "threadId": THREAD,
        "mode": "compact",
        "message": {"role": "user", "parts": [{"type": "text", "text": "/compact"}]},
    }


@pytest.fixture
def threaded(owned_story):  # noqa: F811
    owned_story.seed_thread(THREAD, "story-1")
    for text in ("Who is Mina?", "The keeper.", "What does she want?", "The lamp."):
        role = "assistant" if text.startswith("The") else "user"
        owned_story.seed_message(THREAD, role, text)
    return owned_story


async def test_compact_summarises_and_stores_through_the_last_message(threaded):
    provider = FakeProvider(SUMMARY_ROUND)
    events = await collect(provider, body=compact_body())

    validate_event_sequence(events)
    request = provider.requests[0]
    assert request["tools"] == []
    transcript = request["messages"][1]["parts"][0]["text"]
    assert "Writer: Who is Mina?" in transcript and "Assistant: The lamp." in transcript
    thread = threaded.threads[THREAD]
    assert thread["summary"] == "- Mina wants the lamp lit."
    assert thread["summaryThrough"] == 4
    done = [e for e in events if e.type == "text.done"][-1]
    assert "covers 4 earlier messages" in done.part.text
    assert events[-1].type == "run.completed"


async def test_nothing_new_costs_no_model_call(threaded):
    threaded.threads[THREAD].update(summary="Old.", summaryThrough=4)
    provider = FakeProvider()
    events = await collect(provider, body=compact_body())

    assert provider.requests == []
    assert events[-1].type == "run.completed"


async def test_later_runs_carry_the_summary_not_the_covered_turns(threaded):
    threaded.threads[THREAD].update(
        summary="- Mina wants the lamp lit.", summaryThrough=4
    )
    threaded.seed_message(THREAD, "user", "And Tam?")
    threaded.seed_message(THREAD, "assistant", "The ferryman.")
    provider = FakeProvider(FINAL_ROUND)

    await collect(provider, body={**BODY, "threadId": THREAD})

    messages = provider.requests[0]["messages"]
    assert "<conversation_summary>" in messages[0]["parts"][0]["text"]
    assert [m["parts"][0]["text"] for m in messages[1:]] == [
        "And Tam?",
        "The ferryman.",
        "How many chapters?",
    ]
