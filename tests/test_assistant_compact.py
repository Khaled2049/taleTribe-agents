"""`/compact`: one tool-free call whose summary is stored and used later."""

import pytest
from pydantic import ValidationError

from assistant.compact import MAX_COMPACT_INPUT_CHARS
from assistant.events import validate_event_sequence
from assistant.protocol import AgentRunRequest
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
    assert "Covers 4 earlier messages" in done.part.text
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


def saved(threaded):
    return threaded.threads[THREAD].get("summaryThrough")


async def test_the_cursor_stops_at_the_last_message_sent(threaded):
    # Two more exchanges, each alone near the budget: only the oldest whole
    # exchanges that fit go in, and the cursor moves over those alone.
    long = "x" * (MAX_COMPACT_INPUT_CHARS // 2)
    for text in ("Tell me everything.", long, "And again.", long):
        role = "assistant" if text == long else "user"
        threaded.seed_message(THREAD, role, text)
    provider = FakeProvider(SUMMARY_ROUND)

    await collect(provider, body=compact_body())

    transcript = provider.requests[0]["messages"][1]["parts"][0]["text"]
    assert "Writer: Who is Mina?" in transcript
    assert "Writer: Tell me everything." in transcript
    assert "Writer: And again." not in transcript
    assert saved(threaded) == 6


async def test_an_unanswered_or_running_turn_is_left_for_later(threaded):
    threaded.seed_message(THREAD, "user", "And Tam?")
    await collect(FakeProvider(SUMMARY_ROUND), body=compact_body())
    assert saved(threaded) == 4

    threaded.threads[THREAD].pop("summary")
    threaded.threads[THREAD].pop("summaryThrough")
    threaded.seed_message(THREAD, "assistant", "The ferry", status="incomplete")
    await collect(FakeProvider(SUMMARY_ROUND), body=compact_body())
    assert saved(threaded) == 4


async def test_a_turn_awaiting_approval_stops_the_cursor_wherever_it_is(threaded):
    # A proposal left pending, then more chat: the pending exchange is neither
    # summarised nor passed, so once approved it is still in the history.
    threaded.seed_message(THREAD, "user", "Add Tam.")
    threaded.seed_message(THREAD, "assistant", "Proposal.", status="requires_action")
    threaded.seed_message(THREAD, "user", "Also, the weather?")
    threaded.seed_message(THREAD, "assistant", "A storm.")
    provider = FakeProvider(SUMMARY_ROUND)

    await collect(provider, body=compact_body())

    transcript = provider.requests[0]["messages"][1]["parts"][0]["text"]
    assert "Add Tam." not in transcript and "A storm." not in transcript
    assert saved(threaded) == 4


async def test_a_full_page_keeps_its_last_exchange_for_the_next_page(
    threaded, monkeypatch
):
    monkeypatch.setattr("assistant.compact.MAX_COMPACT_MESSAGES", 4)
    await collect(FakeProvider(SUMMARY_ROUND), body=compact_body())
    # u1 a1 u2 a2 fill the page; a2's turn may continue past it.
    assert saved(threaded) == 2


async def test_text_then_an_error_saves_nothing(threaded):
    provider = FakeProvider(
        [
            {"type": "text_delta", "text": "- Mina wants"},
            {"type": "error", "error": {"code": "provider_unavailable"}},
        ]
    )
    events = await collect(provider, body=compact_body())

    validate_event_sequence(events)
    assert "summary" not in threaded.threads[THREAD]
    done = [e for e in events if e.type == "text.done"][-1]
    assert "nothing changed" in done.part.text
    # Nothing claims the summary replaced anything.
    assert "Covers" not in done.part.text and "instead of" not in done.part.text


@pytest.mark.parametrize("text", ["Summarise our chat", "/compact the fight scene"])
def test_compact_mode_needs_the_command_text(text):
    # History tells a /compact exchange by its text, so the two must agree.
    body = {**compact_body(), "userId": "uid-1"}
    body["message"] = {"role": "user", "parts": [{"type": "text", "text": text}]}
    with pytest.raises(ValidationError, match="compact"):
        AgentRunRequest.model_validate(body)


async def test_a_summary_cut_off_at_the_token_limit_saves_nothing(threaded):
    provider = FakeProvider(
        [
            {"type": "text_delta", "text": "- Mina wants"},
            {"type": "done", "finish_reason": "length"},
        ]
    )
    await collect(provider, body=compact_body())
    assert "summary" not in threaded.threads[THREAD]


async def test_a_truncation_during_the_call_refuses_the_summary(threaded):
    class Truncating(FakeProvider):
        async def chat_stream(self, *args, **kwargs):
            # Another tab truncates while the model is writing.
            threaded.threads[THREAD]["historyGeneration"] += 1
            async for event in super().chat_stream(*args, **kwargs):
                yield event

    events = await collect(Truncating(SUMMARY_ROUND), body=compact_body())

    assert "summary" not in threaded.threads[THREAD]
    done = [e for e in events if e.type == "text.done"][-1]
    assert "couldn’t be saved" in done.part.text
