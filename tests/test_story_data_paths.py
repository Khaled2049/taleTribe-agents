"""An id is one path segment. It must not be able to address another resource."""

import httpx
import pytest

from mcp_server import story_data

URL = "https://story-data.example.run.app"
OWN = "11111111-1111-1111-1111-111111111111"


@pytest.fixture
def recorder():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.raw_path.decode())
        return httpx.Response(200, json={})

    client = story_data.StoryDataClient(URL, "dev-token")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, seen


CALLS = [
    lambda c, bad: c.get_chapter("u", OWN, bad),
    lambda c, bad: c.get_entity("u", OWN, "characters", bad),
    lambda c, bad: c.get_assistant_thread("u", OWN, bad),
    lambda c, bad: c.list_assistant_messages("u", OWN, bad),
    lambda c, bad: c.update_chapter("u", OWN, bad, {}, "1"),
]


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize(
    "bad", ["../../other/chapters/x", "x/../../y", "x?content=false", "x#frag", "a\\b"]
)
async def test_an_id_stays_inside_its_own_segment(recorder, call, bad):
    client, seen = recorder
    await call(client, bad)
    path = seen[0]
    assert path.startswith(f"/v1/stories/{OWN}/")
    assert ".." not in path.split("/")
    clean: list[str] = []
    recorder[0]._client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: (
                clean.append(r.url.raw_path.decode()),
                httpx.Response(200, json={}),
            )[1]
        )
    )
    await call(client, "plain")
    assert path.count("/") == clean[0].count("/")
    assert path.partition("?")[2] == clean[0].partition("?")[2]


@pytest.mark.parametrize("bad", ["", ".", ".."])
async def test_dot_segments_are_not_sent(recorder, bad):
    client, seen = recorder
    for call in CALLS:
        with pytest.raises(story_data.NotFound):
            await call(client, bad)
    with pytest.raises(story_data.NotFound):
        await client.get_story("u", bad)
    assert seen == []


async def test_ordinary_ids_are_unchanged(recorder):
    client, seen = recorder
    await client.get_chapter("u", OWN, OWN)
    assert seen == [f"/v1/stories/{OWN}/chapters/{OWN}"]
