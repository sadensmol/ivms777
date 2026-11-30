"""TECH-65: a private, read-only link to one memory or one album (design §3.2, §13, §13.1).

The owner makes the link from an Organize card, lists and revokes it on `/shares`, and a
viewer opens `/s/<token>` with no account. Time comes from `app.state.clock`."""

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from urllib.parse import urljoin, urlsplit

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, album_key_for_group, replace_memories, rewrite_memory
from albums.share_links import LinkOptions, create_memory_link
from feed.store import Presentation, save_presentation
from ingest.thumbs import thumb_key
from tests.factories import add_photo
from tests.fixtures import jpeg_bytes
from tests.i18n_qa.support import visible_text
from web.app import create_app

OWNER = 1
NOW = datetime(2026, 6, 10, 12, 0, tzinfo=UTC)
TODAY = "2026-06-10"
YESTERDAY = "2026-06-09"
TOMORROW = "2026-06-11"
LAST_SECOND_OF_TOMORROW = datetime(2026, 6, 11, 23, 59, 59, tzinfo=UTC)
DAY_AFTER_TOMORROW = datetime(2026, 6, 12, 0, 0, tzinfo=UTC)
LATER_EXPIRY = "2026-07-01"
UNKNOWN_TOKEN = "A" * 43
LINK_URL = re.compile(r"http://testserver/s/([A-Za-z0-9_-]+)")
TOKEN_SHAPE = re.compile(r"[A-Za-z0-9_-]{43,}")

LAKE_TITLE = "Lake day"
LAKE_DESCRIPTION = "Swimming at the lake before the storm"
OTHER_TITLE = "Grandma's garden"
EN_WORDS = "The water was cold and bright."
RU_WORDS = "Вода была холодной и яркой."
JULY_KEY = "month-2025-07"
JULY_TITLE = "July 2025"
JULY_DESCRIPTION = "3 photos, mostly X-T5."


class FixedClock:
    """`app.state.clock`: answers the time the test set last."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        test_client.app.state.clock = FixedClock(NOW)
        yield test_client


def add_photo_with_previews(client, photo_id: int, **columns: object) -> int:
    """One photo of the owner, with its grid and detail previews in derived storage."""
    ctx = client.app.state.context
    content_hash = f"{photo_id:064x}"
    add_photo(
        ctx.conn,
        photo_id=photo_id,
        content_hash=content_hash,
        thumb_key=thumb_key(content_hash, ctx.settings.thumb_grid_px),
        **columns,
    )
    for px in (ctx.settings.thumb_grid_px, ctx.settings.thumb_detail_px):
        ctx.derived.write(thumb_key(content_hash, px), jpeg_bytes())
    return photo_id


def add_memories(client, memories: Sequence[Memory]) -> list[int]:
    """Store `memories` as the owner's memories; their group ids, in the given order."""
    conn = client.app.state.context.conn
    replace_memories(conn, OWNER, list(memories))
    rows = conn.execute(
        "SELECT id FROM groups WHERE owner_id = ? AND kind = 'memory' ORDER BY id", (OWNER,)
    ).fetchall()
    return [int(row["id"]) for row in rows]


def memory_key(client, group_id: int) -> str:
    key = album_key_for_group(client.app.state.context.conn, OWNER, group_id)
    assert key is not None
    return key


def add_film(client, group_id: int, language: str, words: str, *, ready: bool = True) -> None:
    """A stored film of one memory in one language, with its narration WAV."""
    ctx = client.app.state.context
    narration_key = f"n-{group_id}-{language}.wav" if ready else None
    if narration_key is not None:
        ctx.audio.write(narration_key, b"RIFF\x24\x00\x00\x00WAVEfmt ")
    passages = [
        {
            "n": 0,
            "text": words,
            "start": 0.0,
            "end": 3.0,
            "photo": 0,
            "photo_id": None,
            "voice_asked": "",
            "voice_used": "af_heart",
        }
    ]
    script = {
        "token": "t",
        "narrator_asked": "",
        "narrator_used": "af_heart",
        "cards": [{"n": 0, "text": words}],
        "score_plan": [],
        "music_prompt": "calm",
    }
    save_presentation(
        ctx.conn,
        Presentation(
            group_id=group_id,
            language=language,
            signature="sig",
            timeline={
                "narration": words,
                "shots": [{"photo_id": 1, "line": words}],
                "passages": passages,
                "script": script,
            },
            music_key=None,
            narration_key=narration_key,
            status="ready" if ready else "failed",
            error=None if ready else "no voice",
            decisions={},
        ),
    )


def share(
    client, by: str, key: str, *, grain: str = "", expires_on: str = "", show_names: bool = False
) -> str:
    """Create a link the way the card's Share form does; the token of the URL it answers."""
    form = {"by": by, "key": key, "grain": grain, "expires_on": expires_on}
    if show_names:
        form["show_names"] = "1"
    response = client.post("/shares", data=form)
    assert response.status_code == 200, response.text
    found = LINK_URL.search(response.text)
    assert found is not None, f"the answer holds no link URL: {response.text!r}"
    return found.group(1)


def linked_photo_ids(body: str, token: str) -> set[int]:
    return {int(found) for found in re.findall(rf"/s/{re.escape(token)}/(?:img|photo)/(\d+)", body)}


def lake_memory(client) -> tuple[int, str]:
    """The memory "Lake day" (photos 1, 2, 3) and a second memory (photos 4, 5)."""
    for photo_id in (1, 2, 3, 4, 5):
        add_photo_with_previews(client, photo_id)
    lake, _ = add_memories(
        client,
        [
            Memory(LAKE_TITLE, LAKE_DESCRIPTION, [1, 2, 3], "sig"),
            Memory(OTHER_TITLE, "Roses", [4, 5], "sig"),
        ],
    )
    return lake, memory_key(client, lake)


def july_album(client) -> None:
    """Three X-T5 photos in July 2025 (the date album `month-2025-07`) and one in May."""
    for photo_id, day in ((1, 3), (2, 4), (3, 5)):
        add_photo_with_previews(client, photo_id, shot_at=f"2025-07-0{day}T10:00:00", camera="X-T5")
    add_photo_with_previews(client, 9, shot_at="2025-05-01T10:00:00", camera="X-T5")


def viewer_routes(token: str, photo_id: int) -> list[str]:
    return [
        f"/s/{token}",
        f"/s/{token}/photo/{photo_id}",
        f"/s/{token}/img/{photo_id}",
        f"/s/{token}/img/{photo_id}?size=detail",
        f"/s/{token}/timeline.json?lang=en",
        f"/s/{token}/audio/narration?lang=en",
    ]


def assert_not_found_everywhere(client, token: str, photo_id: int) -> None:
    for path in viewer_routes(token, photo_id):
        response = client.get(path)
        assert response.status_code == 404, path
        assert "not found" in response.text.lower(), path
        assert not response.headers.get("content-type", "").startswith("image/"), path
        assert b"\xff\xd8\xff" not in response.content, path


def link_count(client) -> int:
    return client.app.state.context.conn.execute("SELECT COUNT(*) FROM share_links").fetchone()[0]


def revoke_path(shares_page: str, token: str) -> str:
    """The revoke address on the `/shares` row that holds the link `token`."""
    url_at = shares_page.find(f"/s/{token}")
    assert url_at != -1, "the list does not show the link"
    paths = [
        (abs(found.start() - url_at), found.group(0))
        for found in re.finditer(r"/shares/\d+/revoke", shares_page)
    ]
    assert paths, "the list offers no Revoke"
    return min(paths)[1]


def share_form(body: str, album_key: str) -> str:
    """The Share form of the card of `album_key`."""
    for found in re.finditer(r"<form\b[^>]*=\s*\"/shares\"[^>]*>.*?</form>", body, re.DOTALL):
        if album_key in found.group(0):
            return found.group(0)
    raise AssertionError(f"no Share form for the card {album_key}")


def page_references(body: str) -> list[str]:
    """Every address the page links to, loads or names in an inline script."""
    addresses = []
    for name, value in re.findall(
        r"\b(href|src|action|poster|hx-get|hx-post|data-[\w-]+)\s*=\s*[\"']([^\"']*)[\"']", body
    ):
        if name.startswith("data-") and not value.startswith(("/", "?", ".", "http")):
            continue
        if value and not value.startswith(("#", "data:", "javascript:")):
            addresses.append(value)
    for script in re.findall(r"<script\b(?![^>]*\bsrc=)[^>]*>(.*?)</script>", body, re.DOTALL):
        addresses += re.findall(r"[\"'`](/[A-Za-z0-9_][^\"'`\s]*)[\"'`]", script)
    return addresses


def outside_the_link(references: Sequence[str], page_path: str, token: str) -> list[str]:
    outside = []
    for reference in references:
        resolved = urlsplit(urljoin(f"http://testserver{page_path}", reference))
        within = resolved.path == f"/s/{token}" or resolved.path.startswith(
            (f"/s/{token}/", "/static/")
        )
        if resolved.netloc != "testserver" or not within:
            outside.append(reference)
    return outside


def page_scripts(client, body: str) -> str:
    """The page's inline scripts and the text of every script it loads."""
    inline = re.findall(r"<script\b[^>]*>(.*?)</script>", body, re.DOTALL)
    loaded = [client.get(src).text for src in re.findall(r"<script\b[^>]*\bsrc=\"([^\"]+)\"", body)]
    return "\n".join([*inline, *loaded])


# AC1 — the owner creates a link from the Organize card.


def test_a_memory_link_is_created_with_no_expiry(client):
    _, key = lake_memory(client)

    token = share(client, "memories", key)

    assert client.get(f"/s/{token}").status_code == 200


def test_a_date_album_link_is_created_with_a_future_expiry(client):
    july_album(client)

    token = share(client, "date", JULY_KEY, grain="month", expires_on=LATER_EXPIRY)

    assert client.get(f"/s/{token}").status_code == 200


def test_a_link_that_expires_today_is_accepted(client):
    july_album(client)

    token = share(client, "date", JULY_KEY, grain="month", expires_on=TODAY)

    assert client.get(f"/s/{token}").status_code == 200


def test_an_expiry_in_the_past_is_refused_with_its_reason_and_writes_nothing(client):
    _, key = lake_memory(client)

    response = client.post(
        "/shares", data={"by": "memories", "key": key, "grain": "", "expires_on": YESTERDAY}
    )

    assert response.status_code == 400
    assert response.json()["detail"].strip()
    assert link_count(client) == 0


@pytest.mark.parametrize("expires_on", ["2026-13-40", "next week", "10.06.2026"])
def test_a_malformed_expiry_is_refused_with_its_reason_and_writes_nothing(client, expires_on):
    _, key = lake_memory(client)

    response = client.post(
        "/shares", data={"by": "memories", "key": key, "grain": "", "expires_on": expires_on}
    )

    assert response.status_code == 400
    assert response.json()["detail"].strip()
    assert link_count(client) == 0


@pytest.mark.parametrize(
    ("by", "key", "grain"),
    [
        pytest.param("date", "month-1999-01", "month", id="no-such-month"),
        pytest.param("memories", "memory-7", "", id="no-such-memory"),
        pytest.param("nonsense", JULY_KEY, "month", id="no-such-principle"),
    ],
)
def test_an_unknown_album_is_refused_and_writes_nothing(client, by, key, grain):
    july_album(client)
    add_memories(client, [Memory(LAKE_TITLE, "", [1, 2], "sig")])

    response = client.post("/shares", data={"by": by, "key": key, "grain": grain, "expires_on": ""})

    assert response.status_code == 404
    assert link_count(client) == 0


def test_every_organize_card_offers_a_share_form_with_names_off(client):
    july_album(client)

    form = share_form(client.get("/organize?by=date&grain=month").text, JULY_KEY)

    assert 'name="expires_on"' in form
    names = re.search(r"<input\b[^>]*name=\"show_names\"[^>]*>", form)
    assert names is not None
    assert "checked" not in names.group(0)


# AC2 — a memory link shows the memory, its films and only its photos.


def test_a_memory_link_shows_the_memory_its_film_and_only_its_photos(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS)
    token = share(client, "memories", key)

    body = client.get(f"/s/{token}").text

    assert LAKE_TITLE in body
    assert LAKE_DESCRIPTION in body
    assert f"/s/{token}/timeline.json" in body
    assert linked_photo_ids(body, token) == {1, 2, 3}


def test_a_memory_link_offers_the_film_of_each_ready_language(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS)
    add_film(client, lake, "ru", RU_WORDS)
    token = share(client, "memories", key)

    body = client.get(f"/s/{token}").text
    english = client.get(f"/s/{token}/timeline.json?lang=en")
    russian = client.get(f"/s/{token}/timeline.json?lang=ru")

    assert "lang=ru" in body
    assert english.status_code == 200 and english.json()["narration"] == EN_WORDS
    assert russian.status_code == 200 and russian.json()["narration"] == RU_WORDS


def test_a_film_that_is_not_ready_is_not_offered(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS)
    add_film(client, lake, "ru", RU_WORDS, ready=False)
    token = share(client, "memories", key)

    body = client.get(f"/s/{token}").text

    assert "lang=ru" not in body
    assert client.get(f"/s/{token}/timeline.json?lang=ru").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=ru").status_code == 404


def test_a_memory_with_no_ready_film_shows_its_photos_and_no_player(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS, ready=False)
    token = share(client, "memories", key)

    body = client.get(f"/s/{token}").text

    assert linked_photo_ids(body, token) == {1, 2, 3}
    assert "timeline.json" not in body
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404


# AC3 — an album link is a snapshot; a deleted photo drops out.


def test_an_album_link_keeps_its_snapshot_and_drops_a_deleted_photo(client):
    july_album(client)
    token = share(client, "date", JULY_KEY, grain="month")
    add_photo_with_previews(client, 4, shot_at="2025-07-20T10:00:00", camera="Z9")
    client.app.state.context.conn.execute("DELETE FROM photos WHERE id = 2")

    body = client.get(f"/s/{token}").text

    assert JULY_TITLE in body
    assert JULY_DESCRIPTION in body
    assert linked_photo_ids(body, token) == {1, 3}


def test_an_album_link_does_not_serve_a_photo_added_or_deleted_after_it(client):
    july_album(client)
    token = share(client, "date", JULY_KEY, grain="month")
    add_photo_with_previews(client, 4, shot_at="2025-07-20T10:00:00", camera="X-T5")
    client.app.state.context.conn.execute("DELETE FROM photos WHERE id = 2")

    assert client.get(f"/s/{token}/img/1").status_code == 200
    assert client.get(f"/s/{token}/img/4").status_code == 404
    assert client.get(f"/s/{token}/photo/4").status_code == 404
    assert client.get(f"/s/{token}/img/2").status_code == 404


# AC4 — a link reaches only its own content.


def test_a_photo_of_another_memory_is_not_found_under_a_memory_link(client):
    _, key = lake_memory(client)
    token = share(client, "memories", key)

    assert client.get(f"/s/{token}/img/1").status_code == 200
    assert client.get(f"/s/{token}/img/4").status_code == 404
    assert client.get(f"/s/{token}/img/4?size=detail").status_code == 404
    assert client.get(f"/s/{token}/photo/4").status_code == 404


def test_a_photo_outside_the_album_is_not_found_under_an_album_link(client):
    july_album(client)
    token = share(client, "date", JULY_KEY, grain="month")

    assert client.get(f"/s/{token}/photo/1").status_code == 200
    assert client.get(f"/s/{token}/img/9").status_code == 404
    assert client.get(f"/s/{token}/photo/9").status_code == 404


def test_an_album_link_has_no_film_routes(client):
    july_album(client)
    token = share(client, "date", JULY_KEY, grain="month")

    assert client.get(f"/s/{token}").status_code == 200
    assert client.get(f"/s/{token}/timeline.json").status_code == 404
    assert client.get(f"/s/{token}/audio/narration").status_code == 404
    assert client.get(f"/s/{token}/audio/music").status_code == 404


def test_the_shared_pages_reference_nothing_outside_the_link_and_static(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS)
    token = share(client, "memories", key)

    for path in (f"/s/{token}", f"/s/{token}/photo/2"):
        response = client.get(path)
        references = page_references(response.text)
        assert response.status_code == 200, path
        assert references, path
        assert outside_the_link(references, path, token) == [], path


def test_the_scripts_of_the_shared_pages_fetch_nothing_outside_the_link_and_static(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS)
    token = share(client, "memories", key)

    for path in (f"/s/{token}", f"/s/{token}/photo/2"):
        response = client.get(path)
        fetched = re.findall(
            r"fetch\(\s*[\"'`](/[^\"'`]*)[\"'`]", page_scripts(client, response.text)
        )
        assert response.status_code == 200, path
        assert outside_the_link(fetched, path, token) == [], path


# AC5 — a token is random, URL-safe, at least 43 characters, and unique.


def test_every_token_is_long_url_safe_and_unique(conn):
    for photo_id in (1, 2):
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}")
    replace_memories(conn, OWNER, [Memory(LAKE_TITLE, "", [1, 2], "sig")])
    group_id = conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"]
    options = LinkOptions(expires_on=None, show_names=False)

    tokens = [create_memory_link(conn, OWNER, group_id, options, NOW).token for _ in range(50)]

    assert all(TOKEN_SHAPE.fullmatch(token) for token in tokens), tokens[:3]
    assert len(set(tokens)) == 50


# AC6 — after its expiry every route of the link answers 404.


def test_a_link_works_until_the_end_of_its_expiry_day_in_utc(client):
    _, key = lake_memory(client)
    token = share(client, "memories", key, expires_on=TOMORROW)
    client.app.state.clock.now = LAST_SECOND_OF_TOMORROW

    image = client.get(f"/s/{token}/img/1")

    assert client.get(f"/s/{token}").status_code == 200
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/jpeg"


def test_an_expired_link_answers_not_found_everywhere_and_leaves_the_list(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS)
    token = share(client, "memories", key, expires_on=TOMORROW)
    assert client.get(f"/s/{token}/img/1").status_code == 200
    client.app.state.clock.now = DAY_AFTER_TOMORROW

    assert_not_found_everywhere(client, token, 1)
    shares = client.get("/shares")
    assert shares.status_code == 200
    assert f"/s/{token}" not in shares.text


# AC7 — after revoke every route of the link answers 404.


def test_a_revoked_link_answers_not_found_everywhere(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS)
    token = share(client, "memories", key)
    revoke = revoke_path(client.get("/shares").text, token)

    response = client.post(revoke)

    assert response.status_code == 200
    assert_not_found_everywhere(client, token, 1)


def test_revoking_a_link_twice_answers_not_found_the_second_time(client):
    _, key = lake_memory(client)
    token = share(client, "memories", key)
    revoke = revoke_path(client.get("/shares").text, token)
    assert client.post(revoke).status_code == 200

    assert client.post(revoke).status_code == 404


# AC8 — /shares lists the active links and revokes in place.


def test_the_list_shows_title_kind_expiry_and_url_of_each_link(client):
    july_album(client)
    add_memories(client, [Memory(LAKE_TITLE, LAKE_DESCRIPTION, [1, 2], "sig")])
    memory_token = share(client, "memories", "memory-0")
    album_token = share(client, "date", JULY_KEY, grain="month", expires_on=LATER_EXPIRY)

    response = client.get("/shares")
    text = visible_text(response.text)

    assert response.status_code == 200
    assert f"http://testserver/s/{memory_token}" in response.text
    assert f"http://testserver/s/{album_token}" in response.text
    assert LAKE_TITLE in text and JULY_TITLE in text
    assert re.search(r"\bmemory\b", text, re.IGNORECASE)
    assert re.search(r"\balbum\b", text, re.IGNORECASE)
    assert re.search(r"\bnever\b", text, re.IGNORECASE)
    assert LATER_EXPIRY in text


def test_revoke_removes_the_row_in_place(client):
    july_album(client)
    add_memories(client, [Memory(LAKE_TITLE, LAKE_DESCRIPTION, [1, 2], "sig")])
    kept = share(client, "memories", "memory-0")
    revoked = share(client, "date", JULY_KEY, grain="month")
    page = client.get("/shares").text
    revoke = revoke_path(page, revoked)

    rows = client.post(revoke)

    assert f'hx-post="{revoke}"' in page
    assert rows.status_code == 200
    assert "<html" not in rows.text
    assert f"/s/{revoked}" not in rows.text
    assert f"/s/{kept}" in rows.text
    assert f"/s/{revoked}" not in client.get("/shares").text


def test_revoking_an_unknown_link_is_not_found(client):
    _, key = lake_memory(client)
    token = share(client, "memories", key)

    assert client.post("/shares/987654/revoke").status_code == 404
    assert client.get(f"/s/{token}").status_code == 200


# AC11 — a full memory rebuild ends a memory link; a retell keeps it.


def test_rebuilding_memories_ends_the_memory_link(client):
    _, key = lake_memory(client)
    token = share(client, "memories", key)
    assert client.get(f"/s/{token}").status_code == 200

    add_memories(client, [Memory("A new telling", "", [1, 2, 3], "sig2")])

    assert client.get(f"/s/{token}").status_code == 404
    assert f"/s/{token}" not in client.get("/shares").text


def test_retelling_a_memory_keeps_its_link_with_the_retold_memory(client):
    lake, key = lake_memory(client)
    token = share(client, "memories", key)
    assert LAKE_TITLE in client.get(f"/s/{token}").text

    rewrite_memory(
        client.app.state.context.conn,
        lake,
        Memory("Lake day, retold", "The storm came at noon", [3, 1], "sig"),
    )

    body = client.get(f"/s/{token}").text
    assert "Lake day, retold" in body
    assert "The storm came at noon" in body
    assert linked_photo_ids(body, token) == {1, 3}


# AC12 — the shared photo page follows §13.1.


def test_the_shared_photo_page_pages_within_the_link_and_closes_to_the_grid(client):
    for photo_id in (1, 2, 3, 4):
        add_photo_with_previews(client, photo_id)
    add_memories(
        client, [Memory(LAKE_TITLE, "", [3, 1, 2], "sig"), Memory(OTHER_TITLE, "", [4], "sig")]
    )
    token = share(client, "memories", "memory-0")

    response = client.get(f"/s/{token}/photo/1")
    scripts = page_scripts(client, response.text)

    assert response.status_code == 200
    assert re.search(r"\b2\s*/\s*3\b", visible_text(response.text))
    assert f'href="/s/{token}/photo/3' in response.text
    assert f'href="/s/{token}/photo/2' in response.text
    assert f'href="/s/{token}"' in response.text
    assert "location.replace" in scripts
    assert "history.back" in scripts


def test_the_first_shared_photo_has_no_previous_photo_outside_the_link(client):
    for photo_id in (1, 2, 3, 4):
        add_photo_with_previews(client, photo_id)
    add_memories(
        client, [Memory(LAKE_TITLE, "", [3, 1, 2], "sig"), Memory(OTHER_TITLE, "", [4], "sig")]
    )
    token = share(client, "memories", "memory-0")

    response = client.get(f"/s/{token}/photo/3")

    assert response.status_code == 200
    assert re.search(r"\b1\s*/\s*3\b", visible_text(response.text))
    assert linked_photo_ids(response.text, token) <= {1, 2, 3}
    assert f'href="/s/{token}/photo/1' in response.text
