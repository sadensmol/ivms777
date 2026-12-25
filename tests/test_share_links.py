"""A private, read-only link to one memory or one album (design §3.2, §13, §13.1).

The owner makes the link from an Organize card, lists and revokes it on `/shares`, and a
viewer opens `/s/<token>` with no account. The shared pages hide what the owner did not
allow. Time comes from `app.state.clock`."""

import io
import json
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from albums.memory_store import Memory, album_key_for_group, replace_memories, rewrite_memory
from albums.share_links import LinkOptions, create_memory_link
from config import Settings
from feed.store import Presentation, save_presentation
from ingest.receive import receive
from ingest.thumbs import thumb_key
from ingest.worker import drain, thumbnail_handler
from tests.factories import add_face, add_face_group, add_person, add_photo, add_upload
from tests.fixtures import jpeg_bytes, sha
from tests.pages import Page, forms, has_cyrillic, html_lang, main, store_language, visible_text
from tests.player.support import link_tokens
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
APP_BASE = "http://testserver"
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


def add_film(
    client,
    group_id: int,
    language: str,
    words: str,
    *,
    ready: bool = True,
    decisions: dict | None = None,
) -> None:
    """A stored film of one memory in one language, with its narration WAV and the record
    of what its build decided."""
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
            decisions=decisions or {},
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
    tokens = link_tokens(response.text, base=APP_BASE)
    assert len(tokens) == 1, f"the answer holds no single link URL: {response.text!r}"
    return tokens[0]


class _PageParts(HTMLParser):
    """The addresses a page names in its attributes, its inline scripts and the scripts it
    loads."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.attributes: list[tuple[str, str]] = []
        self.inline: list[str] = []
        self.sources: list[str] = []
        self._in_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        self.attributes += values.items()
        if tag == "script":
            if "src" in values:
                self.sources.append(values["src"])
            else:
                self._in_script = True
                self.inline.append("")

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_script = False

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self.inline[-1] += data


def _page_parts(body: str) -> _PageParts:
    parts = _PageParts()
    parts.feed(body)
    parts.close()
    return parts


def page_references(body: str) -> list[str]:
    """Every address the page links to, loads or names in an inline script."""
    parts = _page_parts(body)
    addresses = []
    for name, value in parts.attributes:
        if name not in {"href", "src", "action", "poster", "hx-get", "hx-post"} and not (
            name.startswith("data-") and value.startswith(("/", "?", ".", "http"))
        ):
            continue
        if value and not value.startswith(("#", "data:", "javascript:")):
            addresses.append(value)
    for script in parts.inline:
        addresses += re.findall(r"[\"'`](/[A-Za-z0-9_][^\"'`\s]*)[\"'`]", script)
    return addresses


def linked_photo_ids(body: str, token: str) -> set[int]:
    pattern = re.compile(rf"/s/{re.escape(token)}/(?:img|photo)/(\d+)")
    return {int(found.group(1)) for address in page_references(body)
            if (found := pattern.match(address))}


def offers_the_film(body: str) -> bool:
    return any("timeline.json" in address for address in page_references(body))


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
        assert "not found" in visible_text(response.text).lower(), path
        assert not response.headers.get("content-type", "").startswith("image/"), path
        assert b"\xff\xd8\xff" not in response.content, path


def link_count(client) -> int:
    return client.app.state.context.conn.execute("SELECT COUNT(*) FROM share_links").fetchone()[0]


def listed_links(shares_page: str) -> dict[str, str]:
    """The `/shares` rows: the token of each listed link and its row's revoke address."""
    rows: dict[str, str] = {}
    token = None
    for element in Page(shares_page).elements:
        if element.tag == "tr":
            token = None
        elif element.tag == "input" and element.attrs.get("readonly") is not None:
            found = link_tokens(f'<a href="{element.attrs.get("value", "")}"></a>', APP_BASE)
            token = found[0] if found else None
        elif element.tag == "button" and token and "hx-post" in element.attrs:
            rows[token] = element.attrs["hx-post"]
    return rows


def revoke_path(shares_page: str, token: str) -> str:
    """The revoke address on the `/shares` row that holds the link `token`."""
    rows = listed_links(shares_page)
    assert token in rows, "the list does not show the link with a Revoke"
    return rows[token]


def share_form(body: str, album_key: str):
    """The Share form of the card of `album_key`."""
    for form in forms(body):
        if form.action == "/shares" and form.hidden.get("key") == album_key:
            return form
    raise AssertionError(f"no Share form for the card {album_key}")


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
    parts = _page_parts(body)
    return "\n".join([*parts.inline, *(client.get(src).text for src in parts.sources)])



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

    assert {"expires_on", "show_names"} <= form.fields
    assert "show_names" not in form.checked


def test_a_card_whose_memory_moved_since_the_page_was_shown_is_refused(client):
    for photo_id in (6, 7, 8):
        add_photo_with_previews(client, photo_id)
    _, key = lake_memory(client)
    card = share_form(client.get("/organize?by=memories").text, key).hidden
    add_memories(
        client,
        [
            Memory(OTHER_TITLE, "Roses", [4, 5, 6, 7, 8], "sig2"),
            Memory(LAKE_TITLE, LAKE_DESCRIPTION, [1, 2, 3], "sig2"),
        ],
    )

    response = client.post("/shares", data={**card, "expires_on": ""})

    assert card["key"] == key
    assert response.status_code == 409
    assert response.json()["detail"].strip()
    assert link_count(client) == 0



def test_a_memory_link_shows_the_memory_its_film_and_only_its_photos(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS)
    token = share(client, "memories", key)

    body = client.get(f"/s/{token}").text

    assert LAKE_TITLE in visible_text(body)
    assert LAKE_DESCRIPTION in visible_text(body)
    assert offers_the_film(body)
    assert linked_photo_ids(body, token) == {1, 2, 3}


def test_a_memory_link_offers_the_film_of_each_ready_language(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS)
    add_film(client, lake, "ru", RU_WORDS)
    token = share(client, "memories", key)

    body = client.get(f"/s/{token}").text
    english = client.get(f"/s/{token}/timeline.json?lang=en")
    russian = client.get(f"/s/{token}/timeline.json?lang=ru")

    assert f"/s/{token}?lang=ru" in page_references(body)
    assert english.status_code == 200 and english.json()["narration"] == EN_WORDS
    assert russian.status_code == 200 and russian.json()["narration"] == RU_WORDS


def test_a_film_that_is_not_ready_is_not_offered(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS)
    add_film(client, lake, "ru", RU_WORDS, ready=False)
    token = share(client, "memories", key)

    body = client.get(f"/s/{token}").text

    assert f"/s/{token}?lang=ru" not in page_references(body)
    assert client.get(f"/s/{token}/timeline.json?lang=ru").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=ru").status_code == 404


def test_a_memory_with_no_ready_film_shows_its_photos_and_no_player(client):
    lake, key = lake_memory(client)
    add_film(client, lake, "en", EN_WORDS, ready=False)
    token = share(client, "memories", key)

    body = client.get(f"/s/{token}").text

    assert linked_photo_ids(body, token) == {1, 2, 3}
    assert not offers_the_film(body)
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404



def test_an_album_link_keeps_its_snapshot_and_drops_a_deleted_photo(client):
    july_album(client)
    token = share(client, "date", JULY_KEY, grain="month")
    add_photo_with_previews(client, 4, shot_at="2025-07-20T10:00:00", camera="Z9")
    client.app.state.context.conn.execute("DELETE FROM photos WHERE id = 2")

    body = client.get(f"/s/{token}").text

    assert JULY_TITLE in visible_text(body)
    assert JULY_DESCRIPTION in visible_text(body)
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



def test_every_token_is_long_url_safe_and_unique(conn):
    for photo_id in (1, 2):
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}")
    replace_memories(conn, OWNER, [Memory(LAKE_TITLE, "", [1, 2], "sig")])
    group_id = conn.execute("SELECT id FROM groups WHERE kind = 'memory'").fetchone()["id"]
    options = LinkOptions(expires_on=None, show_names=False)

    tokens = [create_memory_link(conn, OWNER, group_id, options, NOW).token for _ in range(50)]

    assert all(TOKEN_SHAPE.fullmatch(token) for token in tokens), tokens[:3]
    assert len(set(tokens)) == 50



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
    assert token not in listed_links(shares.text)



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



def test_the_list_shows_title_kind_expiry_and_url_of_each_link(client):
    july_album(client)
    add_memories(client, [Memory(LAKE_TITLE, LAKE_DESCRIPTION, [1, 2], "sig")])
    memory_token = share(client, "memories", "memory-0")
    album_token = share(client, "date", JULY_KEY, grain="month", expires_on=LATER_EXPIRY)

    response = client.get("/shares")
    text = visible_text(response.text)

    assert response.status_code == 200
    assert set(listed_links(response.text)) == {memory_token, album_token}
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

    assert rows.status_code == 200
    assert not Page(rows.text).find_all("html")
    assert set(listed_links(rows.text)) == {kept}
    assert set(listed_links(client.get("/shares").text)) == {kept}


def test_revoking_an_unknown_link_is_not_found(client):
    _, key = lake_memory(client)
    token = share(client, "memories", key)

    assert client.post("/shares/987654/revoke").status_code == 404
    assert client.get(f"/s/{token}").status_code == 200



def test_rebuilding_memories_ends_the_memory_link(client):
    _, key = lake_memory(client)
    token = share(client, "memories", key)
    assert client.get(f"/s/{token}").status_code == 200

    add_memories(client, [Memory("A new telling", "", [1, 2, 3], "sig2")])

    assert client.get(f"/s/{token}").status_code == 404
    assert token not in listed_links(client.get("/shares").text)


def test_retelling_a_memory_keeps_its_link_with_the_retold_memory(client):
    lake, key = lake_memory(client)
    token = share(client, "memories", key)
    assert LAKE_TITLE in visible_text(client.get(f"/s/{token}").text)

    rewrite_memory(
        client.app.state.context.conn,
        lake,
        Memory("Lake day, retold", "The storm came at noon", [3, 1], "sig"),
    )

    body = client.get(f"/s/{token}").text
    assert "Lake day, retold" in visible_text(body)
    assert "The storm came at noon" in visible_text(body)
    assert linked_photo_ids(body, token) == {1, 3}



def test_the_shared_photo_page_pages_within_the_link_and_closes_to_the_grid(client):
    for photo_id in (1, 2, 3, 4):
        add_photo_with_previews(client, photo_id)
    add_memories(
        client, [Memory(LAKE_TITLE, "", [3, 1, 2], "sig"), Memory(OTHER_TITLE, "", [4], "sig")]
    )
    token = share(client, "memories", "memory-0")

    response = client.get(f"/s/{token}/photo/1")
    hrefs = [urlsplit(href).path for href in Page(response.text).links()]

    assert response.status_code == 200
    assert re.search(r"\b2\s*/\s*3\b", visible_text(response.text))
    assert f"/s/{token}/photo/3" in hrefs
    assert f"/s/{token}/photo/2" in hrefs
    assert f"/s/{token}" in hrefs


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
    assert f"/s/{token}/photo/1" in [urlsplit(href).path for href in Page(response.text).links()]


SHARE_SCRIPT = Path(__file__).resolve().parent.parent / "web" / "static" / "share.js"
LEAF_HARNESS = """
const fs = require('fs');
const vm = require('vm');
const input = JSON.parse(process.argv[process.argv.length - 1]);
const calls = [];
const listeners = {};
const link = (href) => ({ href, addEventListener: (type, fn) => { listeners[href] = fn; } });
const links = input.links.map(link);
const page = new URL(input.url);
const body = { dataset: { grid: input.grid } };
const document = {
  body, referrer: input.referrer,
  getElementById: () => null,
  querySelector: (selector) => selector === '.share-close'
    ? link('close') : links.find((one) => one.href === input.next) || null,
  querySelectorAll: () => links,
  addEventListener: (type, fn) => { listeners[type] = fn; },
};
const location = {
  href: page.href, origin: page.origin, pathname: page.pathname, search: page.search,
  hash: page.hash, replace: (to) => calls.push(['replace', to]),
};
const history = {
  state: null, back: () => calls.push(['back']),
  replaceState: (state, title, to) => calls.push(['replaceState', to]),
};
const context = { document, location, history, URL, JSON, globalThis: {} };
vm.createContext(context);
vm.runInContext(fs.readFileSync(input.script, 'utf8'), context);
if (input.action === 'next') { listeners[input.next]({ preventDefault() {} }); }
else { listeners.keydown({ key: 'Escape', preventDefault() {} }); }
console.log(JSON.stringify(calls));
"""
FULL_URL_POLICIES = {
    "same-origin",
    "unsafe-url",
    "no-referrer-when-downgrade",
    "origin-when-cross-origin",
    "strict-origin-when-cross-origin",
}


def _referrer_sent_from(response, page_url: str) -> str:
    """The referrer a browser sends on a same-origin link from this page, by its policy."""
    meta = Page(response.text).find_all("meta", name="referrer")
    policy = (meta[0].attrs.get("content", "") if meta
              else response.headers.get("referrer-policy", "")).strip()
    policy = policy or "strict-origin-when-cross-origin"
    if policy in FULL_URL_POLICIES:
        return page_url
    if policy in ("origin", "strict-origin"):
        return "http://testserver/"
    return ""


def _run_leaf_script(leaf, *, url: str, referrer: str, action: str) -> list[list[str]]:
    """Run share.js on the leaf page under node and press Esc (or next); the calls it made."""
    node = shutil.which("node")
    assert node is not None, "node is needed to run share.js"
    page = Page(leaf.text)
    grids = [e.attrs["data-grid"] for e in page.elements if "data-grid" in e.attrs]
    assert grids, "the leaf names no grid"
    steps = {kind: [e.attrs["href"] for e in page.find_all("a")
                    if f"share-{kind}" in e.classes and "href" in e.attrs]
             for kind in ("prev", "next")}
    harness_input = {
        "script": str(SHARE_SCRIPT),
        "url": url,
        "referrer": referrer,
        "grid": grids[0],
        "links": [f"{APP_BASE}{href}" for href in steps["prev"] + steps["next"]],
        "action": action,
        "next": f"{APP_BASE}{steps['next'][0]}" if steps["next"] else "",
    }
    result = subprocess.run(
        [node, "-e", LEAF_HARNESS, json.dumps(harness_input)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _leaf_from_the_grid(client) -> tuple[str, object]:
    for photo_id in (1, 2, 3):
        add_photo_with_previews(client, photo_id)
    add_memories(client, [Memory(LAKE_TITLE, "", [1, 2, 3], "sig")])
    token = share(client, "memories", "memory-0")
    grid = client.get(f"/s/{token}")
    assert grid.status_code == 200
    return token, grid


def test_closing_a_photo_opened_from_the_shared_grid_goes_back_in_history(client):
    token, grid = _leaf_from_the_grid(client)
    grid_url = f"http://testserver/s/{token}"
    leaf_url = f"http://testserver/s/{token}/photo/1"
    leaf = client.get(f"/s/{token}/photo/1")

    calls = _run_leaf_script(
        leaf, url=leaf_url, referrer=_referrer_sent_from(grid, grid_url), action="close"
    )

    assert calls == [["back"]]


def test_closing_after_next_still_goes_back_to_the_shared_grid(client):
    token, grid = _leaf_from_the_grid(client)
    first_url = f"http://testserver/s/{token}/photo/1"
    first = client.get(f"/s/{token}/photo/1")
    moves = _run_leaf_script(
        first,
        url=first_url,
        referrer=_referrer_sent_from(grid, f"http://testserver/s/{token}"),
        action="next",
    )
    assert moves and moves[-1][0] == "replace"
    second_url = moves[-1][1]
    second = client.get(urlsplit(second_url).path)

    calls = _run_leaf_script(
        second, url=second_url, referrer=_referrer_sent_from(first, first_url), action="close"
    )

    assert urlsplit(second_url).path == f"/s/{token}/photo/2"
    assert calls[-1] == ["back"]
    assert ["replace", f"http://testserver/s/{token}"] not in calls


ACCOUNT_PASSWORD = "pass8chr"
ANNA_LOGIN = "share_anna"
BEN_LOGIN = "share_ben"
BEN = 2
ANNA_TITLE = "Anna's lake"
BEN_PERSON = "Boris"
BEN_TITLE = "Boris in the garden"
BEN_PHOTOS = (21, 22)
NEUTRAL_TITLE = "Shared memory"


@pytest.fixture
def login_app(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        use_fake_embedder=True,
        use_fake_inference=True,
        models_base_url="http://models.invalid:9000",
        require_login=True,
    )
    app = create_app(settings)
    app.state.clock = FixedClock(NOW)
    return app


def _signed_up(app, login: str) -> TestClient:
    client = TestClient(app, follow_redirects=False)
    response = client.post("/signup", data={"login": login, "password": ACCOUNT_PASSWORD})
    assert response.status_code == 303, response.text
    return client


def _two_accounts_with_a_memory_each(app) -> tuple[TestClient, TestClient]:
    """Anna (account 1: photos 11, 12) and Ben (account 2: photos 21, 22), each with one
    memory, so each account's card key is `memory-0`."""
    anna = _signed_up(app, ANNA_LOGIN)
    ben = _signed_up(app, BEN_LOGIN)
    conn = app.state.context.conn
    for owner_id, photo_ids, title in (
        (OWNER, (11, 12), ANNA_TITLE),
        (BEN, BEN_PHOTOS, BEN_TITLE),
    ):
        for photo_id in photo_ids:
            add_photo_with_previews(anna, photo_id, owner_id=owner_id)
        replace_memories(conn, owner_id, [Memory(title, "", list(photo_ids), "sig")])
    return anna, ben


def test_an_account_shares_its_own_memory(login_app):
    _, ben = _two_accounts_with_a_memory_each(login_app)
    token = share(ben, "memories", "memory-0")

    response = TestClient(login_app, follow_redirects=False).get(f"/s/{token}")

    assert response.status_code == 200
    assert BEN_TITLE in visible_text(response.text)
    assert ANNA_TITLE not in visible_text(response.text)
    assert linked_photo_ids(response.text, token) == set(BEN_PHOTOS)


def test_shares_lists_only_the_logged_in_accounts_links(login_app):
    anna, ben = _two_accounts_with_a_memory_each(login_app)
    anna_token = share(anna, "memories", "memory-0")
    ben_token = share(ben, "memories", "memory-0")

    anna_list = anna.get("/shares")
    ben_list = ben.get("/shares")

    assert anna_list.status_code == 200
    assert ben_list.status_code == 200
    assert set(listed_links(anna_list.text)) == {anna_token}
    assert set(listed_links(ben_list.text)) == {ben_token}
    assert ben_token not in anna_list.text
    assert anna_token not in ben_list.text


def test_another_account_cannot_revoke_a_link(login_app):
    anna, ben = _two_accounts_with_a_memory_each(login_app)
    anna_token = share(anna, "memories", "memory-0")
    path = revoke_path(anna.get("/shares").text, anna_token)

    refused = ben.post(path)

    assert refused.status_code == 404
    assert anna_token in listed_links(anna.get("/shares").text)
    assert link_count(anna) == 1


def test_a_shared_page_opens_with_no_login_and_shows_the_owners_photos(login_app):
    _, ben = _two_accounts_with_a_memory_each(login_app)
    token = share(ben, "memories", "memory-0")
    viewer = TestClient(login_app, follow_redirects=False)

    grid = viewer.get(f"/s/{token}")
    leaf = viewer.get(f"/s/{token}/photo/{BEN_PHOTOS[0]}")
    image = viewer.get(f"/s/{token}/img/{BEN_PHOTOS[0]}")

    assert grid.status_code == 200
    assert linked_photo_ids(grid.text, token) == set(BEN_PHOTOS)
    assert leaf.status_code == 200
    assert image.status_code == 200
    assert image.headers["content-type"].startswith("image/")


def test_another_account_reaches_a_links_photos_only_through_the_link(login_app):
    anna, ben = _two_accounts_with_a_memory_each(login_app)
    token = share(ben, "memories", "memory-0")
    photo_id = BEN_PHOTOS[0]

    assert anna.get(f"/photo/{photo_id}").status_code == 404
    assert anna.get(f"/thumb/{photo_id}").status_code == 404
    assert anna.get(f"/s/{token}/img/{photo_id}").status_code == 200


def test_a_viewer_who_opened_a_link_reaches_no_owner_route(login_app):
    _, ben = _two_accounts_with_a_memory_each(login_app)
    link = share(ben, "memories", "memory-0")
    photo_id = BEN_PHOTOS[0]
    viewer = TestClient(login_app, follow_redirects=False)
    assert viewer.get(f"/s/{link}").status_code == 200
    assert viewer.get(f"/s/{link}/img/{photo_id}").status_code == 200

    answers = {
        path: viewer.get(path)
        for path in ("/library", "/organize", "/shares", f"/photo/{photo_id}", f"/thumb/{photo_id}")
    }
    made = viewer.post(
        "/shares", data={"by": "memories", "key": "memory-0", "grain": "", "expires_on": ""}
    )

    for path, answer in [*answers.items(), ("POST /shares", made)]:
        assert answer.status_code == 303, path
        assert urlsplit(answer.headers["location"]).path == "/login", path
    assert link_count(ben) == 1


def test_with_names_off_a_shared_page_hides_the_owners_named_person(login_app):
    _, ben = _two_accounts_with_a_memory_each(login_app)
    conn = login_app.state.context.conn
    face_group = add_face_group(
        conn, owner_id=BEN, person_id=add_person(conn, owner_id=BEN, name=BEN_PERSON)
    )
    add_face(conn, photo_id=BEN_PHOTOS[0], group_id=face_group, vector=(1.0, 0.0))
    conn.commit()
    token = share(ben, "memories", "memory-0")

    response = TestClient(login_app, follow_redirects=False).get(f"/s/{token}")

    assert response.status_code == 200
    text = visible_text(response.text)
    assert BEN_PERSON not in text
    assert NEUTRAL_TITLE in text


def test_a_shared_page_uses_the_language_of_the_account_that_made_it(login_app):
    anna, ben = _two_accounts_with_a_memory_each(login_app)
    assert ben.post("/settings/language", data={"language": "ru"}).status_code == 204
    anna_token = share(anna, "memories", "memory-0")
    ben_token = share(ben, "memories", "memory-0")
    viewer = TestClient(login_app, follow_redirects=False)

    ben_page = viewer.get(f"/s/{ben_token}")
    anna_page = viewer.get(f"/s/{anna_token}")

    assert ben_page.status_code == 200
    assert html_lang(ben_page.text) == "ru"
    assert anna_page.status_code == 200
    assert html_lang(anna_page.text) == "en"


def test_deleting_a_memory_removes_its_links(client):
    lake, key = lake_memory(client)
    token = share(client, "memories", key)

    deleted = client.post(f"/organize/memories/{lake}/delete", follow_redirects=False)

    assert deleted.status_code == 303
    assert link_count(client) == 0
    assert token not in listed_links(client.get("/shares").text)
    assert_not_found_everywhere(client, token, 1)


def _memory_group_id(app, owner_id: int) -> int:
    row = app.state.context.conn.execute(
        "SELECT id FROM groups WHERE owner_id = ? AND kind = 'memory'", (owner_id,)
    ).fetchone()
    assert row is not None
    return int(row["id"])


def test_an_account_deletes_its_own_memory_and_its_links(login_app):
    anna, ben = _two_accounts_with_a_memory_each(login_app)
    anna_token = share(anna, "memories", "memory-0")
    ben_token = share(ben, "memories", "memory-0")

    deleted = ben.post(f"/organize/memories/{_memory_group_id(login_app, BEN)}/delete")

    assert deleted.status_code == 303
    assert ben_token not in listed_links(ben.get("/shares").text)
    assert link_count(ben) == 1
    viewer = TestClient(login_app, follow_redirects=False)
    assert viewer.get(f"/s/{ben_token}").status_code == 404
    assert viewer.get(f"/s/{anna_token}").status_code == 200


def test_an_account_cannot_delete_another_accounts_memory(login_app):
    anna, ben = _two_accounts_with_a_memory_each(login_app)
    anna_group = _memory_group_id(login_app, OWNER)
    anna_token = share(anna, "memories", "memory-0")

    refused = ben.post(f"/organize/memories/{anna_group}/delete")

    assert refused.status_code == 404
    assert _memory_group_id(login_app, OWNER) == anna_group
    assert anna_token in listed_links(anna.get("/shares").text)


def test_deleting_a_memory_leaves_another_accounts_film_running(login_app):
    _, ben = _two_accounts_with_a_memory_each(login_app)
    state = login_app.state
    state.feed_owner = OWNER
    state.feed_building = ("memory-0", "en")
    state.feed_queued_owner = OWNER
    state.feed_queued = ("memory-0", "ru")
    run = state.feed_run

    deleted = ben.post(f"/organize/memories/{_memory_group_id(login_app, BEN)}/delete")

    assert deleted.status_code == 303
    assert state.feed_building == ("memory-0", "en")
    assert state.feed_queued == ("memory-0", "ru")
    assert state.feed_run == run


SEA_DAY = "Sea day"
SUN_DAY = "Sun day"
LOCK_HOLD_S = 0.3
DELETE_WAIT_S = 10.0


def _ben_with_two_memories(app) -> tuple[TestClient, int]:
    """Anna (account 1) with one memory, and Ben (account 2) with "Sea day" (`memory-0`,
    3 photos) and "Sun day" (`memory-1`, 2 photos); Ben's client and Sea day's group id."""
    anna, ben = _two_accounts_with_a_memory_each(app)
    conn = app.state.context.conn
    for photo_id in (23, 24, 25, 26, 27):
        add_photo_with_previews(anna, photo_id, owner_id=BEN)
    replace_memories(
        conn,
        BEN,
        [Memory(SEA_DAY, "", [23, 24, 25], "sig"), Memory(SUN_DAY, "", [26, 27], "sig")],
    )
    row = conn.execute(
        "SELECT id FROM groups WHERE owner_id = ? AND kind = 'memory' AND name = ?",
        (BEN, SEA_DAY),
    ).fetchone()
    return ben, int(row["id"])


def _memory_exists(app, group_id: int) -> bool:
    found = app.state.context.conn.execute("SELECT 1 FROM groups WHERE id = ?", (group_id,))
    return found.fetchone() is not None


def test_deleting_a_memory_moves_the_accounts_waiting_film_to_its_new_key(login_app):
    ben, sea_day = _ben_with_two_memories(login_app)
    login_app.state.feed_waiting = [(OWNER, "memory-0", "ru"), (BEN, "memory-1", "en")]

    deleted = ben.post(f"/organize/memories/{sea_day}/delete")

    assert deleted.status_code == 303
    assert login_app.state.feed_waiting == [(OWNER, "memory-0", "ru"), (BEN, "memory-0", "en")]


def test_deleting_a_memory_drops_the_accounts_waiting_film_of_it(login_app):
    ben, sea_day = _ben_with_two_memories(login_app)
    login_app.state.feed_waiting = [(OWNER, "memory-0", "ru"), (BEN, "memory-0", "en")]

    deleted = ben.post(f"/organize/memories/{sea_day}/delete")

    assert deleted.status_code == 303
    assert login_app.state.feed_waiting == [(OWNER, "memory-0", "ru")]


def test_dropping_the_queued_film_moves_the_next_waiting_film_up(login_app):
    ben, sea_day = _ben_with_two_memories(login_app)
    state = login_app.state
    state.feed_owner = OWNER
    state.feed_building = ("memory-0", "en")
    state.feed_queued_owner = BEN
    state.feed_queued = ("memory-0", "en")
    state.feed_waiting = [(OWNER, "memory-0", "ru")]

    deleted = ben.post(f"/organize/memories/{sea_day}/delete")

    assert deleted.status_code == 303
    assert state.feed_queued == ("memory-0", "ru")
    assert state.feed_queued_owner == OWNER
    assert state.feed_waiting == []
    assert state.feed_building == ("memory-0", "en")


def test_another_accounts_memories_build_does_not_block_a_delete(login_app):
    ben, sea_day = _ben_with_two_memories(login_app)
    login_app.state.memories_owner = OWNER
    login_app.state.memories_building = True

    deleted = ben.post(f"/organize/memories/{sea_day}/delete")

    assert deleted.status_code == 303
    assert not _memory_exists(login_app, sea_day)


def test_a_delete_waits_for_the_jobs_lock(login_app):
    ben, sea_day = _ben_with_two_memories(login_app)
    answers: list[int] = []
    request = threading.Thread(
        target=lambda: answers.append(ben.post(f"/organize/memories/{sea_day}/delete").status_code)
    )

    with login_app.state.jobs_lock:
        request.start()
        time.sleep(LOCK_HOLD_S)
        assert _memory_exists(login_app, sea_day)
    request.join(DELETE_WAIT_S)

    assert answers == [303]
    assert not _memory_exists(login_app, sea_day)


SOURCE_PATH = "Private/Secret-Trip/IMG_4711.jpg"
GPS_LAT = 52.520008
GPS_LON = 13.404954
LENS = "SecretLens 35mm"
EXIF_MARKER = "SecretSoftware 9.1"
HIDDEN_TEXTS = ("Secret-Trip", "IMG_4711", "52.52", "13.40", LENS, EXIF_MARKER)

PERSON = "Anastasia"
NAMED_TITLE = "Anastasia at the lake"
NAMED_DESCRIPTION = "Anastasia swims before the storm"
NAMED_WORDS = "Anastasia laughs in the cold water."
PLAIN_TITLE = "Lake day"
PLAIN_WORDS = "The water was cold and bright."


def _jpeg_with_gps() -> bytes:
    image = Image.new("RGB", (640, 480), "green")
    exif = image.getexif()
    exif[0x010F] = "SecretMake"
    exif[0x0131] = EXIF_MARKER
    exif.get_ifd(0x8825).update({1: "N", 2: (52.0, 31.0, 12.03), 3: "E", 4: (13.0, 24.0, 17.83)})
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


def _uploaded_photo_with_gps(client) -> int:
    """A photo uploaded from a source path, with GPS and EXIF, and its derived previews."""
    ctx = client.app.state.context
    data = _jpeg_with_gps()
    photo_id = receive(
        ctx.conn,
        ctx.originals,
        owner_id=OWNER,
        upload_id=add_upload(ctx.conn),
        rel_path=SOURCE_PATH,
        declared_hash=sha(data),
        data=data,
    ).photo_id
    drain(
        ctx.conn,
        {
            "thumbnail": thumbnail_handler(
                ctx.originals, ctx.derived, ctx.settings.thumb_grid_px, ctx.settings.thumb_detail_px
            )
        },
    )
    ctx.conn.execute(
        "UPDATE photos SET gps_lat = ?, gps_lon = ?, lens = ?, exif_json = ? WHERE id = ?",
        (GPS_LAT, GPS_LON, LENS, f'{{"Software": "{EXIF_MARKER}"}}', photo_id),
    )
    return photo_id


def _memory_link(
    client, title: str, description: str, words: str, *, show_names: bool = False
) -> str:
    for photo_id in (1, 2):
        add_photo_with_previews(client, photo_id)
    (group_id,) = add_memories(client, [Memory(title, description, [1, 2], "sig")])
    add_film(client, group_id, "en", words)
    return share(client, "memories", "memory-0", show_names=show_names)



def test_the_shared_pages_show_no_source_path_gps_or_exif(client):
    photo_id = _uploaded_photo_with_gps(client)
    add_memories(client, [Memory(PLAIN_TITLE, "", [photo_id], "sig")])
    token = share(client, "memories", "memory-0")

    pages = [client.get(f"/s/{token}"), client.get(f"/s/{token}/photo/{photo_id}")]

    for page in pages:
        assert page.status_code == 200
        assert linked_photo_ids(page.text, token) == {photo_id}
        for hidden in HIDDEN_TEXTS:
            assert hidden not in page.text, hidden


def test_the_shared_photo_bytes_carry_no_exif(client):
    photo_id = _uploaded_photo_with_gps(client)
    add_memories(client, [Memory(PLAIN_TITLE, "", [photo_id], "sig")])
    token = share(client, "memories", "memory-0")

    for size in ("grid", "detail"):
        response = client.get(f"/s/{token}/img/{photo_id}?size={size}")
        assert response.status_code == 200, size
        assert response.headers["content-type"] == "image/jpeg", size
        assert b"Exif\x00\x00" not in response.content, size
        with Image.open(io.BytesIO(response.content)) as image:
            assert dict(image.getexif()) == {}, size



def test_with_names_off_a_named_memory_gets_a_neutral_title_and_no_film(client):
    add_person(client.app.state.context.conn, name=PERSON)
    token = _memory_link(client, NAMED_TITLE, NAMED_DESCRIPTION, NAMED_WORDS)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert PERSON not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)
    assert not offers_the_film(response.text)
    assert linked_photo_ids(response.text, token) == {1, 2}
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=en").status_code == 404


def test_with_names_off_a_film_that_names_a_person_is_not_offered(client):
    add_person(client.app.state.context.conn, name=PERSON.upper())
    token = _memory_link(client, PLAIN_TITLE, "A calm day", NAMED_WORDS)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert PLAIN_TITLE in visible_text(response.text)
    assert not offers_the_film(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=en").status_code == 404


def test_with_names_off_a_name_inside_another_word_is_not_a_name(client):
    add_person(client.app.state.context.conn, name="Ann")
    token = _memory_link(client, "Annual picnic", "The annual picnic", "The annual picnic.")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert "Annual picnic" in visible_text(response.text)
    assert offers_the_film(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 200


def test_with_names_on_the_named_title_and_film_are_shown(client):
    add_person(client.app.state.context.conn, name=PERSON)
    token = _memory_link(client, NAMED_TITLE, NAMED_DESCRIPTION, NAMED_WORDS, show_names=True)

    response = client.get(f"/s/{token}")
    timeline = client.get(f"/s/{token}/timeline.json?lang=en")

    assert response.status_code == 200
    assert NAMED_TITLE in visible_text(response.text)
    assert NAMED_DESCRIPTION in visible_text(response.text)
    assert offers_the_film(response.text)
    assert timeline.status_code == 200
    assert timeline.json()["narration"] == NAMED_WORDS
    assert client.get(f"/s/{token}/audio/narration?lang=en").status_code == 200


def test_with_names_off_an_inflected_name_in_the_title_is_hidden(client):
    add_person(client.app.state.context.conn, name="Маша")
    token = _memory_link(client, "День рождения Маши", "Мы гуляли с Машей", PLAIN_WORDS)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert "Маш" not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)


def test_with_names_off_a_film_with_an_inflected_name_is_not_offered(client):
    add_person(client.app.state.context.conn, name="Маша")
    token = _memory_link(client, PLAIN_TITLE, "A calm day", "Мы гуляли с Машей у озера.")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert PLAIN_TITLE in visible_text(response.text)
    assert not offers_the_film(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=en").status_code == 404


def test_with_names_off_a_case_form_that_drops_a_vowel_of_the_name_is_hidden(client):
    add_person(client.app.state.context.conn, name="Павел")
    token = _memory_link(client, "День рождения Павла", "", "Мы гуляли с Павлом у озера.")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert "Павл" not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("Андрей", id="andrei"),
        pytest.param("Дмитрий", id="dmitrii"),
        pytest.param("Lulu", id="lulu"),
    ],
)
def test_with_names_off_the_exact_name_is_hidden_whatever_its_last_letter(client, name):
    add_person(client.app.state.context.conn, name=name)
    token = _memory_link(client, f"{name} at the lake", "", f"{name} swims.")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert name not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404


def _named_face(client, photo_id: int, name: str) -> None:
    """A face on `photo_id` attached to the person `name`."""
    conn = client.app.state.context.conn
    group = add_face_group(conn, person_id=add_person(conn, name=name))
    add_face(conn, photo_id=photo_id, group_id=group, vector=(1.0, 0.0))


def test_with_names_off_a_memory_with_a_named_face_withholds_its_title_and_film(client):
    token = _memory_link(client, PLAIN_TITLE, "A calm day", "Anna laughs in the water.")
    _named_face(client, 1, "Anna Smith")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert PLAIN_TITLE not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)
    assert not offers_the_film(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=en").status_code == 404


def test_with_names_off_a_film_that_spells_a_linked_name_in_latin_is_not_offered(client):
    token = _memory_link(client, PLAIN_TITLE, "A calm day", "Masha and I swam at noon.")
    _named_face(client, 2, "Маша")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert "Masha" not in response.text
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404


@pytest.mark.parametrize(
    ("person", "title"),
    [
        pytest.param("Маша", "Машин день рождения", id="possessive"),
        pytest.param("Anna Smith", "Anna at the lake", id="first-name-part"),
        pytest.param("Мария Иванова", "Мария смеётся", id="cyrillic-name-part"),
    ],
)
def test_with_names_off_a_name_form_with_no_linked_face_is_hidden(client, person, title):
    add_person(client.app.state.context.conn, name=person)
    token = _memory_link(client, title, "", PLAIN_WORDS)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert title not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)


@pytest.mark.parametrize(
    "decisions",
    [
        pytest.param({"story": {"teller": PERSON}}, id="teller"),
        pytest.param({"cast": {"offered": ["af_heart", "Grandma's voice"]}}, id="offered-voice"),
    ],
)
def test_with_names_off_a_film_told_or_cast_from_a_saved_voice_is_not_offered(client, decisions):
    conn = client.app.state.context.conn
    conn.execute(
        "INSERT INTO saved_voices(owner_id, name, created_at, person_id) VALUES (?, ?, ?, ?)",
        (OWNER, "Grandma's voice", NOW.isoformat(), add_person(conn, name=PERSON)),
    )
    for photo_id in (1, 2):
        add_photo_with_previews(client, photo_id)
    (group_id,) = add_memories(client, [Memory(PLAIN_TITLE, "", [1, 2], "sig")])
    add_film(client, group_id, "en", "I swam at noon.", decisions=decisions)
    token = share(client, "memories", "memory-0")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert PLAIN_TITLE in visible_text(response.text)
    assert not offers_the_film(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404


TRIBUTE_PERSON = "Anna"
TRIBUTE_TITLE = "Анна и море"
TRIBUTE_DESCRIPTION = "Анна ныряет первой"
TRIBUTE_WORDS = "Анна ныряет первой и смеётся."


def _tribute_of_a_named_person(client) -> int:
    """A tribute to TRIBUTE_PERSON over photos 1 and 2, with TRIBUTE_PERSON's named face on both; its group
    id. Stored the way a tribute is: one more `memory` group with kind `tribute`."""
    conn = client.app.state.context.conn
    for photo_id in (1, 2):
        add_photo_with_previews(client, photo_id)
    person_id = add_person(conn, name=TRIBUTE_PERSON)
    face_group = add_face_group(conn, person_id=person_id)
    for photo_id in (1, 2):
        add_face(conn, photo_id=photo_id, group_id=face_group, vector=(1.0, 0.0))
    params = {"signature": "", "kind": "tribute", "person_id": person_id, "person_name": TRIBUTE_PERSON}
    group_id = int(
        conn.execute(
            "INSERT INTO groups(owner_id, kind, name, description, params, status, created_at)"
            " VALUES (?, 'memory', ?, ?, ?, 'accepted', ?)",
            (OWNER, TRIBUTE_TITLE, TRIBUTE_DESCRIPTION, json.dumps(params), NOW.isoformat()),
        ).lastrowid
    )
    conn.executemany(
        "INSERT INTO group_photos(group_id, photo_id, rank) VALUES (?, ?, ?)",
        [(group_id, photo_id, rank) for rank, photo_id in enumerate((1, 2))],
    )
    conn.commit()
    return group_id


def test_with_names_off_a_tribute_shared_from_its_card_hides_the_person(client):
    group_id = _tribute_of_a_named_person(client)
    add_film(client, group_id, "ru", TRIBUTE_WORDS)
    token = share(client, "tributes", "memory-0")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    text = visible_text(response.text)
    assert "Анна" not in text
    assert NEUTRAL_TITLE in text
    assert client.get(f"/s/{token}/timeline.json?lang=ru").status_code == 404


@pytest.mark.parametrize(
    "unlink",
    [
        pytest.param("DELETE FROM people WHERE name = ?", id="person-deleted"),
        pytest.param(
            "UPDATE face_groups SET person_id = NULL"
            " WHERE person_id = (SELECT id FROM people WHERE name = ?)",
            id="face-detached",
        ),
    ],
)
def test_with_names_off_a_tribute_hides_its_person_after_the_person_is_unlinked(client, unlink):
    group_id = _tribute_of_a_named_person(client)
    add_film(client, group_id, "ru", TRIBUTE_WORDS)
    token = share(client, "tributes", "memory-0")
    conn = client.app.state.context.conn
    conn.execute(unlink, (TRIBUTE_PERSON,))
    conn.commit()

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    text = visible_text(response.text)
    assert "Анна" not in text
    assert NEUTRAL_TITLE in text
    assert client.get(f"/s/{token}/timeline.json?lang=ru").status_code == 404


def test_with_names_off_a_film_told_as_a_tribute_is_not_offered(client):
    conn = client.app.state.context.conn
    add_photo_with_previews(client, 1)
    add_person(conn, name=TRIBUTE_PERSON)
    group_id = int(
        conn.execute(
            "INSERT INTO groups(owner_id, kind, name, description, params, status, created_at)"
            " VALUES (?, 'memory', 'Lake day', 'A calm day', ?, 'accepted', ?)",
            (OWNER, json.dumps({"signature": "", "kind": "event"}), NOW.isoformat()),
        ).lastrowid
    )
    conn.execute("INSERT INTO group_photos(group_id, photo_id, rank) VALUES (?, 1, 0)", (group_id,))
    conn.commit()
    add_film(client, group_id, "ru", TRIBUTE_WORDS, decisions={"story": {"tribute": TRIBUTE_PERSON}})
    token = share(client, "memories", "memory-0")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert "Анна" not in visible_text(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=ru").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=ru").status_code == 404


def test_with_names_on_a_tribute_shared_from_its_card_shows_its_title_and_film(client):
    group_id = _tribute_of_a_named_person(client)
    add_film(client, group_id, "ru", TRIBUTE_WORDS)
    token = share(client, "tributes", "memory-0", show_names=True)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert TRIBUTE_TITLE in visible_text(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=ru").status_code == 200


def test_deleting_a_tribute_removes_its_links(client):
    group_id = _tribute_of_a_named_person(client)
    token = share(client, "tributes", "memory-0")

    deleted = client.post(f"/organize/memories/{group_id}/delete", follow_redirects=False)

    assert deleted.status_code == 303
    assert link_count(client) == 0
    assert_not_found_everywhere(client, token, 1)


ENGLISH_LIST_TEXTS = ("Revoke", "Never", "never", "Memory", "Album")
ENGLISH_FORM_TEXTS = ("Create link", "Show people's names")


def _named_memory_link(client) -> str:
    add_person(client.app.state.context.conn, name=PERSON)
    for photo_id in (1, 2):
        add_photo_with_previews(client, photo_id)
    add_memories(client, [Memory(NAMED_TITLE, "", [1, 2], "sig")])
    return share(client, "memories", "memory-0")


def test_the_share_form_on_a_card_is_russian(client):
    july_album(client)
    store_language(client, "ru")

    form = share_form(client.get("/organize?by=date&grain=month").text, JULY_KEY)

    assert has_cyrillic(form.text)
    for english in ENGLISH_FORM_TEXTS:
        assert english not in form.text, english


def test_the_shared_list_is_russian(client):
    store_language(client, "ru")
    token = _named_memory_link(client)

    response = client.get("/shares")
    text = visible_text(main(response.text))

    assert response.status_code == 200
    assert token in listed_links(response.text)
    assert has_cyrillic(text)
    for english in ENGLISH_LIST_TEXTS:
        assert not re.search(rf"\b{english}\b", text), english


def test_a_shared_page_uses_the_owners_russian(client):
    store_language(client, "ru")
    token = _named_memory_link(client)

    response = client.get(f"/s/{token}")
    text = visible_text(response.text)

    assert response.status_code == 200
    assert html_lang(response.text) == "ru"
    assert NEUTRAL_TITLE not in text
    assert has_cyrillic(text)


def test_a_shared_page_uses_english_when_the_owner_reads_english(client):
    token = _named_memory_link(client)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert html_lang(response.text) == "en"
    assert NEUTRAL_TITLE in visible_text(response.text)
