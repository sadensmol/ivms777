"""The test library, the link helpers and the page readers of the share-link player tests
(design §11.4: the player serves the main app's `share_links`). No `web.app` import here:
the player tests must not need the main app."""

import importlib
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from albums.memory_store import Memory, MemoryText, group_id_for_album_key, replace_memories
from albums.share_links import LinkOptions, ShareLink, create_memory_link
from config import Settings
from feed.store import Presentation, save_presentation
from ingest.thumbs import thumb_key
from storage.local import LocalStorage
from tests.factories import add_photo
from tests.pages import Page, visible_text

OWNER = 1
OTHER_OWNER = 2

PUBLIC_URL = "https://films.example.test"
PLAYER_BASE = "https://testserver"
# Nothing listens on the discard port: cloudflared's metrics are "not running".
CLOSED_METRICS = "http://127.0.0.1:9"
QUICK_HOST = "quiet-river-1234.trycloudflare.com"

TITLE = "Summer at the lake"
DESCRIPTION = "We swam every morning before breakfast."
RUSSIAN = MemoryText(title="Лето на озере", description="Мы купались каждое утро до завтрака.")
OTHER_TITLE = "Grandma's garden"
FOREIGN_TITLE = "Someone else's trip"

LOGIN = "anna.k"
PASSWORD = "lake-house-2025"

FILM_PHOTOS = (1, 2, 3, 4)       # owner 1, memory-0
OTHER_FILM_PHOTO = 6             # owner 1, memory-1
FOREIGN_PHOTO = 5                # owner 2, its memory-0
JPEG_START = b"\xff\xd8\xff"


def shots(*photo_ids: int) -> dict:
    return {"seconds": 5 * len(photo_ids),
            "shots": [{"photo_id": pid, "at": 5 * index, "seconds": 5, "line": ""}
                      for index, pid in enumerate(photo_ids)]}


EN_TIMELINE = shots(1, 2)
RU_TIMELINE = shots(2, 3)
REGENERATED_TIMELINE = shots(3, 1, 2)

AUDIO = {
    ("film", "en", "music"): b"RIFF-film-en-music",
    ("film", "en", "narration"): b"RIFF-film-en-narration",
    ("film", "ru", "music"): b"RIFF-film-ru-music",
    ("film", "ru", "narration"): b"RIFF-film-ru-narration",
    ("other", "en", "music"): b"RIFF-other-en-music",
    ("other", "en", "narration"): b"RIFF-other-en-narration",
    ("foreign", "en", "music"): b"RIFF-foreign-en-music",
    ("foreign", "en", "narration"): b"RIFF-foreign-en-narration",
}


def audio_key(film: str, language: str, kind: str) -> str:
    return f"{film}-{language}-{kind}.wav"


def detail_bytes(photo_id: int) -> bytes:
    return JPEG_START + f"detail-thumbnail-{photo_id}".encode()


def grid_bytes(photo_id: int) -> bytes:
    return JPEG_START + f"grid-thumbnail-{photo_id}".encode()


def share_settings(data_dir: Path, **overrides: object) -> Settings:
    """The root conftest's offline settings, plus a fixed player address and a metrics
    address where nothing answers, so no test ever reaches a real cloudflared."""
    values: dict[str, object] = {
        "data_dir": data_dir, "use_fake_embedder": True, "use_fake_inference": True,
        "models_base_url": "http://models.invalid:9000", "require_login": False,
        "player_public_url": PUBLIC_URL, "tunnel_metrics_url": CLOSED_METRICS,
    }
    values.update(overrides)
    return Settings(**values)


def merged(module: str, name: str):
    """`module.name`; a missing one fails the test by assertion, not by an import error."""
    found = getattr(importlib.import_module(module), name, None)
    assert found is not None, f"{module} has no {name}"
    return found


class LazyClient:
    """A `TestClient` of an app that is built on its first use, inside the test. An app
    that does not build fails the test by assertion, not as a setup error."""

    def __init__(self, build: Callable[[], FastAPI]) -> None:
        self._build = build
        self._client: TestClient | None = None

    def _open(self) -> TestClient:
        if self._client is None:
            try:
                client = TestClient(self._build())
                client.__enter__()
            except Exception as error:
                raise AssertionError(f"the app does not build: {error!r}") from error
            self._client = client
        return self._client

    def __getattr__(self, name: str):
        return getattr(self._open(), name)

    def close(self) -> None:
        if self._client is not None:
            self._client.__exit__(None, None, None)


@dataclass(frozen=True, kw_only=True)
class Library:
    film: int          # owner 1, memory-0: ready films in en and ru
    other_film: int    # owner 1, memory-1: a ready en film
    foreign_film: int  # owner 2, memory-0: a ready en film


def ready_film(conn: sqlite3.Connection, group_id: int, film: str, language: str,
               timeline: dict) -> None:
    save_presentation(conn, Presentation(
        group_id=group_id, language=language, signature="sig", timeline=timeline,
        music_key=audio_key(film, language, "music"),
        narration_key=audio_key(film, language, "narration"),
        status="ready", error=None, decisions={}))


def build_library(conn: sqlite3.Connection, settings: Settings) -> Library:
    thumbs = LocalStorage(settings.thumb_dir)
    for pid, owner in [*((p, OWNER) for p in FILM_PHOTOS), (OTHER_FILM_PHOTO, OWNER),
                       (FOREIGN_PHOTO, OTHER_OWNER)]:
        content_hash = f"{pid:064x}"
        add_photo(conn, photo_id=pid, owner_id=owner, content_hash=content_hash,
                  thumb_key=thumb_key(content_hash, settings.thumb_grid_px), width=4000,
                  height=3000, shot_at=f"2025-07-1{pid}T10:00:00")
        thumbs.write(thumb_key(content_hash, settings.thumb_detail_px), detail_bytes(pid))
        thumbs.write(thumb_key(content_hash, settings.thumb_grid_px), grid_bytes(pid))
    replace_memories(conn, OWNER, [
        Memory(TITLE, DESCRIPTION, list(FILM_PHOTOS), "sig-a", texts={"ru": RUSSIAN}),
        Memory(OTHER_TITLE, "Tomatoes and roses.", [OTHER_FILM_PHOTO], "sig-b"),
    ])
    replace_memories(conn, OTHER_OWNER, [
        Memory(FOREIGN_TITLE, "Not yours.", [FOREIGN_PHOTO], "sig-c")])
    film = group_id_for_album_key(conn, OWNER, "memory-0")
    other_film = group_id_for_album_key(conn, OWNER, "memory-1")
    foreign_film = group_id_for_album_key(conn, OTHER_OWNER, "memory-0")
    assert film is not None and other_film is not None and foreign_film is not None
    audio = LocalStorage(settings.audio_dir)
    for (name, language, kind), data in AUDIO.items():
        audio.write(audio_key(name, language, kind), data)
    ready_film(conn, film, "film", "en", EN_TIMELINE)
    ready_film(conn, film, "film", "ru", RU_TIMELINE)
    ready_film(conn, other_film, "other", "en", shots(OTHER_FILM_PHOTO))
    ready_film(conn, foreign_film, "foreign", "en", shots(FOREIGN_PHOTO))
    return Library(film=film, other_film=other_film, foreign_film=foreign_film)


def link_options(*, show_names: bool = True, login: str | None = None,
                 password: str | None = None) -> LinkOptions:
    """Options of a link with no expiry, with an optional login and password."""
    if login is None and password is None:
        return LinkOptions(expires_on=None, show_names=show_names)
    fields = set(getattr(LinkOptions, "__dataclass_fields__", {}))
    assert {"login", "password"} <= fields, "LinkOptions takes no login or password"
    return LinkOptions(expires_on=None, show_names=show_names, login=login,
                       password=password)


def jwt_for(settings: Settings, link: ShareLink) -> str:
    """The player's name for `link`: its JWT, signed with the share key."""
    secret = merged("albums.share_links", "share_secret")(settings, create=True)
    assert secret is not None, "the app made no share key"
    return merged("albums.share_links", "link_jwt")(link, secret)


def open_link(conn: sqlite3.Connection, settings: Settings, group_id: int, *,
              owner_id: int = OWNER, show_names: bool = True, login: str | None = None,
              password: str | None = None) -> tuple[ShareLink, str]:
    """A memory link with no expiry, made through the share store, and its JWT."""
    link = create_memory_link(conn, owner_id, group_id,
                              link_options(show_names=show_names, login=login,
                                           password=password),
                              datetime.now(tz=UTC))
    return link, jwt_for(settings, link)


def media_paths(token: str, photo_id: int = 1) -> list[str]:
    return [f"/s/{token}/img/{photo_id}", f"/s/{token}/img/{photo_id}?size=detail",
            f"/s/{token}/timeline.json?lang=en", f"/s/{token}/audio/music?lang=en",
            f"/s/{token}/audio/narration?lang=en"]


def viewer_paths(token: str, photo_id: int = 1) -> list[str]:
    """Every `/s/` route of a link: the grid, the photo leaf and the media."""
    return [f"/s/{token}", f"/s/{token}/photo/{photo_id}", *media_paths(token, photo_id)]


FILM_TEXTS = (TITLE, DESCRIPTION, RUSSIAN.title, RUSSIAN.description)


def assert_no_film_data(body: bytes) -> None:
    text = body.decode("utf-8", errors="replace")
    assert "photo_id" not in text
    for film_text in FILM_TEXTS:
        assert film_text not in text
    assert JPEG_START not in body
    assert body not in AUDIO.values()


def assert_link_dead(client, token: str) -> None:
    """The plain 404 on every `/s/` route, with no photo and no film data."""
    for path in viewer_paths(token):
        answer = client.get(path)
        assert answer.status_code == 404, path
        assert "not found" in visible_text(answer.text).lower(), path
        assert not answer.headers.get("content-type", "").startswith("image/"), path
        assert_no_film_data(answer.content)


def share_rows(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT count(*) FROM share_links").fetchone()[0])


def references(html: str) -> list[str]:
    """Every address the page links, loads or posts to."""
    return [value for element in Page(html).elements
            for name, value in element.attrs.items() if name in {"href", "src", "action"}]


def link_tokens(html: str, base: str = PUBLIC_URL) -> list[str]:
    """The tokens of every `<base>/s/<token>` address the page shows or offers to copy, in
    order, without repeats."""
    page = Page(html)
    shown = [page.text, *(value for element in page.elements
                          for name, value in element.attrs.items()
                          if name in {"href", "value"} or name.startswith("data-"))]
    prefix = f"{base}/s/"
    found = [word[len(prefix):].rstrip(".,;") for text in shown for word in text.split()
             if word.startswith(prefix)]
    return list(dict.fromkeys(found))
