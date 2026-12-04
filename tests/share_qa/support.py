"""Shared constants, the test library and the link helpers of the film-share QA tests
(TECH-84). No `web.app` import here: the player tests must not need the main app."""

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from albums.memory_store import Memory, MemoryText, group_id_for_album_key, replace_memories
from config import Settings
from feed.shares import FilmShare, create_share, share_secret, share_token
from feed.store import Presentation, save_presentation
from ingest.thumbs import thumb_key
from storage.local import LocalStorage
from tests.factories import add_photo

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

DEAD_LINK = "This link does not work"
NOT_AVAILABLE = "This film is not available right now"

FILM_PHOTOS = (1, 2, 3, 4)       # owner 1, memory-0; photo 4 is in no shot
OTHER_FILM_PHOTO = 6             # owner 1, memory-1
FOREIGN_PHOTO = 5                # owner 2, its memory-0
UNSHOT_PHOTO = 4


def shots(*photo_ids: int) -> dict:
    return {"seconds": 5 * len(photo_ids),
            "shots": [{"photo_id": pid, "at": 5 * index, "seconds": 5}
                      for index, pid in enumerate(photo_ids)]}


EN_TIMELINE = shots(1, 2)
RU_TIMELINE = shots(2, 3)
REGENERATED_TIMELINE = shots(3, 1, 2)
OTHER_TIMELINE = shots(OTHER_FILM_PHOTO)
FOREIGN_TIMELINE = shots(FOREIGN_PHOTO)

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
    return f"detail-thumbnail-{photo_id}".encode()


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
        content_hash = f"h{pid}"
        add_photo(conn, photo_id=pid, owner_id=owner, content_hash=content_hash,
                  thumb_key=f"{pid}.jpg", width=4000, height=3000,
                  shot_at=f"2025-07-1{pid}T10:00:00")
        thumbs.write(thumb_key(content_hash, settings.thumb_detail_px), detail_bytes(pid))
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
    ready_film(conn, other_film, "other", "en", OTHER_TIMELINE)
    ready_film(conn, foreign_film, "foreign", "en", FOREIGN_TIMELINE)
    return Library(film=film, other_film=other_film, foreign_film=foreign_film)


def token_for(settings: Settings, share: FilmShare) -> str:
    secret = share_secret(settings, create=True)
    assert secret is not None, "the app made no share secret"
    return share_token(share, secret)


def open_share(conn: sqlite3.Connection, settings: Settings, group_id: int,
               language: str = "en", *, login: str | None = None,
               password: str | None = None) -> tuple[FilmShare, str]:
    """A 7-day share of owner 1's film, made through the share store, and its token."""
    share = create_share(conn, OWNER, group_id, language, days=7, login=login,
                         password=password)
    return share, token_for(settings, share)


def media_paths(token: str, photo_id: int = 1) -> list[str]:
    return [f"/s/{token}/timeline.json", f"/s/{token}/audio/music",
            f"/s/{token}/audio/narration", f"/s/{token}/photo/{photo_id}"]


FILM_TEXTS = (TITLE, DESCRIPTION, RUSSIAN.title, RUSSIAN.description)
FILM_BYTES = (*AUDIO.values(), *(detail_bytes(p) for p in (*FILM_PHOTOS, OTHER_FILM_PHOTO)))


def assert_no_film_data(body: bytes) -> None:
    text = body.decode("utf-8", errors="replace")
    assert "photo_id" not in text
    for film_text in FILM_TEXTS:
        assert film_text not in text
    assert body not in FILM_BYTES


def assert_link_dead(player, token: str) -> None:
    """AC3: the "does not work" page with 404, every media URL 404, no film data."""
    page = player.get(f"/s/{token}")
    assert page.status_code == 404
    assert DEAD_LINK in page.text
    assert_no_film_data(page.content)
    for path in media_paths(token):
        answer = player.get(path)
        assert answer.status_code == 404, path
        assert_no_film_data(answer.content)


def share_rows(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT count(*) FROM film_shares").fetchone()[0])


_CYRILLIC = re.compile(r"[А-Яа-яЁё]")


def has_cyrillic(text: str) -> bool:
    return _CYRILLIC.search(text) is not None


def visible_text(html: str) -> str:
    without_scripts = re.sub(r"<(script|style)\b.*?</\1>", " ", html, flags=re.DOTALL)
    return re.sub(r"<[^>]+>", " ", without_scripts)


def link_tokens(text: str, base: str = PUBLIC_URL) -> list[str]:
    """The tokens of every `<base>/s/<token>` link in `text`, in order, without repeats."""
    found = re.findall(rf"{re.escape(base)}/s/([A-Za-z0-9_.\-]+)", text)
    return list(dict.fromkeys(found))
