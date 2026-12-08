"""The player app (design §11.4): its own process that plays one shared film from a
signed link. It reads the database read-only, writes nothing and loads no model."""

import sqlite3
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from albums.memory_store import memory_text
from config import Settings
from feed.shares import (
    FilmShare,
    active_share,
    credentials_match,
    share_id_from_token,
    share_secret,
)
from feed.store import Presentation, read_presentation
from i18n import script_catalog, translate
from ingest.thumbs import thumb_key
from storage.local import LocalStorage

TEMPLATE_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent.parent / "web" / "static"
UNLOCK_COOKIE = "ivms777_unlock"
UNLOCK_HOURS = 12
_UNLOCK_USE = "unlock"
_AUDIO_KINDS = ("music", "narration")
_PRIVATE_HEADERS = {"Referrer-Policy": "no-referrer", "X-Robots-Tag": "noindex, nofollow"}


@dataclass(frozen=True, slots=True)
class Dead:
    """The token or its share does not work."""


@dataclass(frozen=True, slots=True)
class Locked:
    share: FilmShare


@dataclass(frozen=True, slots=True)
class NotReady:
    share: FilmShare


@dataclass(frozen=True, slots=True)
class Playing:
    share: FilmShare
    film: Presentation


type Link = Dead | Locked | NotReady | Playing


class _ReadOnlyDatabase:
    """One read-only connection per thread: the player never writes, and a connection
    is not safe across FastAPI's threadpool (`web.deps.AppContext`)."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._local = threading.local()

    @property
    def conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(f"{self._db_path.as_uri()}?mode=ro", uri=True,
                                   check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000")
            self._local.conn = conn
        return conn


def _ready(film: Presentation | None) -> bool:
    return film is not None and film.status == "ready" and film.narration_key is not None


def _unlock_token(share: FilmShare, secret: bytes) -> str:
    expires = datetime.now(UTC) + timedelta(hours=UNLOCK_HOURS)
    return jwt.encode({"sub": share.id, "use": _UNLOCK_USE, "exp": int(expires.timestamp())},
                      secret, algorithm="HS256")


def _unlocked(request: Request, share: FilmShare, secret: bytes) -> bool:
    cookie = request.cookies.get(UNLOCK_COOKIE)
    if not cookie:
        return False
    try:
        claims = jwt.decode(cookie, secret, algorithms=["HS256"],
                            options={"require": ["sub", "exp", "use"]})
    except jwt.InvalidTokenError:
        return False
    return claims["sub"] == share.id and claims["use"] == _UNLOCK_USE


def create_player(settings: Settings) -> FastAPI:
    app = FastAPI(title="ivms777 player")
    database = _ReadOnlyDatabase(settings.db_path)
    audio = LocalStorage(settings.audio_dir)
    thumbs = LocalStorage(settings.thumb_dir)
    templates = Jinja2Templates(directory=str(TEMPLATE_DIR))
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def private(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers.update(_PRIVATE_HEADERS)
        return response

    def _secret() -> bytes | None:
        return share_secret(settings, create=False)

    def _link(request: Request, token: str) -> Link:
        secret = _secret()
        share_id = share_id_from_token(token, secret) if secret is not None else None
        if secret is None or share_id is None:
            return Dead()
        share = active_share(database.conn, share_id, datetime.now(UTC))
        if share is None:
            return Dead()
        if share.has_password and not _unlocked(request, share, secret):
            return Locked(share)
        film = read_presentation(database.conn, share.group_id, share.language)
        if film is None or not _ready(film):
            return NotReady(share)
        return Playing(share, film)

    def _page(request: Request, name: str, language: str, status: int = 200,
              **values: object) -> HTMLResponse:
        def t(text: str, /, **params: object) -> str:
            return translate(language, text, **params)

        response = templates.TemplateResponse(
            request, name, {"t": t, "language": language, **values}, status_code=status)
        response.headers["Cache-Control"] = "no-store"
        return response

    def _dead_page(request: Request) -> HTMLResponse:
        return _page(request, "player_gone.html", "en", status=404)

    def _locked_page(request: Request, token: str, share: FilmShare,
                     refused: bool = False) -> HTMLResponse:
        return _page(request, "player_locked.html", share.language,
                     status=401 if refused else 200, token=token, refused=refused)

    @app.get("/s/{token}", response_class=HTMLResponse)
    def page(request: Request, token: str) -> HTMLResponse:
        match _link(request, token):
            case Dead():
                return _dead_page(request)
            case Locked(share):
                return _locked_page(request, token, share)
            case NotReady(share):
                return _page(request, "player_unavailable.html", share.language)
            case Playing(share, film):
                text = memory_text(database.conn, share.group_id, share.language)
                return _page(
                    request, "player.html", share.language, token=token, title=text.title,
                    description=text.description, has_music=bool(film.music_key),
                    script_catalog=dict(script_catalog(share.language)))

    @app.post("/s/{token}/unlock", response_class=HTMLResponse)
    def unlock(request: Request, token: str, login: str = Form(""),
               password: str = Form("")) -> Response:
        link = _link(request, token)
        secret = _secret()
        match link:
            case Dead():
                return _dead_page(request)
            case Locked(share) if secret is not None:
                if not credentials_match(database.conn, share.id, login, password):
                    return _locked_page(request, token, share, refused=True)
                response = RedirectResponse(f"/s/{token}", status_code=303)
                response.set_cookie(
                    UNLOCK_COOKIE, _unlock_token(share, secret), max_age=UNLOCK_HOURS * 3600,
                    path=f"/s/{token}", httponly=True, secure=True, samesite="lax")
                return response
            case _:
                return RedirectResponse(f"/s/{token}", status_code=303)

    def _film(request: Request, token: str) -> Playing | Response:
        match _link(request, token):
            case Playing() as playing:
                return playing
            case Locked():
                return Response(status_code=401)
            case _:
                return Response(status_code=404)

    @app.get("/s/{token}/timeline.json")
    def timeline(request: Request, token: str) -> Response:
        found = _film(request, token)
        if not isinstance(found, Playing):
            return found
        return JSONResponse(found.film.timeline)

    @app.get("/s/{token}/audio/{kind}")
    def audio_track(request: Request, token: str, kind: str) -> Response:
        found = _film(request, token)
        if not isinstance(found, Playing):
            return found
        blob = found.film.music_key if kind == "music" else found.film.narration_key
        if kind not in _AUDIO_KINDS or not blob or not audio.exists(blob):
            return Response(status_code=404)
        return Response(audio.read(blob), media_type="audio/wav")

    @app.get("/s/{token}/photo/{photo_id}")
    def photo(request: Request, token: str, photo_id: int) -> Response:
        found = _film(request, token)
        if not isinstance(found, Playing):
            return found
        shot_ids = {shot.get("photo_id") for shot in found.film.timeline.get("shots", [])}
        row = database.conn.execute(
            "SELECT content_hash, thumb_key FROM photos WHERE id = ? AND owner_id = ?",
            (photo_id, found.share.owner_id),
        ).fetchone() if photo_id in shot_ids else None
        if row is None or row["thumb_key"] is None:
            return Response(status_code=404)
        key = thumb_key(row["content_hash"], settings.thumb_detail_px)
        if not thumbs.exists(key):
            return Response(status_code=404)
        return Response(thumbs.read(key), media_type="image/jpeg")

    return app


def app_factory() -> FastAPI:
    from config import get_settings

    return create_player(get_settings())
