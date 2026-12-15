"""The viewer's pages of a share link (design §3.2, §11.4, §13.1): the `/s/{token}` grid,
photo leaf, images and film, and the login form of a link with a password.

Two processes serve them from this one module: `app` on the LAN, where a token is the
link's stored token, and the `player` on the internet, where a token is the link's JWT.
`find` turns a token into its active link. Every route first finds that link; an unknown,
expired or revoked token, and a photo outside the link, get the same plain 404. A link
with a password answers its pages with the login form and its files with 401 until this
browser unlocks it. The pages link to nothing outside `/s/<token>` and `/static/`.
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import jwt
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from albums.memory_store import tribute_person
from albums.share_links import (
    ShareLink,
    credentials_match,
    link_photo_ids,
    names_people,
    people_linked_to_film,
    people_linked_to_photos,
    share_secret,
)
from feed.language import DISPLAY as FILM_LANGUAGE_DISPLAY
from feed.language import LANGUAGES as FILM_LANGUAGES
from feed.store import Presentation, read_presentation
from ingest.thumbs import thumb_key
from web.accounts_api import working_for
from web.deps import AppContext

VIEWER_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "same-origin",
    "X-Robots-Tag": "noindex",
}
UNLOCK_COOKIE = "ivms777_share_unlock"
UNLOCK_HOURS = 12
_UNLOCK_USE = "unlock"

type FindLink = Callable[[str, datetime], ShareLink | None]


def _film_words(timeline: dict) -> list[str]:
    """Every word the film shows or speaks: its narration, its passages and script, and
    each shot's line."""
    words: list[str] = []

    def collect(value: object) -> None:
        if isinstance(value, str):
            words.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    for field in ("narration", "passages", "script"):
        collect(timeline.get(field))
    for shot in timeline.get("shots") or []:
        if isinstance(shot, dict):
            collect(shot.get("line"))
    return words


def _unlock_token(link: ShareLink, secret: bytes, now: datetime) -> str:
    expires = now + timedelta(hours=UNLOCK_HOURS)
    return jwt.encode({"sub": str(link.id), "use": _UNLOCK_USE,
                       "exp": int(expires.timestamp())}, secret, algorithm="HS256")


def _unlocked(request: Request, link: ShareLink, secret: bytes | None) -> bool:
    cookie = request.cookies.get(UNLOCK_COOKIE)
    if not cookie or secret is None:
        return False
    try:
        claims = jwt.decode(cookie, secret, algorithms=["HS256"],
                            options={"require": ["sub", "exp", "use"]})
    except jwt.InvalidTokenError:
        return False
    return claims["sub"] == str(link.id) and claims["use"] == _UNLOCK_USE


def register_viewer(
    app: FastAPI,
    context: Callable[[], AppContext],
    templates: Jinja2Templates,
    find: FindLink,
    *,
    writes_secret: bool,
) -> None:
    """The viewer routes on `app`. `writes_secret`: whether this process may write the
    share key on the first unlock (`app` may; the player only reads)."""
    if not hasattr(app.state, "clock"):
        app.state.clock = lambda: datetime.now(tz=UTC)

    def now() -> datetime:
        return app.state.clock()

    def secret() -> bytes | None:
        return share_secret(context().settings, create=writes_secret)

    def viewing(token: str) -> ShareLink:
        link = find(token, now())
        if link is None:
            raise HTTPException(status_code=404, headers=VIEWER_HEADERS)
        return link

    def locked(request: Request, link: ShareLink) -> bool:
        return link.has_password and not _unlocked(request, link, secret())

    def opened(request: Request, token: str) -> ShareLink:
        """The link of a file route: 404 when it does not work, 401 while it is locked."""
        link = viewing(token)
        if locked(request, link):
            raise HTTPException(status_code=401, headers=VIEWER_HEADERS)
        return link

    def photo_ids(link: ShareLink) -> list[int]:
        return link_photo_ids(context().conn, link)

    def in_link(link: ShareLink, photo_id: int) -> list[int]:
        ids = photo_ids(link)
        if photo_id not in ids:
            raise HTTPException(status_code=404, headers=VIEWER_HEADERS)
        return ids

    def hides_names(link: ShareLink, texts: list[str]) -> bool:
        """With names off: whether these texts may name a person. First by person ids — a
        tribute, or a memory with a named face on any of its photos — then, for text no id
        is linked to, by the names themselves (design §3.2)."""
        if link.show_names:
            return False
        ctx = context()
        owner_id = link.owner_id
        if link.kind == "memory" and link.group_id is not None and (
            tribute_person(ctx.conn, link.group_id) is not None
            or people_linked_to_photos(ctx.conn, owner_id, photo_ids(link))
        ):
            return True
        return names_people(ctx.conn, owner_id, texts)

    def film_hides_names(link: ShareLink, film: Presentation) -> bool:
        if link.show_names:
            return False
        ctx = context()
        return (people_linked_to_film(ctx.conn, link.owner_id, film.timeline,
                                      film.decisions)
                or hides_names(link, [link.title, link.description,
                                      *_film_words(film.timeline)]))

    def films(link: ShareLink) -> dict[str, Presentation]:
        """The ready films a viewer of a memory link may play, by language."""
        if link.kind != "memory" or link.group_id is None:
            return {}
        found: dict[str, Presentation] = {}
        for language in FILM_LANGUAGES:
            film = read_presentation(context().conn, link.group_id, language)
            if (film is None or film.status != "ready" or film.narration_key is None
                    or film_hides_names(link, film)):
                continue
            found[language] = film
        return found

    def film(link: ShareLink, lang: str | None) -> Presentation:
        ready = films(link)
        chosen = lang if lang is not None else next(iter(ready), None)
        if chosen not in ready:
            raise HTTPException(status_code=404, headers=VIEWER_HEADERS)
        return ready[chosen]

    def heading(link: ShareLink) -> tuple[str | None, str]:
        """The title and description a viewer sees; None = the neutral title."""
        if hides_names(link, [link.title, link.description]):
            return None, ""
        return link.title, link.description

    def page(request: Request, link: ShareLink, name: str, values: dict,
             status: int = 200) -> HTMLResponse:
        with working_for(link.owner_id):
            response = templates.TemplateResponse(request, name, values, status_code=status)
        response.headers.update(VIEWER_HEADERS)
        return response

    def login_form(request: Request, token: str, link: ShareLink,
                   refused: bool = False) -> HTMLResponse:
        """The form a locked link answers with. The title stays hidden until it is
        unlocked; a wrong login and a wrong password read the same."""
        return page(request, link, "share_locked.html",
                    {"token": token, "kind": link.kind, "refused": refused},
                    status=401 if refused else 200)

    @app.get("/s/{token}", response_class=HTMLResponse)
    def shared(request: Request, token: str, lang: str | None = None) -> HTMLResponse:
        link = viewing(token)
        if locked(request, link):
            return login_form(request, token, link)
        title, description = heading(link)
        ready = films(link)
        language = lang if lang in ready else next(iter(ready), None)
        return page(request, link, "share.html", {
            "token": token,
            "kind": link.kind,
            "title": title,
            "description": description,
            "photo_ids": photo_ids(link),
            "language": language,
            "others": [(code, FILM_LANGUAGE_DISPLAY[code]) for code in ready if code != language],
            "has_music": bool(language and ready[language].music_key),
        })

    @app.post("/s/{token}/unlock", response_class=HTMLResponse)
    def unlock(request: Request, token: str, login: str = Form(""),
               password: str = Form("")) -> Response:
        link = viewing(token)
        key = secret()
        if not link.has_password or key is None:
            return RedirectResponse(f"/s/{token}", status_code=303, headers=VIEWER_HEADERS)
        if not credentials_match(context().conn, link.id, login, password):
            return login_form(request, token, link, refused=True)
        response = RedirectResponse(f"/s/{token}", status_code=303, headers=VIEWER_HEADERS)
        response.set_cookie(
            UNLOCK_COOKIE, _unlock_token(link, key, now()), max_age=UNLOCK_HOURS * 3600,
            path=f"/s/{token}", httponly=True, samesite="lax",
            secure=request.url.scheme == "https")
        return response

    @app.get("/s/{token}/photo/{photo_id}", response_class=HTMLResponse)
    def shared_photo(request: Request, token: str, photo_id: int) -> HTMLResponse:
        link = viewing(token)
        if locked(request, link):
            return login_form(request, token, link)
        ids = in_link(link, photo_id)
        index = ids.index(photo_id)
        title, _ = heading(link)
        return page(request, link, "share_photo.html", {
            "token": token,
            "kind": link.kind,
            "title": title,
            "photo_id": photo_id,
            "position": index + 1,
            "total": len(ids),
            "previous": ids[index - 1] if index > 0 else None,
            "next": ids[index + 1] if index + 1 < len(ids) else None,
        })

    @app.get("/s/{token}/img/{photo_id}")
    def shared_image(request: Request, token: str, photo_id: int,
                     size: str = "grid") -> Response:
        link = opened(request, token)
        in_link(link, photo_id)
        ctx = context()
        row = ctx.conn.execute(
            "SELECT content_hash, thumb_key FROM photos WHERE id = ? AND owner_id = ?",
            (photo_id, link.owner_id),
        ).fetchone()
        if row is None or row["thumb_key"] is None:
            raise HTTPException(status_code=404, headers=VIEWER_HEADERS)
        px = ctx.settings.thumb_detail_px if size == "detail" else ctx.settings.thumb_grid_px
        key = thumb_key(row["content_hash"], px)
        if not ctx.derived.exists(key):
            raise HTTPException(status_code=404, headers=VIEWER_HEADERS)
        return Response(ctx.derived.read(key), media_type="image/jpeg", headers=VIEWER_HEADERS)

    @app.get("/s/{token}/timeline.json")
    def shared_timeline(request: Request, token: str, lang: str | None = None) -> JSONResponse:
        return JSONResponse(film(opened(request, token), lang).timeline,
                            headers=VIEWER_HEADERS)

    @app.get("/s/{token}/audio/{kind}")
    def shared_audio(request: Request, token: str, kind: str,
                     lang: str | None = None) -> Response:
        presentation = film(opened(request, token), lang)
        blob = {"music": presentation.music_key,
                "narration": presentation.narration_key}.get(kind)
        audio = context().audio
        if not blob or not audio.exists(blob):
            raise HTTPException(status_code=404, headers=VIEWER_HEADERS)
        return Response(audio.read(blob), media_type="audio/wav", headers=VIEWER_HEADERS)
