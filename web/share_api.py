"""The share link pages (design §3.2, §13, §13.1): the owner's `/shares` and the viewer's
`/s/{token}` grid, photo leaf, images and film.

Every viewer route first finds the active link of its token; an unknown, expired or
revoked token, and a photo outside the link, get the same plain 404. The viewer pages
link to nothing outside `/s/<token>` and `/static/`.
"""

import re
from collections.abc import Callable
from datetime import UTC, date, datetime

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.templating import Jinja2Templates

from albums.memory_store import group_id_for_album_key, tribute_person
from albums.registry import ORGANIZERS
from albums.share_links import (
    LinkOptions,
    ShareExpiryInPast,
    ShareLink,
    ShareTargetNotFound,
    active_link,
    create_album_link,
    create_memory_link,
    link_photo_ids,
    list_active_links,
    names_people,
    people_linked_to_film,
    people_linked_to_photos,
    revoke_link,
)
from feed.language import DISPLAY as FILM_LANGUAGE_DISPLAY
from feed.language import LANGUAGES as FILM_LANGUAGES
from feed.store import Presentation, read_presentation
from i18n import UserMessage, get_ui_language
from ingest.thumbs import thumb_key
from web.accounts_api import current_owner, working_for
from web.deps import AppContext

VIEWER_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "same-origin",
    "X-Robots-Tag": "noindex",
}
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
NOT_A_DATE = UserMessage("The expiry is not a date. Choose a day, or leave it empty.")
PAST_DATE = UserMessage("The expiry is in the past. Choose today or a later day.")
NO_ALBUM = UserMessage("This album does not exist any more. Reload the page.")
NO_LINK = UserMessage("This link does not exist any more.")
ALBUM_CHANGED = UserMessage(
    "This album changed since the page was loaded. Reload the page and share it again.")


def _expiry(text: str) -> date | None:
    """The posted expiry date, or None for none. Raises 400 for anything but YYYY-MM-DD."""
    if not text.strip():
        return None
    if ISO_DATE.fullmatch(text.strip()) is None:
        raise HTTPException(status_code=400, detail=NOT_A_DATE)
    try:
        return date.fromisoformat(text.strip())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=NOT_A_DATE) from error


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


def register(
    app: FastAPI,
    context: Callable[[], AppContext],
    templates: Jinja2Templates,
) -> None:
    app.state.clock = lambda: datetime.now(tz=UTC)

    def now() -> datetime:
        return app.state.clock()

    def link_url(request: Request, link: ShareLink) -> str:
        return f"{str(request.base_url).rstrip('/')}/s/{link.token}"

    def rows(request: Request) -> list[dict]:
        ctx = context()
        return [
            {"link": link, "url": link_url(request, link)}
            for link in list_active_links(ctx.conn, current_owner(), now())
        ]

    @app.post("/shares", response_class=HTMLResponse)
    def create_share(
        request: Request,
        by: str = Form(...),
        key: str = Form(...),
        grain: str = Form(""),
        fingerprint: str = Form(""),
        expires_on: str = Form(""),
        show_names: str = Form(""),
    ) -> HTMLResponse:
        """Link the album of `key` under `by`/`grain`. The card also sends the `fingerprint`
        of the album it showed; when the album the key names now differs (the list moved:
        an upload, a rebuild, a retelling), the answer is 409 and nothing is written."""
        ctx = context()
        owner_id = current_owner()
        options = LinkOptions(expires_on=_expiry(expires_on), show_names=show_names == "1")
        organizer = ORGANIZERS.get(by)
        if organizer is None:
            raise HTTPException(status_code=404, detail=NO_ALBUM)
        albums = organizer.organize(ctx.conn, owner_id, grain or None,
                                    language=get_ui_language(ctx.conn, owner_id))
        album = next((found for found in albums if found.key == key), None)
        if album is None:
            raise HTTPException(status_code=404, detail=NO_ALBUM)
        if fingerprint and fingerprint != album.fingerprint:
            raise HTTPException(status_code=409, detail=ALBUM_CHANGED)
        try:
            if album.meta.get("kind") == "memory":
                group_id = group_id_for_album_key(ctx.conn, owner_id, key)
                if group_id is None:
                    raise HTTPException(status_code=404, detail=NO_ALBUM)
                link = create_memory_link(ctx.conn, owner_id, group_id, options, now())
            else:
                link = create_album_link(ctx.conn, owner_id, album, options, now())
        except ShareExpiryInPast as error:
            raise HTTPException(status_code=400, detail=PAST_DATE) from error
        except ShareTargetNotFound as error:
            raise HTTPException(status_code=404, detail=NO_ALBUM) from error
        return templates.TemplateResponse(
            request, "_share_created.html",
            {"url": link_url(request, link), "title": link.title},
        )

    @app.get("/shares", response_class=HTMLResponse)
    def shares(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "shares.html", {"rows": rows(request)})

    @app.post("/shares/{link_id}/revoke", response_class=HTMLResponse)
    def revoke_share(request: Request, link_id: int) -> HTMLResponse:
        ctx = context()
        if not revoke_link(ctx.conn, current_owner(), link_id):
            raise HTTPException(status_code=404, detail=NO_LINK)
        return templates.TemplateResponse(request, "_share_rows.html", {"rows": rows(request)})

    def viewing(token: str) -> ShareLink:
        link = active_link(context().conn, token, now())
        if link is None:
            raise HTTPException(status_code=404, headers=VIEWER_HEADERS)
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

    def page(request: Request, link: ShareLink, name: str, values: dict) -> HTMLResponse:
        with working_for(link.owner_id):
            response = templates.TemplateResponse(request, name, values)
        response.headers.update(VIEWER_HEADERS)
        return response

    @app.get("/s/{token}", response_class=HTMLResponse)
    def shared(request: Request, token: str, lang: str | None = None) -> HTMLResponse:
        link = viewing(token)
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

    @app.get("/s/{token}/photo/{photo_id}", response_class=HTMLResponse)
    def shared_photo(request: Request, token: str, photo_id: int) -> HTMLResponse:
        link = viewing(token)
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
    def shared_image(token: str, photo_id: int, size: str = "grid") -> Response:
        link = viewing(token)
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
    def shared_timeline(token: str, lang: str | None = None) -> JSONResponse:
        return JSONResponse(film(viewing(token), lang).timeline, headers=VIEWER_HEADERS)

    @app.get("/s/{token}/audio/{kind}")
    def shared_audio(token: str, kind: str, lang: str | None = None) -> Response:
        presentation = film(viewing(token), lang)
        blob = {"music": presentation.music_key,
                "narration": presentation.narration_key}.get(kind)
        audio = context().audio
        if not blob or not audio.exists(blob):
            raise HTTPException(status_code=404, headers=VIEWER_HEADERS)
        return Response(audio.read(blob), media_type="audio/wav", headers=VIEWER_HEADERS)
