"""The owner's share link pages (design §3.2, §11.4, §13): create a link from an Organize
card, list and revoke them on `/shares`, and the address each link is copied with. The
viewer's `/s/{token}` pages are `web/share_viewer.py`, which the player serves too.
"""

import logging
import re
from collections.abc import Callable
from datetime import UTC, date, datetime

import httpx
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from albums.memory_store import group_id_for_album_key
from albums.registry import ORGANIZERS
from albums.share_links import (
    LinkOptions,
    ShareExpiryInPast,
    ShareLink,
    ShareRefused,
    ShareTargetNotFound,
    active_link,
    create_album_link,
    create_memory_link,
    link_jwt,
    list_active_links,
    revoke_link,
    share_secret,
)
from config import Settings
from i18n import UserMessage, get_ui_language
from web.accounts_api import current_owner
from web.deps import AppContext
from web.share_viewer import register_viewer

logger = logging.getLogger(__name__)

ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
NOT_A_DATE = UserMessage("The expiry is not a date. Choose a day, or leave it empty.")
PAST_DATE = UserMessage("The expiry is in the past. Choose today or a later day.")
NO_ALBUM = UserMessage("This album does not exist any more. Reload the page.")
NO_LINK = UserMessage("This link does not exist any more.")
ALBUM_CHANGED = UserMessage(
    "This album changed since the page was loaded. Reload the page and share it again.")
_METRICS_TIMEOUT_S = 1.0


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


def player_public_url(settings: Settings) -> str | None:
    """The player's public address (design §11.4): the configured one, else the quick
    tunnel's host that cloudflared's metrics name, else None (the player is not
    reachable from the internet)."""
    if settings.player_public_url:
        return settings.player_public_url.rstrip("/")
    if not settings.tunnel_metrics_url:
        return None
    url = f"{settings.tunnel_metrics_url.rstrip('/')}/quicktunnel"
    try:
        answer = httpx.get(url, timeout=_METRICS_TIMEOUT_S)
        answer.raise_for_status()
        hostname = answer.json().get("hostname")
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        logger.info("no quick tunnel address at %s: %s", url, error)
        return None
    return f"https://{hostname}" if isinstance(hostname, str) and hostname else None


def register(
    app: FastAPI,
    context: Callable[[], AppContext],
    templates: Jinja2Templates,
) -> None:
    app.state.clock = lambda: datetime.now(tz=UTC)

    def now() -> datetime:
        return app.state.clock()

    def link_url(request: Request, link: ShareLink, public: str | None) -> str:
        """The address a link is copied with: the player's, named by the link's JWT, while
        the player is reachable from the internet (§11.4); else this app's own, named by
        the stored token."""
        if public is not None:
            secret = share_secret(context().settings, create=True)
            if secret is not None:
                return f"{public}/s/{link_jwt(link, secret)}"
        return f"{str(request.base_url).rstrip('/')}/s/{link.token}"

    def rows(request: Request) -> list[dict]:
        ctx = context()
        public = player_public_url(ctx.settings)
        return [
            {"link": link, "url": link_url(request, link, public)}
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
        login: str = Form(""),
        password: str = Form(""),
    ) -> HTMLResponse:
        """Link the album of `key` under `by`/`grain`. The card also sends the `fingerprint`
        of the album it showed; when the album the key names now differs (the list moved:
        an upload, a rebuild, a retelling), the answer is 409 and nothing is written."""
        ctx = context()
        owner_id = current_owner()
        options = LinkOptions(expires_on=_expiry(expires_on), show_names=show_names == "1",
                              login=login.strip() or None, password=password or None)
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
        except ShareRefused as error:
            raise HTTPException(status_code=400, detail=error) from error
        except ShareTargetNotFound as error:
            raise HTTPException(status_code=404, detail=NO_ALBUM) from error
        return templates.TemplateResponse(
            request, "_share_created.html",
            {"url": link_url(request, link, player_public_url(ctx.settings)),
             "title": link.title},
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

    register_viewer(app, context, templates, lambda token, at: active_link(
        context().conn, token, at), writes_secret=True)
