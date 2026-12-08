"""The Share panel of a ready film (design §11.4): create a link, list the film's active
links, revoke one, and find the player's public address."""

import logging
from collections.abc import Callable
from datetime import UTC, datetime

import httpx
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from albums.memory_store import group_id_for_album_key
from config import Settings
from feed.language import LANGUAGES, get_language
from feed.shares import (
    DEFAULT_SHARE_DAYS,
    SHARE_DAYS,
    ShareRefused,
    active_share,
    active_shares,
    create_share,
    revoke_share,
    share_secret,
    share_token,
)
from i18n import get_ui_language
from web.accounts_api import current_owner
from web.deps import AppContext

logger = logging.getLogger(__name__)

_METRICS_TIMEOUT_S = 1.0


def player_public_url(settings: Settings) -> str | None:
    """The address a link starts with: the configured one, else the quick tunnel's host
    that cloudflared's metrics name, else None (the player is not reachable)."""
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


def _days(posted: str | None) -> int:
    """The posted expiry in days; no choice is the default."""
    if not posted:
        return DEFAULT_SHARE_DAYS
    try:
        return int(posted)
    except ValueError as error:
        raise ShareRefused("A link lasts 1, 7 or 30 days.") from error


def register(
    app: FastAPI, context: Callable[[], AppContext], templates: Jinja2Templates
) -> None:
    def _language(lang: str | None) -> str:
        if lang in LANGUAGES:
            return lang
        return get_language(context().conn, current_owner())

    def _memory_group(key: str) -> int:
        group_id = group_id_for_album_key(context().conn, current_owner(), key)
        if group_id is None:
            raise HTTPException(status_code=404)
        return group_id

    def _panel(request: Request, key: str, group_id: int, language: str,
               refusal: str | None = None) -> HTMLResponse:
        ctx = context()
        base = player_public_url(ctx.settings)
        shares = []
        if base is not None:
            found = active_shares(ctx.conn, current_owner(), group_id, language)
            secret = share_secret(ctx.settings, create=True) if found else None
            shares = [(share, f"{base}/s/{share_token(share, secret)}")
                      for share in found if secret is not None]
        return templates.TemplateResponse(request, "_share_panel.html", {
            "key": key, "language": language, "base": base,
            "quick": base is not None and not ctx.settings.player_public_url,
            "shares": shares, "refusal": refusal,
            "share_days": SHARE_DAYS, "default_days": DEFAULT_SHARE_DAYS,
        })

    @app.get("/feed/{key}/share", response_class=HTMLResponse)
    def share_panel(request: Request, key: str, lang: str | None = None) -> HTMLResponse:
        return _panel(request, key, _memory_group(key), _language(lang))

    @app.post("/feed/{key}/share", response_class=HTMLResponse)
    def share_create(
        request: Request, key: str, lang: str | None = None,
        form_lang: str | None = Form(None, alias="lang"),
        days: str | None = Form(None), login: str | None = Form(None),
        password: str | None = Form(None),
    ) -> HTMLResponse:
        ctx = context()
        group_id = _memory_group(key)
        language = _language(lang or form_lang)
        if player_public_url(ctx.settings) is None:
            return _panel(request, key, group_id, language)
        try:
            create_share(ctx.conn, current_owner(), group_id, language, days=_days(days),
                         login=login or None, password=password or None)
        except ShareRefused as refusal:
            return _panel(request, key, group_id, language,
                          refusal.translated(get_ui_language(ctx.conn, current_owner())))
        logger.info("film share created: owner %s memory %s language %s",
                    current_owner(), group_id, language)
        return _panel(request, key, group_id, language)

    @app.post("/feed/{key}/share/{share_id}/revoke", response_class=HTMLResponse)
    def share_revoke(request: Request, key: str, share_id: str) -> HTMLResponse:
        ctx = context()
        group_id = _memory_group(key)
        share = active_share(ctx.conn, share_id, datetime.now(UTC))
        if (share is None or share.group_id != group_id or share.owner_id != current_owner()
                or not revoke_share(ctx.conn, current_owner(), share_id)):
            raise HTTPException(status_code=404)
        logger.info("film share revoked: owner %s memory %s share %s",
                    current_owner(), group_id, share_id)
        return _panel(request, key, group_id, share.language)
