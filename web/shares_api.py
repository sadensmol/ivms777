"""The Share panel of a ready film (design §11.4): create a link, list the film's active
links, revoke one, and find the player's public address."""

from collections.abc import Callable

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from config import Settings
from web.deps import AppContext


def player_public_url(settings: Settings) -> str | None:
    return None


def register(
    app: FastAPI, context: Callable[[], AppContext], templates: Jinja2Templates
) -> None:
    @app.get("/feed/{key}/share", response_class=HTMLResponse)
    def share_panel(key: str, lang: str | None = None) -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/feed/{key}/share", response_class=HTMLResponse)
    def share_create(key: str) -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/feed/{key}/share/{share_id}/revoke", response_class=HTMLResponse)
    def share_revoke(key: str, share_id: str) -> HTMLResponse:
        return HTMLResponse("")
