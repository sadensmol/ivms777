"""The share link pages (design §3.2, §13, §13.1): the owner's `/shares` and the viewer's
`/s/{token}` grid, photo leaf, images and film."""

from collections.abc import Callable
from datetime import UTC, datetime

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.templating import Jinja2Templates

from web.deps import AppContext


def register(
    app: FastAPI,
    context: Callable[[], AppContext],
    templates: Jinja2Templates,
) -> None:
    app.state.clock = lambda: datetime.now(tz=UTC)

    @app.post("/shares", response_class=HTMLResponse)
    def create_share(
        request: Request,
        by: str = Form(...),
        key: str = Form(...),
        grain: str = Form(""),
        expires_on: str = Form(""),
        show_names: str = Form(""),
    ) -> HTMLResponse:
        return HTMLResponse("")

    @app.get("/shares", response_class=HTMLResponse)
    def shares(request: Request) -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/shares/{link_id}/revoke", response_class=HTMLResponse)
    def revoke_share(request: Request, link_id: int) -> HTMLResponse:
        return HTMLResponse("")

    @app.get("/s/{token}", response_class=HTMLResponse)
    def shared(request: Request, token: str, lang: str | None = None) -> HTMLResponse:
        return HTMLResponse("")

    @app.get("/s/{token}/photo/{photo_id}", response_class=HTMLResponse)
    def shared_photo(request: Request, token: str, photo_id: int) -> HTMLResponse:
        return HTMLResponse("")

    @app.get("/s/{token}/img/{photo_id}")
    def shared_image(token: str, photo_id: int, size: str = "grid") -> Response:
        return Response(b"")

    @app.get("/s/{token}/timeline.json")
    def shared_timeline(token: str, lang: str | None = None) -> JSONResponse:
        return JSONResponse({})

    @app.get("/s/{token}/audio/{kind}")
    def shared_audio(token: str, kind: str, lang: str | None = None) -> Response:
        return Response(b"")
