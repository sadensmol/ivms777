"""The player app (design §11.4): its own process that plays one shared film from a
signed link. It reads the database read-only, writes nothing and loads no model."""

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, Response

from config import Settings


def create_player(settings: Settings) -> FastAPI:
    app = FastAPI(title="ivms777 player")

    @app.get("/s/{token}", response_class=HTMLResponse)
    def page(token: str) -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/s/{token}/unlock", response_class=HTMLResponse)
    def unlock(token: str) -> HTMLResponse:
        return HTMLResponse("")

    @app.get("/s/{token}/timeline.json")
    def timeline(token: str) -> JSONResponse:
        return JSONResponse({})

    @app.get("/s/{token}/audio/{kind}")
    def audio(token: str, kind: str) -> Response:
        return Response(b"")

    @app.get("/s/{token}/photo/{photo_id}")
    def photo(token: str, photo_id: int) -> Response:
        return Response(b"")

    return app


def app_factory() -> FastAPI:
    from config import get_settings

    return create_player(get_settings())
