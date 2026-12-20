from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from web.deps import AppContext


def register(
    app: FastAPI,
    context: Callable[[], AppContext],
    templates: Jinja2Templates,
) -> None:
    @app.get("/map", response_class=HTMLResponse)
    def map_page(request: Request) -> HTMLResponse:
        return HTMLResponse("")

    @app.get("/api/map/clusters")
    def map_clusters(zoom: int = 0, offset: int = 0, limit: int = 500) -> JSONResponse:
        return JSONResponse({"items": [], "excluded_count": 0, "next_offset": None})

    @app.get("/api/map/photos")
    def map_photos(cell: str, offset: int = 0, limit: int = 100) -> JSONResponse:
        return JSONResponse({"photo_ids": [], "next_offset": None})
