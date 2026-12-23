"""The Map destination (design §13): the page and its two private JSON collections.

Every answer reads the signed-in owner's photos only; no request names an owner.
"""

from collections.abc import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from i18n import UserMessage
from web.accounts_api import current_owner
from web.deps import AppContext
from web.map_data import (
    MAX_ZOOM,
    MIN_ZOOM,
    InvalidCell,
    MapCell,
    cell_photo_ids,
    clusters,
)
from web.map_state import MapState

MAX_PAGE = 500
PRIVATE = {"Cache-Control": "no-store"}


def _refuse(message: UserMessage) -> HTTPException:
    return HTTPException(status_code=422, detail=message)


def _page_window(offset: int, limit: int) -> None:
    if offset < 0:
        raise _refuse(UserMessage("Choose a page offset of 0 or more."))
    if not 1 <= limit <= MAX_PAGE:
        raise _refuse(UserMessage("Choose a page size from 1 to 500."))


def _next_offset(offset: int, limit: int, total: int) -> int | None:
    return offset + limit if offset + limit < total else None


def register(
    app: FastAPI,
    context: Callable[[], AppContext],
    templates: Jinja2Templates,
) -> None:
    @app.get("/map", response_class=HTMLResponse)
    def map_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "map.html",
            {"map_state": MapState.parse(dict(request.query_params)).as_dict()},
        )

    @app.get("/api/map/clusters")
    def map_clusters(zoom: int = 0, offset: int = 0, limit: int = 500) -> JSONResponse:
        if not MIN_ZOOM <= zoom <= MAX_ZOOM:
            raise _refuse(UserMessage("Choose a map zoom from 0 to 20."))
        _page_window(offset, limit)
        found, excluded = clusters(context().conn, current_owner(), zoom)
        return JSONResponse(
            {
                "items": [
                    {
                        "cell": cluster.cell.key,
                        "lat": cluster.lat,
                        "lon": cluster.lon,
                        "count": cluster.count,
                    }
                    for cluster in found[offset : offset + limit]
                ],
                "excluded_count": excluded,
                "next_offset": _next_offset(offset, limit, len(found)),
            },
            headers=PRIVATE,
        )

    @app.get("/api/map/photos")
    def map_photos(cell: str, offset: int = 0, limit: int = 100) -> JSONResponse:
        try:
            selected = MapCell.parse(cell)
        except InvalidCell as err:
            raise _refuse(UserMessage("This map cell does not exist.")) from err
        _page_window(offset, limit)
        ids = cell_photo_ids(context().conn, current_owner(), selected)
        return JSONResponse(
            {
                "photo_ids": ids[offset : offset + limit],
                "next_offset": _next_offset(offset, limit, len(ids)),
            },
            headers=PRIVATE,
        )
