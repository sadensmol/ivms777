"""The Map view's restorable place (design §13, §13.1): camera, selected cluster, scroll.

It travels in the URL as `map_lat`, `map_lon`, `map_zoom`, `map_cell` and `map_scroll`.
A valid value keeps its text, so a round trip returns the same URL. A camera value that
is missing or out of range becomes the world view; a bad cell or scroll is dropped.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from web.map_data import MAX_ZOOM, MIN_ZOOM, InvalidCell, MapCell

WORLD_LAT = "0"
WORLD_LON = "0"
WORLD_ZOOM = "0"


def _number_within(raw: str | None, low: float, high: float) -> str | None:
    if raw is None or raw != raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return raw if math.isfinite(value) and low <= value <= high else None


def _cell(raw: str | None) -> str | None:
    if raw is None:
        return None
    try:
        return MapCell.parse(raw).key
    except InvalidCell:
        return None


def _scroll(raw: str | None) -> str | None:
    return raw if raw is not None and raw.isascii() and raw.isdigit() else None


@dataclass(frozen=True, slots=True, kw_only=True)
class MapState:
    lat: str
    lon: str
    zoom: str
    cell: str | None
    scroll: str | None

    @classmethod
    def parse(cls, params: Mapping[str, str]) -> "MapState":
        return cls(
            lat=_number_within(params.get("map_lat"), -90, 90) or WORLD_LAT,
            lon=_number_within(params.get("map_lon"), -180, 180) or WORLD_LON,
            zoom=_number_within(params.get("map_zoom"), MIN_ZOOM, MAX_ZOOM) or WORLD_ZOOM,
            cell=_cell(params.get("map_cell")),
            scroll=_scroll(params.get("map_scroll")),
        )

    def as_dict(self) -> dict[str, str]:
        state = {"map_lat": self.lat, "map_lon": self.lon, "map_zoom": self.zoom}
        if self.cell is not None:
            state["map_cell"] = self.cell
        if self.scroll is not None:
            state["map_scroll"] = self.scroll
        return state
