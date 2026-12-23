"""The photo map's data (design §13): the owner's GPS photos grouped into map cells.

A cell is a 64-pixel square of a 512 × 2^zoom pixel Web Mercator world, keyed
`zoom:x:y`. The same projection groups the markers, resolves a selected cluster's photos
and pages a photo leaf opened from it, so all three agree on every member. Nothing is
stored: each answer is computed from the owner's photo rows.
"""

import math
import sqlite3
from dataclasses import dataclass

MIN_ZOOM = 0
MAX_ZOOM = 20
CELLS_AT_ZOOM_ZERO = 8
MAX_MERCATOR_LAT = 85.0511287798066


class InvalidCell(ValueError):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class MapCell:
    zoom: int
    x: int
    y: int

    @classmethod
    def parse(cls, raw: str) -> "MapCell":
        parts = raw.split(":")
        if len(parts) != 3 or not all(part.isascii() and part.isdigit() for part in parts):
            raise InvalidCell(raw)
        zoom, x, y = (int(part) for part in parts)
        if not MIN_ZOOM <= zoom <= MAX_ZOOM:
            raise InvalidCell(raw)
        extent = cells_across(zoom)
        if x >= extent or y >= extent:
            raise InvalidCell(raw)
        return cls(zoom=zoom, x=x, y=y)

    @property
    def key(self) -> str:
        return f"{self.zoom}:{self.x}:{self.y}"


@dataclass(frozen=True, slots=True, kw_only=True)
class Cluster:
    cell: MapCell
    lat: float
    lon: float
    count: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _Point:
    photo_id: int
    x: float
    y: float


def cells_across(zoom: int) -> int:
    return CELLS_AT_ZOOM_ZERO << zoom


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def usable_position(lat: object, lon: object) -> tuple[float, float] | None:
    """Both coordinates finite numbers inside the globe, else None. Zero is a position."""
    latitude, longitude = _finite(lat), _finite(lon)
    if latitude is None or longitude is None:
        return None
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return None
    return latitude, longitude


def _project(lat: float, lon: float) -> tuple[float, float]:
    """The position as a fraction of the Web Mercator world, both in [0, 1]."""
    if lon == 180:
        lon = -180.0
    clamped = math.radians(max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, lat)))
    x = (lon + 180) / 360
    y = (1 - math.asinh(math.tan(clamped)) / math.pi) / 2
    return x, min(1.0, max(0.0, y))


def _unproject(x: float, y: float) -> tuple[float, float]:
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y))))
    lat = max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, lat))
    return lat, x * 360 - 180


def _cell_of(point: _Point, zoom: int) -> MapCell:
    extent = cells_across(zoom)
    return MapCell(
        zoom=zoom,
        x=min(extent - 1, int(point.x * extent)),
        y=min(extent - 1, int(point.y * extent)),
    )


def _owner_points(conn: sqlite3.Connection, owner_id: int) -> tuple[list[_Point], int]:
    """Every photo of the owner with a usable position, newest capture first, and the
    number of the owner's photos without one."""
    points: list[_Point] = []
    excluded = 0
    for row in conn.execute(
        "SELECT id, gps_lat, gps_lon FROM photos WHERE owner_id = ?"
        " ORDER BY COALESCE(shot_at, created_at) DESC, id DESC",
        (owner_id,),
    ):
        position = usable_position(row["gps_lat"], row["gps_lon"])
        if position is None:
            excluded += 1
            continue
        x, y = _project(*position)
        points.append(_Point(photo_id=row["id"], x=x, y=y))
    return points, excluded


def clusters(conn: sqlite3.Connection, owner_id: int, zoom: int) -> tuple[list[Cluster], int]:
    """The owner's clusters at `zoom`, by cell column then row, and the number of the
    owner's photos left off the map."""
    points, excluded = _owner_points(conn, owner_id)
    groups: dict[MapCell, list[_Point]] = {}
    for point in points:
        groups.setdefault(_cell_of(point, zoom), []).append(point)
    result = []
    for cell in sorted(groups, key=lambda found: (found.x, found.y)):
        members = groups[cell]
        lat, lon = _unproject(
            sum(member.x for member in members) / len(members),
            sum(member.y for member in members) / len(members),
        )
        result.append(Cluster(cell=cell, lat=lat, lon=lon, count=len(members)))
    return result, excluded


def cell_photo_ids(conn: sqlite3.Connection, owner_id: int, cell: MapCell) -> list[int]:
    """The owner's photos in `cell`, newest capture first."""
    points, _ = _owner_points(conn, owner_id)
    return [point.photo_id for point in points if _cell_of(point, cell.zoom) == cell]
