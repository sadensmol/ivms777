import math

import pytest
from fastapi.testclient import TestClient

from config import Profile, Settings
from tests.factories import NOW, add_photo
from web.app import create_app

CELL = "0:4:3"
PASSWORD = "map-test-password"


@pytest.fixture
def map_client(settings: Settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as client:
        yield client


@pytest.mark.parametrize("profile", ["mac", "jetson", "cloud"])
def test_map_counts_pending_duplicate_and_stack_members_once(
    settings: Settings, profile: Profile
) -> None:
    settings.profile = profile
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    add_photo(
        conn,
        photo_id=1,
        content_hash="main",
        gps_lat=10,
        gps_lon=10,
        thumb_key="1.jpg",
        sources=("Pictures/a.jpg", "Pictures/copy.jpg"),
    )
    add_photo(
        conn,
        photo_id=2,
        content_hash="duplicate",
        duplicate_of=1,
        gps_lat=10,
        gps_lon=10,
        thumb_key="2.jpg",
    )
    add_photo(conn, photo_id=3, content_hash="pending", gps_lat=10, gps_lon=10)
    add_photo(conn, photo_id=4, content_hash="other-cell", gps_lat=10, gps_lon=100)
    stack_id = conn.execute(
        "INSERT INTO stacks(owner_id, cover_photo_id, created_at) VALUES (?, ?, ?)",
        (1, 1, NOW),
    ).lastrowid
    conn.executemany(
        "INSERT INTO stack_photos(stack_id, photo_id) VALUES (?, ?)",
        [(stack_id, 1), (stack_id, 3)],
    )

    with TestClient(app) as client:
        response = client.get("/api/map/clusters", params={"zoom": 0})

    assert response.status_code == 200
    result = response.json()
    assert [(item["cell"], item["count"]) for item in result["items"]] == [
        (CELL, 3),
        ("0:6:3", 1),
    ]
    assert result["items"][0]["lat"] == pytest.approx(10)
    assert result["items"][0]["lon"] == pytest.approx(10)
    assert result["excluded_count"] == 0
    assert result["next_offset"] is None
    assert "no-store" in response.headers.get("cache-control", "")


@pytest.mark.parametrize(
    ("zoom", "expected"),
    [
        pytest.param(
            0,
            {"0:0:4": 2, "0:3:4": 1, "0:4:4": 2, "0:5:0": 1, "0:5:7": 1},
            id="world",
        ),
        pytest.param(
            1,
            {"1:0:8": 2, "1:7:8": 1, "1:8:8": 1, "1:9:8": 1, "1:10:0": 1, "1:10:15": 1},
            id="zoomed",
        ),
    ],
)
def test_map_preserves_zero_poles_dateline_and_exact_cell_boundaries(
    map_client: TestClient, zoom: int, expected: dict[str, int]
) -> None:
    conn = map_client.app.state.context.conn
    for photo_id, (lat, lon) in enumerate(
        [(0, 0), (0, -0.0001), (0, 180), (0, -180), (90, 45), (-90, 45), (0, 30)],
        start=1,
    ):
        add_photo(
            conn, photo_id=photo_id, content_hash=f"point-{photo_id}", gps_lat=lat, gps_lon=lon
        )

    response = map_client.get("/api/map/clusters", params={"zoom": zoom})

    assert response.status_code == 200
    items = response.json()["items"]
    assert {item["cell"]: item["count"] for item in items} == expected
    assert [item["cell"] for item in items] == sorted(
        expected, key=lambda cell: tuple(int(part) for part in cell.split(":"))
    )
    assert response.json()["excluded_count"] == 0
    for item in items:
        assert math.isfinite(item["lat"]) and -85.052 <= item["lat"] <= 85.052
        assert math.isfinite(item["lon"]) and -180 <= item["lon"] <= 180
        members = map_client.get("/api/map/photos", params={"cell": item["cell"]})
        assert members.status_code == 200
        assert len(members.json()["photo_ids"]) == item["count"]


@pytest.mark.parametrize(
    ("points", "excluded", "mapped"),
    [
        pytest.param([(10, 10), (None, None)], 1, 1, id="mixed"),
        pytest.param([], 0, 0, id="empty"),
        pytest.param(
            [
                (None, None),
                (12, None),
                (None, 12),
                (91, 12),
                (12, -181),
                ("broken", 12),
                (float("inf"), 12),
                (12, float("-inf")),
            ],
            8,
            0,
            id="unusable",
        ),
    ],
)
def test_map_reports_omitted_gps_for_mixed_empty_and_unusable_libraries(
    map_client: TestClient,
    points: list[tuple[object, object]],
    excluded: int,
    mapped: int,
) -> None:
    conn = map_client.app.state.context.conn
    for photo_id, (lat, lon) in enumerate(points, start=1):
        add_photo(conn, photo_id=photo_id, content_hash=f"gps-{photo_id}", gps_lat=lat, gps_lon=lon)

    response = map_client.get("/api/map/clusters")

    assert response.status_code == 200
    assert "no-store" in response.headers.get("cache-control", "")
    assert response.json()["excluded_count"] == excluded
    assert sum(item["count"] for item in response.json()["items"]) == mapped
    assert response.json()["next_offset"] is None


def test_map_pages_clusters_and_their_exact_capture_order(map_client: TestClient) -> None:
    conn = map_client.app.state.context.conn
    for photo_id in (1, 3):
        add_photo(
            conn,
            photo_id=photo_id,
            content_hash=f"tied-{photo_id}",
            gps_lat=10,
            gps_lon=10,
            shot_at="2025-01-01T00:00:00",
        )
    add_photo(
        conn,
        photo_id=5,
        content_hash="creation-fallback",
        gps_lat=10,
        gps_lon=10,
        created_at="2026-02-01T00:00:00",
    )
    add_photo(conn, photo_id=2, content_hash="outside", gps_lat=10, gps_lon=-10)

    first = map_client.get("/api/map/photos", params={"cell": CELL, "limit": 2})
    second = map_client.get("/api/map/photos", params={"cell": CELL, "limit": 2, "offset": 2})
    cluster_first = map_client.get("/api/map/clusters", params={"limit": 1})
    cluster_second = map_client.get("/api/map/clusters", params={"limit": 1, "offset": 1})

    assert first.status_code == second.status_code == 200
    assert first.json() == {"photo_ids": [5, 3], "next_offset": 2}
    assert second.json() == {"photo_ids": [1], "next_offset": None}
    assert cluster_first.status_code == cluster_second.status_code == 200
    assert [(item["cell"], item["count"]) for item in cluster_first.json()["items"]] == [
        ("0:3:3", 1)
    ]
    assert cluster_first.json()["next_offset"] == 1
    assert [(item["cell"], item["count"]) for item in cluster_second.json()["items"]] == [(CELL, 3)]
    assert cluster_second.json()["next_offset"] is None
    assert "no-store" in first.headers.get("cache-control", "")
    assert map_client.get("/api/map/photos", params={"cell": CELL, "offset": 3}).json() == {
        "photo_ids": [],
        "next_offset": None,
    }


@pytest.mark.parametrize(
    ("route", "params"),
    [
        pytest.param("/api/map/clusters", {"zoom": -1}, id="negative-zoom"),
        pytest.param("/api/map/clusters", {"zoom": 21}, id="large-zoom"),
        pytest.param("/api/map/clusters", {"offset": -1}, id="cluster-offset"),
        pytest.param("/api/map/clusters", {"limit": 0}, id="cluster-zero-limit"),
        pytest.param("/api/map/clusters", {"limit": 501}, id="cluster-large-limit"),
        pytest.param("/api/map/photos", {"cell": "broken"}, id="malformed-cell"),
        pytest.param("/api/map/photos", {"cell": "0:-1:4"}, id="negative-cell"),
        pytest.param("/api/map/photos", {"cell": "0:8:4"}, id="outside-cell"),
        pytest.param("/api/map/photos", {"cell": "21:0:0"}, id="large-cell-zoom"),
        pytest.param("/api/map/photos", {"cell": CELL, "offset": -1}, id="photo-offset"),
        pytest.param("/api/map/photos", {"cell": CELL, "limit": 0}, id="photo-zero-limit"),
        pytest.param("/api/map/photos", {"cell": CELL, "limit": 501}, id="photo-large-limit"),
    ],
)
def test_map_refuses_invalid_collection_inputs(
    map_client: TestClient, route: str, params: dict[str, str | int]
) -> None:
    response = map_client.get(route, params=params)

    assert response.status_code == 422
    assert isinstance(response.json().get("detail"), str)
    assert response.json()["detail"].strip()


def test_map_uses_the_session_owner_even_when_another_owner_is_requested(
    settings: Settings,
) -> None:
    settings.require_login = True
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    with TestClient(app) as alice, TestClient(app) as bob:
        for client, login in ((alice, "map_alice"), (bob, "map_bob")):
            assert (
                client.post(
                    "/signup", data={"login": login, "password": PASSWORD}, follow_redirects=False
                ).status_code
                == 303
            )
        conn = app.state.context.conn
        add_photo(conn, photo_id=1, owner_id=1, content_hash="alice", gps_lat=10, gps_lon=10)
        add_photo(
            conn, photo_id=2, owner_id=2, content_hash="bob-shared-cell", gps_lat=10, gps_lon=10
        )
        add_photo(
            conn, photo_id=3, owner_id=2, content_hash="bob-only-cell", gps_lat=10, gps_lon=100
        )
        add_photo(conn, photo_id=4, owner_id=2, content_hash="bob-missing")

        alice_clusters = alice.get("/api/map/clusters", params={"owner_id": 2})
        alice_members = alice.get("/api/map/photos", params={"cell": CELL, "owner_id": 2})
        bob_clusters = bob.get("/api/map/clusters")
        bob_members = bob.get("/api/map/photos", params={"cell": CELL})
        foreign_cell = alice.get("/api/map/photos", params={"cell": "0:6:3"})

    assert alice_clusters.status_code == alice_members.status_code == 200
    assert [(item["cell"], item["count"]) for item in alice_clusters.json()["items"]] == [(CELL, 1)]
    assert alice_clusters.json()["excluded_count"] == 0
    assert alice_members.json() == {"photo_ids": [1], "next_offset": None}
    assert bob_clusters.status_code == bob_members.status_code == 200
    assert [(item["cell"], item["count"]) for item in bob_clusters.json()["items"]] == [
        (CELL, 1),
        ("0:6:3", 1),
    ]
    assert bob_clusters.json()["excluded_count"] == 1
    assert bob_members.json() == {"photo_ids": [2], "next_offset": None}
    assert foreign_cell.status_code == 200
    assert foreign_cell.json() == {"photo_ids": [], "next_offset": None}


def test_map_refuses_a_cell_written_with_non_decimal_digits(settings: Settings) -> None:
    # str.isdigit() accepts "²" but int() refuses it: the cell lookups answered 500.
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    add_photo(app.state.context.conn, photo_id=1, content_hash="digits", gps_lat=10, gps_lon=10)
    with TestClient(app, raise_server_exceptions=False) as client:
        members = client.get("/api/map/photos", params={"cell": "0:²:3"})
        page = client.get("/map", params={"map_cell": "0:²:3"})
        leaf = client.get("/photo/1", params={"ctx": "map:0:²:3", "map_cell": "0:²:3"})

    assert members.status_code == 422
    assert isinstance(members.json().get("detail"), str)
    assert page.status_code == 200
    assert leaf.status_code == 200
    assert leaf.context["collection"]["title"] == "Library"
