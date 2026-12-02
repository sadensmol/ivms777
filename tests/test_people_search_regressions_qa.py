"""TECH-63 QA regressions: the clauses of AC1, AC5 and AC7 the red-proof tests do not pin."""

import pytest
from fastapi.testclient import TestClient

from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.test_people_search_qa import (
    FACE_VECTOR,
    FOREIGN_OWNER,
    _library,
    _person_rows,
    _query,
    _redirect,
    _sidebar,
    _tiles,
)
from web.app import create_app


@pytest.fixture
def lib(settings, monkeypatch):
    yield from _library(settings, monkeypatch)


def test_person_filter_combines_with_a_tag_filter(lib):
    body = lib.client.get(f"/library?person={lib.anna}&t_setting=beach").text

    assert _tiles(body) == [5, 1]


def test_person_filter_combines_with_a_date_range(lib):
    body = lib.client.get(
        f"/library?person={lib.anna}&date_from=2025-02-01&date_to=2025-04-30").text

    assert _tiles(body) == [3]


def test_a_search_that_names_no_person_redirects_through_the_planner_as_before(lib):
    location = _redirect(lib, "dogs")

    assert "person" not in _query(location)
    assert _query(location)["q"] == ["beach"]
    assert _query(location)["planned"] == ["1"]
    assert len(lib.planner.calls) == 1
    assert [m["content"] for m in lib.planner.calls[0][1] if m["role"] == "user"] == ["dogs"]


def test_the_people_group_is_absent_when_no_person_of_the_owner_is_in_a_photo(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    conn = app.state.context.conn
    add_photo(conn, photo_id=1, content_hash="h1", thumb_key="1.jpg")
    add_photo(conn, photo_id=2, owner_id=FOREIGN_OWNER, content_hash="h2", thumb_key="2.jpg")
    add_face_group(conn, person_id=add_person(conn, name="Carl"))
    add_face(conn, photo_id=1, group_id=add_face_group(conn), vector=FACE_VECTOR)
    foreign_group = add_face_group(
        conn, owner_id=FOREIGN_OWNER, person_id=add_person(conn, owner_id=FOREIGN_OWNER,
                                                           name="Dana"))
    add_face(conn, photo_id=2, group_id=foreign_group, vector=FACE_VECTOR)

    with TestClient(app) as client:
        body = client.get("/library").text

    assert _tiles(body) == [1]
    assert _person_rows(body) == []
    assert 'name="person"' not in _sidebar(body)
    assert "<h3>People</h3>" not in _sidebar(body)
