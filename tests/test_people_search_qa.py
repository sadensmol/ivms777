"""TECH-63 QA: the library People filter, its chip, paging and the search-box name match
(AC1-AC7). Every photo of a person holds a face whose face group is attached to them."""

import html
import json
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from config import Settings
from embedding.fakes import FakeEmbedder
from embedding.store import write_vector
from inference.fakes import FakeInferenceClient
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.i18n_qa.support import store_language
from web.app import create_app

OWNER = 1
FOREIGN_OWNER = 2
FACE_VECTOR = (1.0, 0.0, 0.0, 0.0)
PLANNER_SPEC = json.dumps({"semantic": "beach"})
SEARCH_WORD = "sunset"


@dataclass(frozen=True, kw_only=True)
class Library:
    client: TestClient
    planner: FakeInferenceClient
    anna: int
    bob: int
    carl: int
    anna_maria: int
    foreign_anna: int
    foreign_dana: int


def _photo(conn, photo_id: int, shot_at: str, *, owner_id: int = OWNER, camera: str = "") -> None:
    add_photo(conn, photo_id=photo_id, owner_id=owner_id, content_hash=f"h{photo_id}",
              thumb_key=f"{photo_id}.jpg", shot_at=shot_at)
    if camera:
        conn.execute(
            "INSERT INTO photo_facets(photo_id, key, value_text) VALUES (?, 'camera_model', ?)",
            (photo_id, camera),
        )


def _faces(conn, group_id: int, photo_ids: list[int]) -> None:
    for photo_id in photo_ids:
        add_face(conn, photo_id=photo_id, group_id=group_id, vector=FACE_VECTOR)


def _beach(conn, photo_id: int) -> None:
    tag_id = conn.execute(
        "SELECT id FROM tags WHERE dimension = 'setting' AND label = 'beach'"
    ).fetchone()["id"]
    conn.execute(
        "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 0.9, 'siglip')",
        (photo_id, tag_id),
    )


def _seed(conn) -> dict[str, int]:
    """Owner 1: Anna in 1, 3 (twice), 5; Bob in 2, 5; photo 4 has no face; photo 6 has an
    unnamed face. Carl and Anna Maria are in no photo. Owner 2 has its own Anna and Dana,
    created first so their ids are lower than the owner's."""
    foreign_anna = add_person(conn, owner_id=FOREIGN_OWNER, name="Anna")
    anna = add_person(conn, name="Anna")
    bob = add_person(conn, name="Bob")
    carl = add_person(conn, name="Carl")
    anna_maria = add_person(conn, name="Anna Maria")
    foreign_dana = add_person(conn, owner_id=FOREIGN_OWNER, name="Dana")

    _photo(conn, 1, "2025-01-10T10:00:00", camera="X-T5")
    _photo(conn, 2, "2025-02-10T10:00:00", camera="X-T5")
    _photo(conn, 3, "2025-03-10T10:00:00", camera="X-T5")
    _photo(conn, 4, "2025-04-10T10:00:00", camera="Canon")
    _photo(conn, 5, "2025-05-10T10:00:00", camera="iPhone")
    _photo(conn, 6, "2025-06-10T10:00:00")
    _photo(conn, 10, "2025-07-10T10:00:00", owner_id=FOREIGN_OWNER)

    _faces(conn, add_face_group(conn, person_id=anna), [1, 3, 5])
    _faces(conn, add_face_group(conn, person_id=anna), [3])
    _faces(conn, add_face_group(conn, person_id=bob), [2, 5])
    add_face_group(conn, person_id=carl)
    _faces(conn, add_face_group(conn), [6])
    foreign_group = add_face_group(conn, owner_id=FOREIGN_OWNER, person_id=foreign_dana)
    _faces(conn, foreign_group, [10])
    _faces(conn, add_face_group(conn, owner_id=FOREIGN_OWNER, person_id=foreign_anna), [10])

    for photo_id in (1, 2, 5):
        _beach(conn, photo_id)
    for photo_id in (1, 2, 4):
        write_vector(conn, photo_id, FakeEmbedder().embed_texts([SEARCH_WORD])[0])
    return {"anna": anna, "bob": bob, "carl": carl, "anna_maria": anna_maria,
            "foreign_anna": foreign_anna, "foreign_dana": foreign_dana}


def _library(settings, monkeypatch):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    planner = FakeInferenceClient(responses=[PLANNER_SPEC] * 4)
    monkeypatch.setattr(Settings, "build_inference_client", lambda self: (planner, "fake"))
    app = create_app(settings)
    ids = _seed(app.state.context.conn)
    with TestClient(app) as client:
        yield Library(client=client, planner=planner, **ids)


@pytest.fixture
def lib(settings, monkeypatch):
    yield from _library(settings, monkeypatch)


@pytest.fixture
def paged_lib(settings, monkeypatch):
    settings.page_size = 2
    yield from _library(settings, monkeypatch)


def _tiles(body: str) -> list[int]:
    return [int(pid) for pid in re.findall(r'class="tile" href="/photo/(\d+)\?', body)]


def _sidebar(body: str) -> str:
    start = body.index('<aside class="sidebar">')
    return body[start:body.index("</aside>", start)]


def _visible(fragment: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", fragment).split())


def _person_rows(body: str) -> list[tuple[int, str]]:
    """(person id, visible row text) of each People checkbox row, in page order."""
    rows = []
    for row in re.findall(r"<label\b[^>]*>.*?</label>", _sidebar(body), re.DOTALL):
        found = re.search(r'<input\b[^>]*name="person"[^>]*value="(\d+)"', row) or re.search(
            r'<input\b[^>]*value="(\d+)"[^>]*name="person"', row)
        if found:
            rows.append((int(found.group(1)), _visible(row)))
    return rows


def _chips(body: str) -> list[tuple[str, str]]:
    """(label, remove href) of each filter chip."""
    return [(html.unescape(label).strip(), html.unescape(href)) for label, href in re.findall(
        r'<span class="chip">(.*?)<a class="chip-x" href="([^"]*)"', body, re.DOTALL)]


def _query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query)


def _person_ids(url: str) -> set[int]:
    return {int(value) for raw in _query(url).get("person", []) for value in raw.split(",")
            if value}


def _href(body: str, css_class: str) -> str:
    found = re.search(rf'class="{css_class}" href="([^"]*)"', body)
    assert found is not None, f"no {css_class} link"
    return html.unescape(found.group(1))


def _redirect(lib: Library, query: str) -> str:
    response = lib.client.get("/library", params={"q": query}, follow_redirects=False)
    assert response.status_code == 303, response.status_code
    return response.headers["location"]


def test_sidebar_lists_the_owners_people_in_photos_most_photos_first(lib):
    rows = _person_rows(lib.client.get("/library").text)

    assert [person_id for person_id, _ in rows] == [lib.anna, lib.bob]
    assert re.findall(r"\d+", rows[0][1]) == ["3"] and "Anna" in rows[0][1]
    assert re.findall(r"\d+", rows[1][1]) == ["2"] and "Bob" in rows[1][1]


def test_person_filter_lists_exactly_the_persons_photos_once_each(lib):
    assert _tiles(lib.client.get(f"/library?person={lib.anna}").text) == [5, 3, 1]


def test_two_people_list_only_photos_holding_both(lib):
    joined = lib.client.get(f"/library?person={lib.anna},{lib.bob}").text
    repeated = lib.client.get(f"/library?person={lib.anna}&person={lib.bob}").text

    assert _tiles(joined) == [5]
    assert _tiles(repeated) == [5]


def test_non_numeric_unknown_and_foreign_person_ids_are_ignored(lib):
    for extra in ("x", "99999", str(lib.foreign_anna)):
        body = lib.client.get(f"/library?person={lib.anna}&person={extra}").text
        assert _tiles(body) == [5, 3, 1], extra


def test_person_chip_names_the_person_and_its_remove_link_keeps_other_params(lib):
    body = lib.client.get(
        f"/library?person={lib.anna}&f_camera_model=X-T5&sort=year_asc").text

    person_chips = [(label, href) for label, href in _chips(body) if label.startswith("Person:")]
    assert [label for label, _ in person_chips] == ["Person: Anna"]
    remove = person_chips[0][1]
    assert urlsplit(remove).path == "/library"
    assert _query(remove) == {"f_camera_model": ["X-T5"], "sort": ["year_asc"]}


def test_person_chip_reads_in_russian_with_the_russian_ui(lib):
    store_language(lib.client, "ru")
    body = lib.client.get(f"/library?person={lib.anna}").text

    assert "Человек: Anna" in [label for label, _ in _chips(body)]


def test_person_filter_is_kept_by_the_next_grid_page(paged_lib):
    first = paged_lib.client.get(f"/library?person={paged_lib.anna}").text
    next_page = re.search(r'hx-get="(/library/page\?[^"]*)"', first)

    assert _tiles(first) == [5, 3]
    assert next_page is not None
    next_url = html.unescape(next_page.group(1))
    assert _person_ids(next_url) == {paged_lib.anna}
    assert _tiles(paged_lib.client.get(next_url).text) == [1]


def test_photo_opened_from_a_person_filter_pages_within_it_and_closes_to_it(lib):
    body = lib.client.get(f"/photo/3?ctx=library&person={lib.anna}").text

    previous, following = _href(body, "photo-nav prev"), _href(body, "photo-nav next")
    close = _href(body, "photo-close")
    assert urlsplit(previous).path == "/photo/5" and _person_ids(previous) == {lib.anna}
    assert urlsplit(following).path == "/photo/1" and _person_ids(following) == {lib.anna}
    assert urlsplit(close).path == "/library" and _person_ids(close) == {lib.anna}


def test_person_filter_combines_with_a_facet_filter(lib):
    body = lib.client.get(f"/library?person={lib.anna}&f_camera_model=X-T5").text

    assert _tiles(body) == [3, 1]


def test_person_filter_combines_with_a_search_query(lib):
    body = lib.client.get(f"/library?q={SEARCH_WORD}&planned=1&person={lib.anna}").text

    assert _tiles(body) == [1]


def test_a_search_of_only_a_name_redirects_to_the_person_filter_without_planning(lib):
    location = _redirect(lib, "Anna")

    assert _person_ids(location) == {lib.anna}
    assert "q" not in _query(location)
    assert lib.planner.calls == []
    assert _tiles(lib.client.get(location).text) == [5, 3, 1]


def test_a_search_of_names_and_photo_words_in_any_case_redirects_without_q(lib):
    cases = {"anna": {lib.anna}, "photos of Anna": {lib.anna},
             "Anna and Bob": {lib.anna, lib.bob}}
    for query, expected in cases.items():
        location = _redirect(lib, query)
        assert _person_ids(location) == expected, query
        assert "q" not in _query(location), query
    assert lib.planner.calls == []


def test_a_search_with_a_name_and_other_words_keeps_the_rest_as_q(lib):
    location = _redirect(lib, "Anna at the beach")

    assert _person_ids(location) == {lib.anna}
    rest = _query(location).get("q", [""])[0]
    assert rest and "anna" not in rest.lower()
    assert len(lib.planner.calls) == 1
    planned_text = " ".join(m["content"] for m in lib.planner.calls[0][1] if m["role"] == "user")
    assert "anna" not in planned_text.lower()


def test_the_longest_matching_name_wins(lib):
    location = _redirect(lib, "Anna Maria at sea")

    assert _person_ids(location) == {lib.anna_maria}
    rest = _query(location).get("q", [""])[0].lower()
    assert "anna" not in rest and "maria" not in rest


@pytest.mark.parametrize(
    "bad_id",
    [
        pytest.param("9" * 40, id="forty-digits"),
        pytest.param(str(2**63), id="above-int64"),
        pytest.param("²", id="superscript-digit"),
    ],
)
def test_an_out_of_range_person_id_is_ignored_like_an_unknown_one(lib, bad_id):
    # An id past SQLite's integer range or a non-ASCII digit made these pages answer HTTP 500.
    client = TestClient(lib.client.app, raise_server_exceptions=False)
    selection = {"person": f"{lib.anna},{bad_id}"}

    library = client.get("/library", params=selection)
    leaf = client.get("/photo/3", params={"ctx": "library", **selection})

    assert library.status_code == 200, library.status_code
    assert _tiles(library.text) == [5, 3, 1]
    assert leaf.status_code == 200, leaf.status_code
    assert urlsplit(_href(leaf.text, "photo-nav prev")).path == "/photo/5"
    assert urlsplit(_href(leaf.text, "photo-nav next")).path == "/photo/1"
