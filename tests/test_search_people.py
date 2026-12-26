"""The person filter helpers (design §9, §9.1): the name match and the owner-scoped ids."""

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
from search.people import only_filler, people_in_text, person_filter, person_where
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.pages import Page, filter_chips, library_tiles, store_language
from web.app import create_app

OWNER = 1
FOREIGN_OWNER = 2


def test_a_name_matches_in_any_case_and_only_as_whole_words(conn):
    anna = add_person(conn, name="Anna")

    assert people_in_text(conn, OWNER, "ANNA by the lake").person_ids == (anna,)
    assert people_in_text(conn, OWNER, "Annabel by the lake").person_ids == ()


def test_a_cyrillic_name_matches_case_blind(conn):
    anya = add_person(conn, name="Аня")

    named = people_in_text(conn, OWNER, "фото АНЯ на море")

    assert named.person_ids == (anya,)
    assert named.rest == "фото на море"


def test_names_come_in_the_order_they_appear(conn):
    anna = add_person(conn, name="Anna")
    bob = add_person(conn, name="Bob")

    named = people_in_text(conn, OWNER, "Bob and Anna")

    assert named.person_ids == (bob, anna)
    assert named.names == ("Bob", "Anna")


def test_another_owners_person_is_never_matched(conn):
    add_person(conn, owner_id=FOREIGN_OWNER, name="Dana")

    assert people_in_text(conn, OWNER, "Dana").person_ids == ()


def test_only_photo_words_and_joiners_are_filler():
    assert only_filler("show me photos of , and")
    assert only_filler("")
    assert not only_filler("photos at the beach")


def test_the_person_param_keeps_only_the_owners_known_ids_once(conn):
    anna = add_person(conn, name="Anna")
    foreign = add_person(conn, owner_id=FOREIGN_OWNER, name="Dana")

    ids = person_filter(conn, OWNER, {"person": f"{anna},x,{anna},99999,{foreign}"})

    assert ids == [anna]


def test_no_person_gives_no_clause():
    assert person_where([]) == ("", [])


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


def _tiles(body: str) -> list[int]:
    return library_tiles(body)


def _sidebar(body: str):
    found = Page(body).find_all("aside")
    assert len(found) == 1, "the library has no filter sidebar"
    return found[0]


def _person_rows(body: str) -> list[tuple[int, str]]:
    """(person id, visible row text) of each People checkbox row, in page order."""
    rows = []
    for row in _sidebar(body).descendants:
        boxes = [e for e in row.descendants if e.attrs.get("name") == "person"]
        if row.tag == "label" and boxes:
            rows.append((int(boxes[0].attrs["value"]), row.text))
    return rows


def _chips(body: str) -> list[tuple[str, str]]:
    return filter_chips(body)


def _query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query)


def _person_ids(url: str) -> set[int]:
    return {int(value) for raw in _query(url).get("person", []) for value in raw.split(",")
            if value}


def _href(body: str, title: str) -> str:
    found = Page(body).titled_links(title)
    assert found, f"no {title} link"
    return found[0]


def _redirect(lib: Library, query: str) -> str:
    response = lib.client.get("/library", params={"q": query}, follow_redirects=False)
    assert response.status_code == 303, response.status_code
    return response.headers["location"]


class TestPeopleFilter:
    """The library People filter, its chip, paging and the search-box name match."""

    @pytest.fixture
    def lib(self, settings, monkeypatch):
        yield from _library(settings, monkeypatch)

    @pytest.fixture
    def paged_lib(self, settings, monkeypatch):
        settings.page_size = 2
        yield from _library(settings, monkeypatch)

    def test_sidebar_lists_the_owners_people_in_photos_most_photos_first(self, lib):
        rows = _person_rows(lib.client.get("/library").text)

        assert [person_id for person_id, _ in rows] == [lib.anna, lib.bob]
        assert re.findall(r"\d+", rows[0][1]) == ["3"] and "Anna" in rows[0][1]
        assert re.findall(r"\d+", rows[1][1]) == ["2"] and "Bob" in rows[1][1]

    def test_person_filter_lists_exactly_the_persons_photos_once_each(self, lib):
        assert _tiles(lib.client.get(f"/library?person={lib.anna}").text) == [5, 3, 1]

    def test_two_people_list_only_photos_holding_both(self, lib):
        joined = lib.client.get(f"/library?person={lib.anna},{lib.bob}").text
        repeated = lib.client.get(f"/library?person={lib.anna}&person={lib.bob}").text

        assert _tiles(joined) == [5]
        assert _tiles(repeated) == [5]

    def test_non_numeric_unknown_and_foreign_person_ids_are_ignored(self, lib):
        for extra in ("x", "99999", str(lib.foreign_anna)):
            body = lib.client.get(f"/library?person={lib.anna}&person={extra}").text
            assert _tiles(body) == [5, 3, 1], extra

    def test_person_chip_names_the_person_and_its_remove_link_keeps_other_params(self, lib):
        body = lib.client.get(
            f"/library?person={lib.anna}&f_camera_model=X-T5&sort=year_asc").text

        person_chips = [(label, href) for label, href in _chips(body) if label.startswith("Person:")]
        assert [label for label, _ in person_chips] == ["Person: Anna"]
        remove = person_chips[0][1]
        assert urlsplit(remove).path == "/library"
        assert _query(remove) == {"f_camera_model": ["X-T5"], "sort": ["year_asc"]}

    def test_person_chip_reads_in_russian_with_the_russian_ui(self, lib):
        store_language(lib.client, "ru")
        body = lib.client.get(f"/library?person={lib.anna}").text

        assert "Человек: Anna" in [label for label, _ in _chips(body)]

    def test_person_filter_is_kept_by_the_next_grid_page(self, paged_lib):
        first = paged_lib.client.get(f"/library?person={paged_lib.anna}").text
        next_pages = [t for t in Page(first).targets() if t.startswith("/library/page?")]

        assert _tiles(first) == [5, 3]
        assert len(next_pages) == 1
        next_url = next_pages[0]
        assert _person_ids(next_url) == {paged_lib.anna}
        assert _tiles(paged_lib.client.get(next_url).text) == [1]

    def test_photo_opened_from_a_person_filter_pages_within_it_and_closes_to_it(self, lib):
        body = lib.client.get(f"/photo/3?ctx=library&person={lib.anna}").text

        previous, following = _href(body, "Previous (←)"), _href(body, "Next (→)")
        close = _href(body, "Back")
        assert urlsplit(previous).path == "/photo/5" and _person_ids(previous) == {lib.anna}
        assert urlsplit(following).path == "/photo/1" and _person_ids(following) == {lib.anna}
        assert urlsplit(close).path == "/library" and _person_ids(close) == {lib.anna}

    def test_person_filter_combines_with_a_facet_filter(self, lib):
        body = lib.client.get(f"/library?person={lib.anna}&f_camera_model=X-T5").text

        assert _tiles(body) == [3, 1]

    def test_person_filter_combines_with_a_search_query(self, lib):
        body = lib.client.get(f"/library?q={SEARCH_WORD}&planned=1&person={lib.anna}").text

        assert _tiles(body) == [1]

    def test_a_search_of_only_a_name_redirects_to_the_person_filter_without_planning(self, lib):
        location = _redirect(lib, "Anna")

        assert _person_ids(location) == {lib.anna}
        assert "q" not in _query(location)
        assert lib.planner.calls == []
        assert _tiles(lib.client.get(location).text) == [5, 3, 1]

    def test_a_search_of_names_and_photo_words_in_any_case_redirects_without_q(self, lib):
        cases = {"anna": {lib.anna}, "photos of Anna": {lib.anna},
                 "Anna and Bob": {lib.anna, lib.bob}}
        for query, expected in cases.items():
            location = _redirect(lib, query)
            assert _person_ids(location) == expected, query
            assert "q" not in _query(location), query
        assert lib.planner.calls == []

    def test_a_search_with_a_name_and_other_words_keeps_the_rest_as_q(self, lib):
        location = _redirect(lib, "Anna at the beach")

        assert _person_ids(location) == {lib.anna}
        rest = _query(location).get("q", [""])[0]
        assert rest and "anna" not in rest.lower()
        assert len(lib.planner.calls) == 1
        planned_text = " ".join(m["content"] for m in lib.planner.calls[0][1] if m["role"] == "user")
        assert "anna" not in planned_text.lower()

    def test_the_longest_matching_name_wins(self, lib):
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
    def test_an_out_of_range_person_id_is_ignored_like_an_unknown_one(self, lib, bad_id):
        # An id past SQLite's integer range or a non-ASCII digit made these pages answer HTTP 500.
        client = TestClient(lib.client.app, raise_server_exceptions=False)
        selection = {"person": f"{lib.anna},{bad_id}"}

        library = client.get("/library", params=selection)
        leaf = client.get("/photo/3", params={"ctx": "library", **selection})

        assert library.status_code == 200, library.status_code
        assert _tiles(library.text) == [5, 3, 1]
        assert leaf.status_code == 200, leaf.status_code
        assert urlsplit(_href(leaf.text, "Previous (←)")).path == "/photo/5"
        assert urlsplit(_href(leaf.text, "Next (→)")).path == "/photo/1"


class TestPeopleFilterRegressions:
    """Regressions of the People filter: the clauses the main tests do not pin."""

    @pytest.fixture
    def lib(self, settings, monkeypatch):
        yield from _library(settings, monkeypatch)

    def test_person_filter_combines_with_a_tag_filter(self, lib):
        body = lib.client.get(f"/library?person={lib.anna}&t_setting=beach").text

        assert _tiles(body) == [5, 1]

    def test_person_filter_combines_with_a_date_range(self, lib):
        body = lib.client.get(
            f"/library?person={lib.anna}&date_from=2025-02-01&date_to=2025-04-30").text

        assert _tiles(body) == [3]

    def test_a_search_that_names_no_person_redirects_through_the_planner_as_before(self, lib):
        location = _redirect(lib, "dogs")

        assert "person" not in _query(location)
        assert _query(location)["q"] == ["beach"]
        assert _query(location)["planned"] == ["1"]
        assert len(lib.planner.calls) == 1
        assert [m["content"] for m in lib.planner.calls[0][1] if m["role"] == "user"] == ["dogs"]

    def test_the_people_group_is_absent_when_no_person_of_the_owner_is_in_a_photo(self, settings):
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
        assert not [e for e in _sidebar(body).descendants if e.attrs.get("name") == "person"]
        assert "People" not in [e.text for e in _sidebar(body).descendants if e.tag == "h3"]
