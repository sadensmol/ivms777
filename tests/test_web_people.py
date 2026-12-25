"""People (design §6, §13, §13.1): a person is its own record. The People tab
`/people` with "New person" and "Faces to name", the person leaf `/people/{id}`, a face
group attached to a person, a voice that belongs to a person, and deleting a person.
Every lookup is scoped to the owner."""

import io
import itertools
import re

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from config import Settings
from db.connection import connect, migrate
from feed.saved_voices import create_voice, request_voice_deletion
from ingest.people import get_person, set_nickname
from ingest.thumbs import thumb_key
from tests.factories import add_face, add_face_group, add_person, add_photo
from tests.pages import Page, visible_text
from web.app import create_app

OWNER = 1
OTHER_OWNER = 2
MISSING_ID = 999_999
NAME_MAX = 80
_hashes = itertools.count(50_000)


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _conn(client):
    return client.app.state.context.conn


def _require_people(client) -> None:
    found = _conn(client).execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'people'").fetchone()
    assert found is not None, "the schema has no people table"


def _people(client) -> list[tuple[int, str]]:
    _require_people(client)
    return [tuple(r) for r in _conn(client).execute(
        "SELECT owner_id, name FROM people ORDER BY id")]


def _voices(client) -> list[tuple[str, str | None]]:
    """Each saved voice with the name of its person."""
    _require_people(client)
    return [tuple(r) for r in _conn(client).execute(
        "SELECT v.name, pe.name FROM saved_voices v LEFT JOIN people pe ON pe.id = v.person_id"
        " ORDER BY v.id")]


def _person_of_voice(client, voice_id: int) -> int | None:
    _require_people(client)
    return _conn(client).execute(
        "SELECT person_id FROM saved_voices WHERE id = ?", (voice_id,)).fetchone()[0]


def _person_of_group(client, group: int) -> int | None:
    return _conn(client).execute(
        "SELECT person_id FROM face_groups WHERE id = ?", (group,)).fetchone()[0]


def _group(client, faces: int, *, owner_id: int = OWNER, person_id: int | None = None):
    """A face group of `faces` faces, each in its own photo with a detail thumbnail."""
    ctx = client.app.state.context
    group = add_face_group(ctx.conn, owner_id=owner_id, person_id=person_id)
    photos, face_ids = [], []
    for _ in range(faces):
        content_hash = f"{next(_hashes):064x}"
        photo = add_photo(ctx.conn, owner_id=owner_id, content_hash=content_hash,
                          thumb_key=thumb_key(content_hash, 320))
        buffer = io.BytesIO()
        Image.new("RGB", (400, 300), "gray").save(buffer, format="JPEG")
        ctx.derived.write(thumb_key(content_hash, ctx.settings.thumb_detail_px),
                          buffer.getvalue())
        photos.append(photo)
        face_ids.append(add_face(ctx.conn, photo_id=photo, group_id=group, vector=(1.0, 0.0)))
    return group, face_ids, photos


def _links_to(body: str, href: str) -> bool:
    return href in Page(body).links()


def _options(body: str) -> list[tuple[str, str]]:
    return [(e.attrs.get("value", ""), e.text) for e in Page(body).find_all("option")]


def _count(client, table: str) -> int:
    return _conn(client).execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_the_nav_has_people_before_voices(client):
    nav = Page(client.get("/library").text).find_all("nav")[0]
    links = [e.attrs.get("href") for e in nav.descendants if e.tag == "a"]

    assert "/people" in links
    assert links.index("/people") == links.index("/voices") - 1


def test_the_people_grid_lists_the_owners_people_each_a_plain_link(client):
    ann = add_person(_conn(client), name="Ann")
    theirs = add_person(_conn(client), owner_id=OTHER_OWNER, name="Zebediah")

    response = client.get("/people")

    assert response.status_code == 200
    assert "Ann" in visible_text(response.text) and _links_to(response.text, f"/people/{ann}")
    assert "Zebediah" not in visible_text(response.text)
    assert not _links_to(response.text, f"/people/{theirs}")


def test_new_person_creates_a_person_and_answers_the_cards(client):
    response = client.post("/people", data={"name": "  Ann  "})

    assert response.status_code == 200
    assert "Ann" in visible_text(response.text)
    assert _people(client) == [(OWNER, "Ann")]
    assert _voices(client) == []


@pytest.mark.parametrize(("name", "status"), [
    pytest.param("   ", 400, id="empty"),
    pytest.param("x" * (NAME_MAX + 1), 400, id="too-long"),
    pytest.param("aNN", 409, id="taken-case-blind"),
])
def test_new_person_refuses_a_bad_name_with_its_reason_and_writes_nothing(client, name, status):
    first = client.post("/people", data={"name": "Ann"})

    response = client.post("/people", data={"name": name})

    assert first.status_code == 200
    assert response.status_code == status
    assert response.json()["detail"]
    assert _people(client) == [(OWNER, "Ann")]


def test_a_name_of_the_longest_length_is_accepted(client):
    response = client.post("/people", data={"name": "x" * NAME_MAX})

    assert response.status_code == 200
    assert _people(client) == [(OWNER, "x" * NAME_MAX)]


def test_faces_to_name_is_on_people_and_no_longer_on_voices(client):
    group, _, _ = _group(client, 2)

    people = client.get("/people").text
    voices = client.get("/voices").text

    assert "Faces to name" in people and _links_to(people, f"/faces/{group}")
    assert "Faces to name" not in voices and not _links_to(voices, f"/faces/{group}")


def test_the_person_leaf_shows_the_name_voices_faces_and_photos_in_place(client):
    ann = add_person(_conn(client), name="Ann")
    voice = create_voice(_conn(client), OWNER, "Grandma's voice", person_id=ann)
    group, faces, photos = _group(client, 2, person_id=ann)

    response = client.get(f"/people/{ann}")
    body = response.text

    assert response.status_code == 200
    page = Page(body)
    assert "Ann" in page.text and "Grandma's voice" in page.text
    assert all(f"/faces/crop/{face}" in page.images() for face in faces)
    assert "2 faces" in page.text and "Remove from this person" in page.text
    assert all(f"/thumb/{photo}" in page.images() for photo in photos)
    assert not _links_to(body, f"/faces/{group}")
    assert not _links_to(body, f"/voices/{voice.id}")
    assert all(_links_to(body, f"/photo/{photo}?ctx=person:{ann}") for photo in photos)


def test_a_person_with_no_voice_says_so(client):
    ann = add_person(_conn(client), name="Ann")

    body = client.get(f"/people/{ann}").text

    assert "No voices yet." in visible_text(body) and "No faces yet." in visible_text(body)


def test_rename_changes_the_name_and_answers_the_leaf(client):
    ann = add_person(_conn(client), name="Ann")

    response = client.post(f"/people/{ann}/rename", data={"name": "Anna"})

    assert response.status_code == 200
    assert "Anna" in visible_text(response.text)
    assert _people(client) == [(OWNER, "Anna")]


@pytest.mark.parametrize(("name", "status"), [
    pytest.param("  ", 400, id="empty"),
    pytest.param("x" * (NAME_MAX + 1), 400, id="too-long"),
    pytest.param("bob", 409, id="taken-case-blind"),
])
def test_rename_refuses_a_bad_name_and_keeps_the_old_one(client, name, status):
    ann = add_person(_conn(client), name="Ann")
    add_person(_conn(client), name="Bob")

    response = client.post(f"/people/{ann}/rename", data={"name": name})

    assert response.status_code == status
    assert response.json()["detail"]
    assert _people(client) == [(OWNER, "Ann"), (OWNER, "Bob")]


def test_another_owners_person_or_a_missing_one_is_a_404(client):
    theirs = add_person(_conn(client), owner_id=OTHER_OWNER, name="Zebediah")

    assert client.get(f"/people/{theirs}").status_code == 404
    assert client.get(f"/people/{MISSING_ID}").status_code == 404
    assert client.post(f"/people/{theirs}/rename", data={"name": "Mine"}).status_code == 404
    assert client.post(f"/people/{theirs}/delete").status_code == 404
    assert _people(client) == [(OTHER_OWNER, "Zebediah")]


def test_the_group_leaf_is_under_people_and_its_select_lists_people(client):
    bob = add_person(_conn(client), name="Bob")
    add_person(_conn(client), owner_id=OTHER_OWNER, name="Zebediah")
    group, _, _ = _group(client, 2)

    body = client.get(f"/faces/{group}").text

    assert _links_to(body, "/people")
    assert (str(bob), "Bob") in _options(body)
    assert "Zebediah" not in Page(body).text
    assert _voices(client) == []


def test_a_new_voice_by_default_makes_a_person_with_its_name(client):
    response = client.post("/voices", data={"name": "Grandma"})

    assert response.status_code == 200
    assert "Voice of Grandma" in visible_text(response.text)
    assert _voices(client) == [("Grandma", "Grandma")]
    assert _people(client) == [(OWNER, "Grandma")]


def test_a_new_voice_can_belong_to_an_existing_person(client):
    ann = add_person(_conn(client), name="Ann")

    response = client.post("/voices", data={"name": "Nana", "person_id": str(ann)})

    assert response.status_code == 200
    assert _voices(client) == [("Nana", "Ann")]
    assert _people(client) == [(OWNER, "Ann")]


def test_a_new_voice_whose_name_a_person_has_is_refused_and_writes_nothing(client):
    add_person(_conn(client), name="Grandma")

    response = client.post("/voices", data={"name": "grandma"})

    assert response.status_code == 409
    assert "Grandma" in response.json()["detail"]
    assert _voices(client) == []
    assert _people(client) == [(OWNER, "Grandma")]


@pytest.mark.parametrize("person", ["foreign", "missing"])
def test_a_new_voice_for_a_person_the_owner_has_not_is_refused(client, person):
    theirs = add_person(_conn(client), owner_id=OTHER_OWNER, name="Zebediah")
    person_id = theirs if person == "foreign" else MISSING_ID

    response = client.post("/voices", data={"name": "Nana", "person_id": str(person_id)})

    assert response.status_code == 400
    assert _voices(client) == []
    assert _people(client) == [(OTHER_OWNER, "Zebediah")]


def test_the_voice_leaf_names_its_person_offers_a_move_and_has_no_faces_tab(client):
    ann = add_person(_conn(client), name="Ann")
    bob = add_person(_conn(client), name="Bob")
    voice = create_voice(_conn(client), OWNER, "Nana", person_id=ann)

    body = client.get(f"/voices/{voice.id}").text
    page = Page(body)

    assert "Voice of Ann" in page.text
    assert f"/voices/{voice.id}/person" in page.targets()
    assert (str(bob), "Bob") in _options(body)
    assert "Faces" not in [e.text for e in page.find_all("button")]


def test_moving_a_voice_to_another_person_of_the_owner(client):
    ann = add_person(_conn(client), name="Ann")
    bob = add_person(_conn(client), name="Bob")
    voice = create_voice(_conn(client), OWNER, "Nana", person_id=ann)

    response = client.post(f"/voices/{voice.id}/person", data={"person_id": str(bob)})

    assert response.status_code == 200
    assert "Bob" in visible_text(response.text)
    assert _person_of_voice(client, voice.id) == bob


def test_moving_a_voice_to_another_owners_person_is_refused(client):
    ann = add_person(_conn(client), name="Ann")
    theirs = add_person(_conn(client), owner_id=OTHER_OWNER, name="Zebediah")
    voice = create_voice(_conn(client), OWNER, "Nana", person_id=ann)

    response = client.post(f"/voices/{voice.id}/person", data={"person_id": str(theirs)})

    assert response.status_code == 400
    assert _person_of_voice(client, voice.id) == ann


def test_deleting_a_person_who_owns_a_voice_is_refused_with_its_reason(client):
    ann = add_person(_conn(client), name="Ann")
    create_voice(_conn(client), OWNER, "Nana", person_id=ann)

    response = client.post(f"/people/{ann}/delete")

    assert response.status_code == 409
    assert "Nana" in response.json()["detail"]
    assert _people(client) == [(OWNER, "Ann")]


def test_deleting_a_person_whose_voice_is_being_deleted_is_refused(client):
    ann = add_person(_conn(client), name="Ann")
    voice = create_voice(_conn(client), OWNER, "Nana", person_id=ann)
    assert request_voice_deletion(_conn(client), OWNER, voice.id)

    response = client.post(f"/people/{ann}/delete")

    assert response.status_code == 409
    assert _people(client) == [(OWNER, "Ann")]


def test_deleting_a_person_returns_their_groups_and_deletes_no_photo_or_face(client):
    ann = add_person(_conn(client), name="Ann")
    group, faces, photos = _group(client, 2, person_id=ann)
    voice = create_voice(_conn(client), OWNER, "Someone else's voice")

    response = client.post(f"/people/{ann}/delete")

    assert response.status_code in (200, 204)
    assert (OWNER, "Ann") not in _people(client)
    assert _person_of_group(client, group) is None
    assert _links_to(client.get("/people").text, f"/faces/{group}")
    assert _count(client, "faces") == len(faces) and _count(client, "photos") == len(photos)
    assert [v for v, _ in _voices(client)] == [voice.name]


FULL_NAME = "Денис Петров"


NICKNAME = "Дэн"


NICKNAME_MAX = 80


def _nickname_control(html: str) -> str:
    [control] = Page(html).controls("nickname")
    return control.attrs.get("value", "")


def _nickname(client, person_id: int) -> str | None:
    person = get_person(_conn(client), OWNER, person_id)
    assert person is not None
    return person.nickname


def test_a_posted_nickname_is_stored_and_shown_on_the_person_page(client):
    person = add_person(_conn(client), name=FULL_NAME)

    response = client.post(f"/people/{person}/nickname", data={"nickname": NICKNAME})

    assert response.status_code == 200
    assert _nickname_control(response.text) == NICKNAME
    assert _nickname(client, person) == NICKNAME
    assert _nickname_control(client.get(f"/people/{person}").text) == NICKNAME


def test_an_empty_nickname_clears_it(client):
    person = add_person(_conn(client), name=FULL_NAME)
    client.post(f"/people/{person}/nickname", data={"nickname": NICKNAME})
    assert _nickname(client, person) == NICKNAME

    response = client.post(f"/people/{person}/nickname", data={"nickname": "   "})

    assert response.status_code == 200
    assert _nickname(client, person) is None
    assert _nickname_control(client.get(f"/people/{person}").text) == ""


def test_a_nickname_of_the_longest_length_is_stored(client):
    person = add_person(_conn(client), name=FULL_NAME)
    longest = "д" * NICKNAME_MAX

    response = client.post(f"/people/{person}/nickname", data={"nickname": longest})

    assert response.status_code == 200
    assert _nickname(client, person) == longest


def test_a_too_long_nickname_is_refused_and_nothing_changes(client):
    person = add_person(_conn(client), name=FULL_NAME)
    client.post(f"/people/{person}/nickname", data={"nickname": NICKNAME})
    assert _nickname(client, person) == NICKNAME

    response = client.post(
        f"/people/{person}/nickname", data={"nickname": "д" * (NICKNAME_MAX + 1)}
    )

    assert response.status_code == 400
    assert response.json()["detail"]
    assert _nickname(client, person) == NICKNAME


MARKUP = '"><script>alert(1)</script>'


def test_a_library_without_the_nickname_column_gets_it_and_keeps_its_people(tmp_path):
    conn = connect(tmp_path / "old.db")
    migrate(conn)
    person = add_person(conn, name=FULL_NAME)
    conn.execute("ALTER TABLE people DROP COLUMN nickname")

    migrate(conn)

    stored = get_person(conn, OWNER, person)
    assert stored is not None
    assert (stored.name, stored.nickname) == (FULL_NAME, None)
    assert set_nickname(conn, OWNER, person, NICKNAME).nickname == NICKNAME


def test_a_nickname_with_markup_is_shown_as_text(client):
    person = add_person(_conn(client), name=FULL_NAME)

    response = client.post(f"/people/{person}/nickname", data={"nickname": MARKUP})

    assert response.status_code == 200
    assert _nickname_control(response.text) == MARKUP
    assert _nickname_control(client.get(f"/people/{person}").text) == MARKUP
    assert get_person(_conn(client), OWNER, person).nickname == MARKUP


def test_another_owners_person_cannot_be_given_a_nickname(client):
    theirs = add_person(_conn(client), owner_id=OTHER_OWNER, name=FULL_NAME)

    response = client.post(f"/people/{theirs}/nickname", data={"nickname": NICKNAME})

    assert response.status_code == 404
    assert get_person(_conn(client), OTHER_OWNER, theirs).nickname is None


SERGEY = "Sergey"
ANNA = "Anna"


def _relation_in_db(client, person_id: int) -> str | None:
    return _conn(client).execute(
        "SELECT relation FROM people WHERE id = ?", (person_id,)).fetchone()[0]


def _shows(html: str, label: str) -> bool:
    shown = Page(html, unread=("select",)).text
    return re.search(rf"\b{re.escape(label)}\b", shown, re.IGNORECASE) is not None


def _card(client, person_id: int) -> str:
    cards = Page(client.get("/people").text, unread=("select",)).find_all(
        "a", href=f"/people/{person_id}")
    assert cards, f"no card of person {person_id} on /people"
    return cards[0].text


def _relate(client, person_id: int, relation: str):
    return client.post(f"/people/{person_id}/relation", data={"relation": relation})


PASSWORD = "pass8chr"
FIRST_LOGIN = "relation_first"
SECOND_LOGIN = "relation_second"


def _sign_up(app, login: str) -> tuple[TestClient, int]:
    client = TestClient(app, follow_redirects=False)
    assert client.post("/signup", data={"login": login, "password": PASSWORD}).status_code == 303
    account_id = app.state.context.conn.execute(
        "SELECT id FROM accounts WHERE login = ?", (login,)).fetchone()["id"]
    return client, int(account_id)


class TestPersonRelationPage:
    """: the person page sets who the person is to the owner — 'me' or one relation — and the page and the People card show it; a bad value, a missing or a foreign person is refused (design §13, §6)."""

    @pytest.fixture
    def client(self, settings):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        with TestClient(create_app(settings)) as test_client:
            yield test_client

    def test_marking_a_person_as_me_shows_me_on_the_page_and_the_card(self, client):
        sergey = add_person(_conn(client), name=SERGEY)

        response = _relate(client, sergey, "me")

        assert response.status_code == 200
        assert _shows(response.text, "Me")
        assert _relation_in_db(client, sergey) == "me"
        assert _shows(client.get(f"/people/{sergey}").text, "Me")
        assert _shows(_card(client, sergey), "Me")

    def test_clearing_me_removes_the_mark_from_the_page_and_the_card(self, client):
        sergey = add_person(_conn(client), name=SERGEY)
        _relate(client, sergey, "me")
        assert _relation_in_db(client, sergey) == "me"

        response = _relate(client, sergey, "")

        assert response.status_code == 200
        assert _relation_in_db(client, sergey) is None
        assert not _shows(client.get(f"/people/{sergey}").text, "Me")
        assert not _shows(_card(client, sergey), "Me")

    def test_giving_a_person_a_relation_shows_it_on_the_page_and_the_card(self, client):
        anna = add_person(_conn(client), name=ANNA)

        response = _relate(client, anna, "wife")

        assert response.status_code == 200
        assert _shows(response.text, "wife")
        assert _relation_in_db(client, anna) == "wife"
        assert _shows(client.get(f"/people/{anna}").text, "wife")
        assert _shows(_card(client, anna), "wife")

    def test_a_new_relation_replaces_the_old_one(self, client):
        anna = add_person(_conn(client), name=ANNA)
        _relate(client, anna, "wife")
        assert _relation_in_db(client, anna) == "wife"

        response = _relate(client, anna, "sister")

        assert response.status_code == 200
        assert _relation_in_db(client, anna) == "sister"
        card = _card(client, anna)
        assert _shows(card, "sister") and not _shows(card, "wife")

    def test_a_relation_outside_the_list_is_refused_with_its_reason_and_writes_nothing(self, client):
        anna = add_person(_conn(client), name=ANNA)
        _relate(client, anna, "wife")

        response = _relate(client, anna, "cousin")

        assert response.status_code == 400
        assert response.json()["detail"]
        assert _relation_in_db(client, anna) == "wife"

    def test_a_relation_of_a_missing_person_is_a_404(self, client):
        response = _relate(client, MISSING_ID, "wife")

        assert response.status_code == 404

    def test_a_relation_of_another_owners_person_is_a_404_and_changes_nothing(self, client):
        theirs = add_person(_conn(client), owner_id=OTHER_OWNER, name="Zebediah")

        response = _relate(client, theirs, "me")

        assert response.status_code == 404
        assert _relation_in_db(client, theirs) is None

    @pytest.fixture
    def login_app(self, tmp_path):
        return create_app(Settings(
            data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
            models_base_url="http://models.invalid:9000", require_login=True,
        ))

    def test_a_signed_in_account_sets_a_relation_of_its_own_person(self, login_app):
        _sign_up(login_app, FIRST_LOGIN)
        second, second_id = _sign_up(login_app, SECOND_LOGIN)
        anna = add_person(login_app.state.context.conn, owner_id=second_id, name=ANNA)

        response = _relate(second, anna, "wife")

        assert response.status_code == 200
        assert _relation_in_db(second, anna) == "wife"

    def test_a_signed_in_account_cannot_set_a_relation_of_another_accounts_person(self, login_app):
        _, first_id = _sign_up(login_app, FIRST_LOGIN)
        second, _ = _sign_up(login_app, SECOND_LOGIN)
        theirs = add_person(login_app.state.context.conn, owner_id=first_id, name=SERGEY)

        response = _relate(second, theirs, "me")

        assert response.status_code == 404
        assert _relation_in_db(second, theirs) is None
