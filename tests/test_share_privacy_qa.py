"""TECH-65: the shared pages hide what the owner did not allow (design §3.2): no source
path, GPS or EXIF ever, and people's names only with "Show people's names" on."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from albums.memory_store import Memory
from ingest.receive import receive
from ingest.worker import drain, thumbnail_handler
from tests.factories import add_face, add_face_group, add_person, add_upload
from tests.fixtures import sha
from tests.i18n_qa.support import visible_text
from tests.test_share_links_qa import (
    NOW,
    OWNER,
    FixedClock,
    add_film,
    add_memories,
    add_photo_with_previews,
    linked_photo_ids,
    share,
)
from web.app import create_app

SOURCE_PATH = "Private/Secret-Trip/IMG_4711.jpg"
GPS_LAT = 52.520008
GPS_LON = 13.404954
LENS = "SecretLens 35mm"
EXIF_MARKER = "SecretSoftware 9.1"
HIDDEN_TEXTS = ("Secret-Trip", "IMG_4711", "52.52", "13.40", LENS, EXIF_MARKER)

PERSON = "Anastasia"
NAMED_TITLE = "Anastasia at the lake"
NAMED_DESCRIPTION = "Anastasia swims before the storm"
NAMED_WORDS = "Anastasia laughs in the cold water."
PLAIN_TITLE = "Lake day"
PLAIN_WORDS = "The water was cold and bright."
NEUTRAL_TITLE = "Shared memory"


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(settings)) as test_client:
        test_client.app.state.clock = FixedClock(NOW)
        yield test_client


def _jpeg_with_gps() -> bytes:
    image = Image.new("RGB", (640, 480), "green")
    exif = image.getexif()
    exif[0x010F] = "SecretMake"
    exif[0x0131] = EXIF_MARKER
    exif.get_ifd(0x8825).update({1: "N", 2: (52.0, 31.0, 12.03), 3: "E", 4: (13.0, 24.0, 17.83)})
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


def _uploaded_photo_with_gps(client) -> int:
    """A photo uploaded from a source path, with GPS and EXIF, and its derived previews."""
    ctx = client.app.state.context
    data = _jpeg_with_gps()
    photo_id = receive(
        ctx.conn,
        ctx.originals,
        owner_id=OWNER,
        upload_id=add_upload(ctx.conn),
        rel_path=SOURCE_PATH,
        declared_hash=sha(data),
        data=data,
    ).photo_id
    drain(
        ctx.conn,
        {
            "thumbnail": thumbnail_handler(
                ctx.originals, ctx.derived, ctx.settings.thumb_grid_px, ctx.settings.thumb_detail_px
            )
        },
    )
    ctx.conn.execute(
        "UPDATE photos SET gps_lat = ?, gps_lon = ?, lens = ?, exif_json = ? WHERE id = ?",
        (GPS_LAT, GPS_LON, LENS, f'{{"Software": "{EXIF_MARKER}"}}', photo_id),
    )
    return photo_id


def _memory_link(
    client, title: str, description: str, words: str, *, show_names: bool = False
) -> str:
    for photo_id in (1, 2):
        add_photo_with_previews(client, photo_id)
    (group_id,) = add_memories(client, [Memory(title, description, [1, 2], "sig")])
    add_film(client, group_id, "en", words)
    return share(client, "memories", "memory-0", show_names=show_names)


# AC9 — no source path, GPS or EXIF on the shared pages or in the photo bytes.


def test_the_shared_pages_show_no_source_path_gps_or_exif(client):
    photo_id = _uploaded_photo_with_gps(client)
    add_memories(client, [Memory(PLAIN_TITLE, "", [photo_id], "sig")])
    token = share(client, "memories", "memory-0")

    pages = [client.get(f"/s/{token}"), client.get(f"/s/{token}/photo/{photo_id}")]

    for page in pages:
        assert page.status_code == 200
        assert linked_photo_ids(page.text, token) == {photo_id}
        for hidden in HIDDEN_TEXTS:
            assert hidden not in page.text, hidden


def test_the_shared_photo_bytes_carry_no_exif(client):
    photo_id = _uploaded_photo_with_gps(client)
    add_memories(client, [Memory(PLAIN_TITLE, "", [photo_id], "sig")])
    token = share(client, "memories", "memory-0")

    for size in ("grid", "detail"):
        response = client.get(f"/s/{token}/img/{photo_id}?size={size}")
        assert response.status_code == 200, size
        assert response.headers["content-type"] == "image/jpeg", size
        assert b"Exif\x00\x00" not in response.content, size
        with Image.open(io.BytesIO(response.content)) as image:
            assert dict(image.getexif()) == {}, size


# AC10 — people's names only when the owner allows them.


def test_with_names_off_a_named_memory_gets_a_neutral_title_and_no_film(client):
    add_person(client.app.state.context.conn, name=PERSON)
    token = _memory_link(client, NAMED_TITLE, NAMED_DESCRIPTION, NAMED_WORDS)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert PERSON not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)
    assert "timeline.json" not in response.text
    assert linked_photo_ids(response.text, token) == {1, 2}
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=en").status_code == 404


def test_with_names_off_a_film_that_names_a_person_is_not_offered(client):
    add_person(client.app.state.context.conn, name=PERSON.upper())
    token = _memory_link(client, PLAIN_TITLE, "A calm day", NAMED_WORDS)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert PLAIN_TITLE in response.text
    assert "timeline.json" not in response.text
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=en").status_code == 404


def test_with_names_off_a_name_inside_another_word_is_not_a_name(client):
    add_person(client.app.state.context.conn, name="Ann")
    token = _memory_link(client, "Annual picnic", "The annual picnic", "The annual picnic.")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert "Annual picnic" in response.text
    assert f"/s/{token}/timeline.json" in response.text
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 200


def test_with_names_on_the_named_title_and_film_are_shown(client):
    add_person(client.app.state.context.conn, name=PERSON)
    token = _memory_link(client, NAMED_TITLE, NAMED_DESCRIPTION, NAMED_WORDS, show_names=True)

    response = client.get(f"/s/{token}")
    timeline = client.get(f"/s/{token}/timeline.json?lang=en")

    assert response.status_code == 200
    assert NAMED_TITLE in response.text
    assert NAMED_DESCRIPTION in response.text
    assert f"/s/{token}/timeline.json" in response.text
    assert timeline.status_code == 200
    assert timeline.json()["narration"] == NAMED_WORDS
    assert client.get(f"/s/{token}/audio/narration?lang=en").status_code == 200


def test_with_names_off_an_inflected_name_in_the_title_is_hidden(client):
    add_person(client.app.state.context.conn, name="Маша")
    token = _memory_link(client, "День рождения Маши", "Мы гуляли с Машей", PLAIN_WORDS)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert "Маш" not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)


def test_with_names_off_a_film_with_an_inflected_name_is_not_offered(client):
    add_person(client.app.state.context.conn, name="Маша")
    token = _memory_link(client, PLAIN_TITLE, "A calm day", "Мы гуляли с Машей у озера.")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert PLAIN_TITLE in response.text
    assert "timeline.json" not in response.text
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=en").status_code == 404


def test_with_names_off_a_case_form_that_drops_a_vowel_of_the_name_is_hidden(client):
    add_person(client.app.state.context.conn, name="Павел")
    token = _memory_link(client, "День рождения Павла", "", "Мы гуляли с Павлом у озера.")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert "Павл" not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("Андрей", id="andrei"),
        pytest.param("Дмитрий", id="dmitrii"),
        pytest.param("Lulu", id="lulu"),
    ],
)
def test_with_names_off_the_exact_name_is_hidden_whatever_its_last_letter(client, name):
    add_person(client.app.state.context.conn, name=name)
    token = _memory_link(client, f"{name} at the lake", "", f"{name} swims.")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert name not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404


def _named_face(client, photo_id: int, name: str) -> None:
    """A face on `photo_id` attached to the person `name`."""
    conn = client.app.state.context.conn
    group = add_face_group(conn, person_id=add_person(conn, name=name))
    add_face(conn, photo_id=photo_id, group_id=group, vector=(1.0, 0.0))


def test_with_names_off_a_memory_with_a_named_face_withholds_its_title_and_film(client):
    token = _memory_link(client, PLAIN_TITLE, "A calm day", "Anna laughs in the water.")
    _named_face(client, 1, "Anna Smith")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert PLAIN_TITLE not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)
    assert "timeline.json" not in response.text
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404
    assert client.get(f"/s/{token}/audio/narration?lang=en").status_code == 404


def test_with_names_off_a_film_that_spells_a_linked_name_in_latin_is_not_offered(client):
    token = _memory_link(client, PLAIN_TITLE, "A calm day", "Masha and I swam at noon.")
    _named_face(client, 2, "Маша")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert "Masha" not in response.text
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404


@pytest.mark.parametrize(
    ("person", "title"),
    [
        pytest.param("Маша", "Машин день рождения", id="possessive"),
        pytest.param("Anna Smith", "Anna at the lake", id="first-name-part"),
        pytest.param("Мария Иванова", "Мария смеётся", id="cyrillic-name-part"),
    ],
)
def test_with_names_off_a_name_form_with_no_linked_face_is_hidden(client, person, title):
    add_person(client.app.state.context.conn, name=person)
    token = _memory_link(client, title, "", PLAIN_WORDS)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert title not in response.text
    assert NEUTRAL_TITLE in visible_text(response.text)


@pytest.mark.parametrize(
    "decisions",
    [
        pytest.param({"story": {"teller": PERSON}}, id="teller"),
        pytest.param({"cast": {"offered": ["af_heart", "Grandma's voice"]}}, id="offered-voice"),
    ],
)
def test_with_names_off_a_film_told_or_cast_from_a_saved_voice_is_not_offered(client, decisions):
    conn = client.app.state.context.conn
    conn.execute(
        "INSERT INTO saved_voices(owner_id, name, created_at, person_id) VALUES (?, ?, ?, ?)",
        (OWNER, "Grandma's voice", NOW.isoformat(), add_person(conn, name=PERSON)),
    )
    for photo_id in (1, 2):
        add_photo_with_previews(client, photo_id)
    (group_id,) = add_memories(client, [Memory(PLAIN_TITLE, "", [1, 2], "sig")])
    add_film(client, group_id, "en", "I swam at noon.", decisions=decisions)
    token = share(client, "memories", "memory-0")

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert PLAIN_TITLE in response.text
    assert "timeline.json" not in response.text
    assert client.get(f"/s/{token}/timeline.json?lang=en").status_code == 404
