"""Regression guards of the UI language (TECH-41) that cannot fail before the change.

The stage-2 plan document names the folders `ivms777-sync` writes on disk, so it must
not follow the UI language (AC8). Owner-typed names filled into a Russian text must
stay escaped HTML."""

from albums.by_date import ByDateOrganizer
from db.settings import set_setting
from organize.plan import build_plan
from tests.factories import add_person, add_photo
from tests.i18n_qa.support import OWNER, SETTING_KEY, store_language

WHEN = "2026-08-19T09:12:44Z"
HOSTILE_NAME = '<img src=x onerror="alert(1)">'


def _plan(conn, grain: str) -> dict:
    return build_plan(conn, OWNER, ByDateOrganizer(), grain, generated_at=WHEN)


def test_the_plan_document_is_the_same_in_english_and_russian(conn):
    add_photo(conn, photo_id=1, content_hash="aaaa1111", thumb_key="1.jpg",
              shot_at="2024-03-05T18:30:12", bytes=100, sources=["dump/IMG_1.jpg"])
    add_photo(conn, photo_id=2, content_hash="bbbb2222", thumb_key="2.jpg",
              shot_at="2024-07-02T10:00:00", bytes=200, sources=["IMG_2.jpg"])
    set_setting(conn, OWNER, SETTING_KEY, "en")
    english = {grain: _plan(conn, grain) for grain in ("day", "month", "year")}

    set_setting(conn, OWNER, SETTING_KEY, "ru")
    russian = {grain: _plan(conn, grain) for grain in ("day", "month", "year")}

    assert russian == english
    assert {f["target"] for f in russian["month"]["files"]} == {
        "March 2024/IMG_1.jpg", "July 2024/IMG_2.jpg"}


def test_an_owner_typed_name_stays_escaped_in_a_russian_page(client):
    person = add_person(client.app.state.context.conn, name=HOSTILE_NAME)
    store_language(client, "ru")

    body = client.get(f"/people/{person}").text

    assert "<img src=x" not in body
    assert "&lt;img src=x" in body
