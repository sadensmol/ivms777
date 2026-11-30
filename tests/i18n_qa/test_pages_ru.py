"""AC4: with Russian chosen, every page sets `<html lang="ru">` and shows its fixed
text in Russian. The full read of every string is the owner's manual check."""

from tests.factories import add_person, add_photo
from tests.i18n_qa.support import (
    NAV_LABELS,
    has_cyrillic,
    html_lang,
    main,
    nav_link_texts,
    store_language,
    visible_text,
)

SHELL_PAGES = ("/upload", "/library", "/chat", "/organize", "/people", "/voices")
PERSON = "Ann"


def _assert_russian_page(client, page: str) -> None:
    response = client.get(page)
    assert response.status_code == 200, page
    body = response.text

    assert html_lang(body) == "ru", page
    links = nav_link_texts(body)
    assert not set(links) & set(NAV_LABELS), (page, links)
    assert all(has_cyrillic(text) for text in links), (page, links)
    assert has_cyrillic(visible_text(main(body))), page


def test_every_shell_page_renders_in_russian(client):
    store_language(client, "ru")

    for page in SHELL_PAGES:
        _assert_russian_page(client, page)


def test_the_photo_and_person_leaves_render_in_russian(client):
    conn = client.app.state.context.conn
    photo = add_photo(conn, content_hash="a1b2c3d4", thumb_key="a1b2c3d4.jpg",
                      shot_at="2024-03-05T09:00:00")
    person = add_person(conn, name=PERSON)
    store_language(client, "ru")

    _assert_russian_page(client, f"/photo/{photo}")
    _assert_russian_page(client, f"/people/{person}")

