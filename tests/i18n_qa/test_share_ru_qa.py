"""TECH-65 AC13: the new texts of the Share block, `/shares` and the shared pages read in
Russian, and the shared pages use the owner's UI language (design §13.2)."""

import re

from albums.memory_store import Memory
from tests.factories import add_person
from tests.i18n_qa.support import has_cyrillic, html_lang, main, store_language, visible_text
from tests.test_share_links_qa import (
    JULY_KEY,
    add_memories,
    add_photo_with_previews,
    july_album,
    share,
    share_form,
)

PERSON = "Anastasia"
NAMED_TITLE = "Anastasia at the lake"
ENGLISH_LIST_TEXTS = ("Revoke", "Never", "never", "Memory", "Album")
ENGLISH_FORM_TEXTS = ("Create link", "Show people's names")
NEUTRAL_TITLE = "Shared memory"


def _named_memory_link(client) -> str:
    add_person(client.app.state.context.conn, name=PERSON)
    for photo_id in (1, 2):
        add_photo_with_previews(client, photo_id)
    add_memories(client, [Memory(NAMED_TITLE, "", [1, 2], "sig")])
    return share(client, "memories", "memory-0")


def test_the_share_form_on_a_card_is_russian(client):
    july_album(client)
    store_language(client, "ru")

    form = share_form(client.get("/organize?by=date&grain=month").text, JULY_KEY)

    assert has_cyrillic(visible_text(form))
    for english in ENGLISH_FORM_TEXTS:
        assert english not in form, english


def test_the_shared_list_is_russian(client):
    store_language(client, "ru")
    token = _named_memory_link(client)

    response = client.get("/shares")
    text = visible_text(main(response.text))

    assert response.status_code == 200
    assert f"/s/{token}" in response.text
    assert has_cyrillic(text)
    for english in ENGLISH_LIST_TEXTS:
        assert not re.search(rf"\b{english}\b", text), english


def test_a_shared_page_uses_the_owners_russian(client):
    store_language(client, "ru")
    token = _named_memory_link(client)

    response = client.get(f"/s/{token}")
    text = visible_text(response.text)

    assert response.status_code == 200
    assert html_lang(response.text) == "ru"
    assert NEUTRAL_TITLE not in text
    assert has_cyrillic(text)


def test_a_shared_page_uses_english_when_the_owner_reads_english(client):
    token = _named_memory_link(client)

    response = client.get(f"/s/{token}")

    assert response.status_code == 200
    assert html_lang(response.text) == "en"
    assert NEUTRAL_TITLE in visible_text(response.text)
