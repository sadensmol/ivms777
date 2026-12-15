"""TECH-75 AC11: with Russian chosen, a memory card's Delete control and its confirmation
read in Russian."""

import html
import re

from albums.memory_store import Memory, replace_memories
from tests.factories import add_photo
from tests.i18n_qa.support import OWNER, has_cyrillic, store_language, visible_text

WOODS = "Woods walk"
WOODS_TEXT = "Rain all day in the woods."


def test_the_delete_control_and_its_confirmation_are_russian(client):
    conn = client.app.state.context.conn
    for photo_id in (1, 2):
        add_photo(conn, photo_id=photo_id, content_hash=f"h{photo_id}",
                  thumb_key=f"{photo_id}.jpg", caption="the woods",
                  shot_at=f"2025-07-12T1{photo_id}:00:00")
    replace_memories(conn, OWNER, [Memory(WOODS, WOODS_TEXT, [1, 2], "sig")])
    store_language(client, "ru")

    body = client.get("/organize?by=memories").text

    forms = [form for form in re.findall(r"<form\b.*?</form>", body, re.DOTALL)
             if re.search(r'action="/organize/memories/\d+/delete"', form)]
    assert len(forms) == 1, "the memory card has no delete form"
    label = visible_text(forms[0]).strip()
    assert has_cyrillic(label)
    assert "Delete" not in label
    found = re.search(r'hx-confirm="([^"]+)"', forms[0])
    assert found is not None, "the delete asks no confirmation"
    question = html.unescape(found.group(1))
    assert has_cyrillic(question)
    for english in ("film", "note", "photo", "Delete"):
        assert english not in question, english
