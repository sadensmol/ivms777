"""AC10: with Russian chosen, the ⚙ dialog shows slot titles, blurbs and model notes
in Russian, and the model names do not change."""

import re

from tests.i18n_qa.support import has_cyrillic, store_language

SLOT_TITLES = ("Image embeddings", "Caption text", "Captions", "Planner")
MODEL_NAMES = ("gemma4-E2B", "siglip2-so400m-384")


def test_the_slot_titles_and_blurbs_are_russian_and_model_names_stay(client):
    store_language(client, "ru")

    body = client.get("/settings/models").text

    for title in SLOT_TITLES:
        assert f"<h3>{title}</h3>" not in body, title
    for name in MODEL_NAMES:
        assert name in body, name
    blurbs = re.findall(r'<p class="slot-blurb">(.*?)</p>', body, re.DOTALL)
    assert blurbs and all(has_cyrillic(blurb) for blurb in blurbs), blurbs


def test_the_model_notes_are_russian(client):
    english_notes = _notes(client)
    assert english_notes, "the dialog shows no model note"
    store_language(client, "ru")

    russian_notes = _notes(client)

    assert len(russian_notes) == len(english_notes)
    assert all(has_cyrillic(note) for note in russian_notes), russian_notes


def _notes(client) -> list[str]:
    body = client.get("/settings/models").text
    return [" ".join(note.split())
            for note in re.findall(r'<p class="model-note">(.*?)</p>', body, re.DOTALL)]
