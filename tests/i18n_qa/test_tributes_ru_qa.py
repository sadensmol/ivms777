"""TECH-67 AC1: with Russian chosen, the Organize dropdown names Tributes «Посвящения»."""

import re

from tests.i18n_qa.support import store_language


def test_the_tributes_choice_is_named_in_russian(client):
    store_language(client, "ru")

    body = client.get("/organize?by=tributes").text

    assert re.search(r'<option value="tributes"[^>]*>\s*Посвящения\s*</option>', body)
