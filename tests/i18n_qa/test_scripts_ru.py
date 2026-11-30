"""AC5: with Russian chosen, the page carries the Russian catalog and the script lookup,
so the text the page scripts build is Russian. The owner reads each script's text in
the running app (manual)."""

import json
import re
from pathlib import Path

import i18n
from tests.i18n_qa.support import has_cyrillic, store_language

STATIC = Path("web/static")
LOOKUP_SCRIPT = "/static/i18n.js"


def _embedded_catalogs(body: str) -> list[dict]:
    blocks = re.findall(r'<script\b[^>]*type="application/json"[^>]*>(.*?)</script>', body,
                        re.DOTALL)
    return [parsed for parsed in map(json.loads, blocks) if isinstance(parsed, dict)]


def _russian_catalog_of(client, page: str) -> dict:
    store_language(client, "ru")
    catalogs = [c for c in _embedded_catalogs(client.get(page).text)
                if any(isinstance(v, str) and has_cyrillic(v) for v in c.values())]
    assert catalogs, f"{page} carries no Russian catalog for its scripts"
    return catalogs[0]


def test_a_russian_page_carries_the_russian_catalog_for_its_scripts(client):
    embedded = _russian_catalog_of(client, "/upload")
    full = i18n.catalog("ru")

    for key, value in embedded.items():
        assert key in full, key
        assert value == (full[key] if isinstance(full[key], str) else list(full[key])), key


def test_the_embedded_catalog_holds_text_that_the_scripts_build(client):
    embedded = _russian_catalog_of(client, "/library")
    sources = "\n".join(path.read_text(encoding="utf-8") for path in STATIC.glob("*.js"))

    script_keys = [key for key in embedded
                   if f"'{key}'" in sources or f'"{key}"' in sources]

    assert script_keys, "no catalog entry matches a text in the page scripts"


def test_the_script_lookup_is_served_and_loaded_by_the_shell(client):
    store_language(client, "ru")

    assert client.get(LOOKUP_SCRIPT).status_code == 200
    assert LOOKUP_SCRIPT in client.get("/library").text
