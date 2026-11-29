"""AC5 under node: `web/static/i18n.js` and a page script run with the catalog that a
Russian page embeds, and without it (reviewer-1 B3)."""

import json
import re
import subprocess
from pathlib import Path

from tests.i18n_qa.support import store_language

STATIC = Path(__file__).resolve().parents[2] / "web" / "static"
CONTEXT_SEPARATOR = "\u0004"
RESOURCES = {"ram_used_mb": 2048, "ram_total_mb": 8192, "cpu_pct": 5, "cpu_c": 51,
             "gpu_pct": 0, "gpu_c": None, "models": []}
PLURAL_CATALOG = {"{count} photo": ["{count} фотография", "{count} фотографии",
                                    "{count} фотографий"]}
COUNTS = (0, 1, 2, 4, 5, 11, 12, 14, 21, 22, 25, 101, 111)

HARNESS = r"""
const resbar = { textContent: '' };
globalThis.document = {
  documentElement: { lang: LANG },
  getElementById: (id) => (id === 'i18n-catalog' && CATALOG !== null
    ? { textContent: CATALOG } : (id === 'resbar' ? resbar : null)),
  addEventListener() {},
};
globalThis.window = { addEventListener() {} };
globalThis.setInterval = () => 0;
let resources = {};
globalThis.fetch = async () => ({ json: async () => resources });
(0, eval)(I18N_JS);
(async () => {
  const out = {};
  for (const [name, call] of Object.entries(CALLS)) { out[name] = eval(call); }
  for (const [name, data] of Object.entries(BARS)) {
    resources = data;
    (0, eval)(RESOURCES_JS);
    await new Promise((resolve) => setTimeout(resolve, 0));
    out[name] = resbar.textContent;
  }
  console.log(JSON.stringify(out));
})();
"""


def _page_catalog(client) -> str:
    store_language(client, "ru")
    body = client.get("/library").text
    found = re.search(r'<script id="i18n-catalog" type="application/json">(.*?)</script>',
                      body, re.DOTALL)
    assert found, "the Russian page embeds no #i18n-catalog"
    return found.group(1)


def _run(catalog: str | None, *, calls: dict[str, str] | None = None,
         bars: dict[str, dict] | None = None, lang: str = "ru") -> dict:
    constants = (f"const LANG = {json.dumps(lang)};\n"
                 f"const CATALOG = {json.dumps(catalog)};\n"
                 f"const CALLS = {json.dumps(calls or {})};\n"
                 f"const BARS = {json.dumps(bars or {})};\n"
                 f"const I18N_JS = {json.dumps((STATIC / 'i18n.js').read_text())};\n"
                 f"const RESOURCES_JS = {json.dumps((STATIC / 'resources.js').read_text())};\n")
    done = subprocess.run(["node", "-e", constants + HARNESS], capture_output=True, text=True,
                          timeout=30, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _russian_form(count: int) -> int:
    if count % 100 in (11, 12, 13, 14):
        return 2
    return {1: 0, 2: 1, 3: 1, 4: 1}.get(count % 10, 2)


def test_the_resource_bar_reads_russian_with_the_page_catalog(client):
    raw = _page_catalog(client)
    catalog = json.loads(raw)

    out = _run(raw, bars={"idle": {**RESOURCES, "active": None},
                          "chat": {**RESOURCES, "active": "chat"}})

    assert out["idle"].startswith(f"{catalog['RAM']} 2.0/8.0 {catalog['GB']}"), out
    assert out["idle"].endswith(f" · {catalog['idle']}"), out
    assert out["chat"].endswith(f" · {catalog[f'activity{CONTEXT_SEPARATOR}chat']}"), out


def test_the_resource_bar_reads_english_without_a_catalog():
    out = _run(None, lang="en", bars={"idle": {**RESOURCES, "active": None},
                                      "chat": {**RESOURCES, "active": "chat"}})

    assert out["idle"] == "RAM 2.0/8.0 GB · CPU 5% 51°C · GPU 0% · idle"
    assert out["chat"] == "RAM 2.0/8.0 GB · CPU 5% 51°C · GPU 0% · chat"


def test_the_script_lookup_fills_placeholders_and_reads_context_keys(client):
    raw = _page_catalog(client)
    catalog = json.loads(raw)
    filled = next(key for key, value in catalog.items()
                  if isinstance(value, str) and re.fullmatch(r"[^{}]*\{\w+\}[^{}]*", key))
    placeholder = re.search(r"\{(\w+)\}", filled).group(1)
    contextual = next(key for key, value in catalog.items()
                      if CONTEXT_SEPARATOR in key and isinstance(value, str) and "{" not in key)
    context, _, text = contextual.partition(CONTEXT_SEPARATOR)

    out = _run(raw, calls={
        "filled": f"t({json.dumps(filled)}, {{ {placeholder}: 503 }})",
        "unfilled": f"t({json.dumps(filled)})",
        "contextual": f"t({json.dumps(text)}, {{ context: {json.dumps(context)} }})",
        "missing": "t('No catalog has {thing}', { thing: 'this' })",
    })

    assert out["filled"] == catalog[filled].replace(f"{{{placeholder}}}", "503")
    assert out["unfilled"] == catalog[filled]
    assert out["contextual"] == catalog[contextual]
    assert out["missing"] == "No catalog has this"


def test_the_script_plural_picks_the_russian_form_and_english_without_a_catalog():
    calls = {str(n): f"tn('{{count}} photo', '{{count}} photos', {n})" for n in COUNTS}

    russian = _run(json.dumps(PLURAL_CATALOG), calls=calls)
    english = _run(None, lang="en", calls=calls)

    forms = PLURAL_CATALOG["{count} photo"]
    assert russian == {str(n): forms[_russian_form(n)].replace("{count}", str(n))
                       for n in COUNTS}
    assert english == {str(n): f"{n} photo" if n == 1 else f"{n} photos" for n in COUNTS}
