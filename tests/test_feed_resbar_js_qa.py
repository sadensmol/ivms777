"""TECH-81 — the resource bar on the film page reads like the nav bar, in the UI
language (design §13, §13.2): the building page's own scripts run under node against a
fake `/api/resources` answer."""

import json
import pathlib
import subprocess
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from config import Settings
from tests.factories import add_photo
from tests.i18n_qa.support import store_language
from tests.test_web_feed import FakeModels, _Tree
from web.app import create_app

KEY = "memory-0"
PAGE = f"/feed/{KEY}"
STATIC = pathlib.Path(__file__).resolve().parent.parent / "web" / "static"
BAR_SCRIPTS = ("/static/i18n.js", "/static/resources.js")
POLL_MS = 2000

BUSY = {
    "ram_used_mb": 7270.4,
    "ram_total_mb": 7577.6,
    "cpu_pct": 5.2,
    "cpu_c": 51.4,
    "gpu_pct": 99,
    "gpu_c": 58,
    "active": "captioning",
    "models": ["gemma4-E2B", "vision"],
}
IDLE_NO_GPU = {
    "ram_used_mb": 3072,
    "ram_total_mb": 7577.6,
    "cpu_pct": 12,
    "cpu_c": 47,
    "gpu_pct": None,
    "gpu_c": None,
    "active": None,
    "models": [],
}
MUSIC = {
    "ram_used_mb": 3072,
    "ram_total_mb": 7577.6,
    "cpu_pct": 12,
    "cpu_c": 47,
    "gpu_pct": 87,
    "gpu_c": 60,
    "active": "music",
    "models": ["musicgen"],
}

HARNESS = r"""
const byId = new Map();
const textOf = (node) => node.children.map((c) => (typeof c === 'string' ? c : textOf(c))).join('');
const visit = (node) => {
  for (const child of node.children) {
    if (typeof child === 'string') continue;
    if (child.attrs.id) byId.set(child.attrs.id, { id: child.attrs.id, textContent: textOf(child) });
    visit(child);
  }
};
visit(TREE);
globalThis.document = { getElementById: (id) => byId.get(id) ?? null };
globalThis.window = globalThis;
const fetched = [];
globalThis.fetch = async (url) => {
  fetched.push(String(url));
  return { ok: true, status: 200, json: async () => RESOURCES };
};
const intervals = [];
globalThis.setInterval = (fn, ms) => { intervals.push(ms); return intervals.length; };
for (const source of SCRIPTS) (0, eval)(source);
(async () => {
  for (let i = 0; i < 40; i += 1) await new Promise((r) => setImmediate(r));
  const bar = byId.get('resbar');
  console.log(JSON.stringify({ bar: bar ? bar.textContent : null, fetched, intervals }));
})();
"""


@pytest.fixture
def client(settings, monkeypatch):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Settings, "build_models_client", lambda self: FakeModels())
    app = create_app(settings)
    conn = app.state.context.conn
    for pid in (1, 2, 3):
        add_photo(
            conn,
            photo_id=pid,
            content_hash=f"h{pid}",
            thumb_key=f"{pid}.jpg",
            width=4000,
            height=3000,
            ai_title=f"caption {pid}",
            shot_at=f"2025-07-12T1{pid}:00:00",
        )
    replace_memories(
        conn, settings.owner_id, [Memory("Beach day", "Warm afternoon.", [1, 2, 3], "sig")]
    )
    with TestClient(app) as test_client:
        yield test_client
        test_client.app.state.feed_building = None


def script_paths(node: dict):
    """The path of every `<script src>` under `node`, in document order."""
    for child in node["children"]:
        if isinstance(child, dict):
            if child["tag"] == "script" and "src" in child["attrs"]:
                yield urlsplit(child["attrs"]["src"]).path
            yield from script_paths(child)


def run_bar(client, language: str, resources: dict) -> dict:
    """The building page's i18n and bar scripts, in page order, against `resources`."""
    client.app.state.feed_building = (KEY, language)
    tree = _Tree()
    tree.feed(client.get(f"{PAGE}?lang={language}").text)
    tree.close()
    sources = [
        (STATIC / pathlib.PurePosixPath(path).name).read_text(encoding="utf-8")
        for path in script_paths(tree.root)
        if path in BAR_SCRIPTS
    ]
    script = (
        f"const TREE = {json.dumps(tree.root)};\n"
        f"const SCRIPTS = {json.dumps(sources)};\n"
        f"const RESOURCES = {json.dumps(resources)};\n{HARNESS}"
    )
    done = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=30, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


# --- AC1: the nav bar's text, from /api/resources, every ~2 s --------------------------


def test_the_building_pages_bar_reads_like_the_nav_bar_and_refreshes(client):
    out = run_bar(client, "en", BUSY)

    assert (
        out["bar"] == "RAM 7.1/7.4 GB · CPU 5% 51°C · GPU 99% 58°C · captioning · gemma4-E2B+vision"
    )
    assert "/api/resources" in out["fetched"]
    assert out["intervals"] == [POLL_MS]


# --- AC6: the bar in Russian -------------------------------------------------------------


def test_the_russian_building_pages_bar_reads_in_russian(client):
    store_language(client, "ru")

    out = run_bar(client, "en", IDLE_NO_GPU)

    assert out["bar"] == "ОЗУ 3.0/7.4 ГБ · CPU 12% 47°C · GPU — · простой"


def test_the_russian_bar_names_the_running_activity_in_russian(client):
    store_language(client, "ru")

    out = run_bar(client, "ru", MUSIC)

    assert out["bar"] == "ОЗУ 3.0/7.4 ГБ · CPU 12% 47°C · GPU 87% 60°C · музыка · musicgen"
