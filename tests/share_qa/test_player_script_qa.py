"""TECH-84 AC12: the one film script (`feed-gl.js`) takes its timeline and photo URLs
from the page, so it plays in the player app, and keeps today's URLs where the page
names none. The real script runs under node."""

import html
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from tests.share_qa.support import open_share

STATIC = Path(__file__).resolve().parents[2] / "web" / "static"
FIRST_PHOTO = 7

# Boots the real script on a fake page and reports the URLs it asked for.
HARNESS = """
const fs = require('fs');
const vm = require('vm');

const fetched = [];
const images = [];
const TIMELINE = {
  seconds: 10,
  shots: [FIRST_PHOTO, FIRST_PHOTO + 1].map((photo_id, index) => ({
    at: index * 5, seconds: 5, photo_id, line: '', grade: 'neutral', transition: 'cut',
    transition_seconds: 0,
    move: { ease: 'linear', scale_from: 1, scale_to: 1, x_from: 0, x_to: 0, y_from: 0, y_to: 0 },
  })),
  grades: { neutral: { lift: [0, 0, 0], gamma: [1, 1, 1], gain: [1, 1, 1] } },
};

const classList = () => {
  const names = new Set();
  return {
    add: (...added) => added.forEach((name) => names.add(name)),
    remove: (...removed) => removed.forEach((name) => names.delete(name)),
    contains: (name) => names.has(name),
    toggle: (name) => (names.has(name) ? names.delete(name) : names.add(name)),
  };
};
const element = (children = {}) => ({
  textContent: '', offsetWidth: 1, classList: classList(), dataset: {},
  addEventListener() {}, removeEventListener() {}, setAttribute() {},
  querySelector: (selector) => children[selector] ?? null,
});
class Track {
  constructor() { this.currentTime = 0; this.paused = true; this.readyState = 4; }
  play() { this.paused = false; return Promise.resolve(); }
  pause() { this.paused = true; }
  load() {}
  addEventListener() {}
  removeEventListener() {}
}
const gl = new Proxy({}, { get(_, name) {
  if (name === 'getShaderParameter' || name === 'getProgramParameter') return () => true;
  if (name === 'getUniformLocation') return (_program, uniform) => uniform;
  if (name === 'getAttribLocation') return () => 0;
  return () => ({});
} });
const elements = {
  start: element({ '.feed-start-play': element() }),
  download: element({ '.feed-download-text': element() }),
  music: new Track(), narration: new Track(), 'feed-text': element(),
  stage: { getContext: () => gl, captureStream: () => ({ addTrack() {} }), width: 1, height: 1 },
};
class FakeImage {
  set src(url) {
    images.push(String(url));
    queueMicrotask(() => {
      this.naturalWidth = 1600; this.naturalHeight = 1200;
      if (this.onload) this.onload();
    });
  }
}
const sandbox = {
  document: {
    body: { dataset: DATASET, classList: classList() },
    getElementById: (id) => elements[id] ?? null,
    querySelector: () => null,
    addEventListener() {},
  },
  Image: FakeImage,
  HTMLElement: class {},
  performance: { now: () => 0 },
  requestAnimationFrame() {},
  setTimeout: () => 0,
  clearTimeout() {},
  addEventListener() {},
  devicePixelRatio: 1, innerWidth: 1600, innerHeight: 900,
  fetch: async (url) => {
    fetched.push(String(url));
    return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(TIMELINE)) };
  },
  console: { error() {}, log() {}, warn() {} },
  AudioContext: class {
    constructor() { this.currentTime = 0; this.destination = {}; }
    createGain() { return { gain: { value: 0, linearRampToValueAtTime() {} }, connect: (n) => n }; }
    createMediaElementSource() { return { connect: (next) => next }; }
    createMediaStreamDestination() { return { stream: { getAudioTracks: () => [] } }; }
  },
  MediaRecorder: class {
    static isTypeSupported() { return true; }
    start() {}
    stop() {}
  },
};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(I18N_PATH, 'utf8'), sandbox);
vm.runInContext(fs.readFileSync(PLAYER_PATH, 'utf8'), sandbox);
sandbox.feedNotes = { all: () => [], open() {}, seek() {} };
(async () => {
  for (let i = 0; i < 50; i++) await new Promise((resolve) => setImmediate(resolve));
  console.log(JSON.stringify({ fetched, images }));
})();
"""


def _urls_asked(dataset: dict[str, str]) -> dict[str, list[str]]:
    script = (f"const PLAYER_PATH = {json.dumps(str(STATIC / 'feed-gl.js'))};\n"
              f"const I18N_PATH = {json.dumps(str(STATIC / 'i18n.js'))};\n"
              f"const FIRST_PHOTO = {FIRST_PHOTO};\n"
              f"const DATASET = {json.dumps(dataset)};\n{HARNESS}")
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60,
                          check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def _body_dataset(page: str) -> dict[str, str]:
    """`document.body.dataset` of `page`: its `data-*` attributes, camel-cased."""
    body = re.search(r"<body\b([^>]*)>", page)
    assert body is not None, "the page has no <body>"
    dataset = {}
    for name, value in re.findall(r'\bdata-([a-z0-9-]+)="([^"]*)"', body.group(1)):
        head, *rest = name.split("-")
        dataset[head + "".join(part.capitalize() for part in rest)] = html.unescape(value)
    return dataset


def test_on_the_player_page_the_script_asks_the_players_own_urls(
    settings, conn, library, player,
):
    _, token = open_share(conn, settings, library.film)
    dataset = _body_dataset(player.get(f"/s/{token}").text)

    asked = _urls_asked(dataset)

    assert [urlsplit(url).path for url in asked["fetched"]] == [f"/s/{token}/timeline.json"]
    assert asked["images"], "the script loaded no photo"
    assert urlsplit(asked["images"][0]).path == f"/s/{token}/photo/{FIRST_PHOTO}"


def test_a_page_that_names_only_the_timeline_keeps_todays_photo_urls():
    timeline = "/s/abc.def.ghi/timeline.json"

    asked = _urls_asked({"key": "memory-0", "lang": "en", "timeline": timeline})

    assert [urlsplit(url).path for url in asked["fetched"]] == [timeline]
    assert asked["images"][0] == f"/thumb/{FIRST_PHOTO}?size=detail"
