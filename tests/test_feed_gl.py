"""The film player's clock and its readiness gate (§11.1), the real feed-gl.js under node."""

import json
import pathlib
import shutil
import subprocess

import pytest

PLAYER = pathlib.Path(__file__).parent.parent / "web" / "static" / "feed-gl.js"

PLAY = "▶ Play"
LOADING = "Loading…"
BOTH_TRACKS = 2
FILM_SECONDS = 30
READY_TIMEOUT_MS = 20_000
BOTH_IMAGE_WAITS_MS = 2 * READY_TIMEOUT_MS

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

HARNESS = """
const fs = require('fs');
const vm = require('vm');

const FRAME_MS = 16;
const shot = (at, photo_id) => ({
  at, seconds: 10, photo_id, line: '', grade: 'neutral', transition: 'cut',
  transition_seconds: 0,
  move: { ease: 'linear', scale_from: 1, scale_to: 1.1, x_from: 0, x_to: 0, y_from: 0, y_to: 0 },
});
const TIMELINE = {
  seconds: FILM_SECONDS,
  shots: [shot(0, 1), shot(10, 2), shot(20, 3)],
  grades: { neutral: { lift: [0, 0, 0], gamma: [1, 1, 1], gain: [1, 1, 1] } },
};

class Track {
  constructor(seconds) {
    this.seconds = seconds; this.time = 0; this.paused = true; this.ended = false;
    this.plays = 0; this.readyState = 4;
  }
  get currentTime() { return this.time; }
  set currentTime(value) { this.time = Math.min(value, this.seconds); this.ended = false; }
  play() {
    if (this.ended) { this.time = 0; this.ended = false; }
    this.plays += 1; this.paused = false;
    return Promise.resolve();
  }
  pause() { this.paused = true; }
  addEventListener() {}
  removeEventListener() {}
  tick(seconds) {
    if (this.paused) return;
    this.time += seconds;
    if (this.time >= this.seconds) { this.time = this.seconds; this.paused = true; this.ended = true; }
  }
}

const classList = () => {
  const names = new Set();
  return {
    add: (...added) => added.forEach((name) => names.add(name)),
    remove: (...removed) => removed.forEach((name) => names.delete(name)),
    contains: (name) => names.has(name),
  };
};

const element = (children = {}) => ({
  textContent: '', offsetWidth: 1, listeners: {}, classList: classList(),
  addEventListener(name, listener) { this.listeners[name] = listener; },
  querySelector: (selector) => children[selector] ?? null,
});

async function boot({ held = null, images = 'load', film = 'ready' } = {}) {
  let now = 0, uTime = null, draws = 0, recordings = 0, nextTimer = 1;
  let imageMode = held === 'image' ? 'held' : images;
  let frames = [], timers = [], heldImages = [], keydown = null;
  const errors = [];

  const gl = new Proxy({}, { get(_, name) {
    if (name === 'getShaderParameter' || name === 'getProgramParameter') return () => true;
    if (name === 'getUniformLocation') return (_program, uniform) => uniform;
    if (name === 'getAttribLocation') return () => 0;
    if (name === 'drawArrays') return () => { draws += 1; };
    if (name === 'uniform1f') {
      return (location, value) => { if (location === 'uTime') uTime = value; };
    }
    return () => ({});
  } });

  const playLabel = element();
  playLabel.textContent = PLAY;
  const start = element({ '.feed-start-play': playLabel });
  const download = element({ '.feed-download-text': element() });
  const music = new Track(FILM_SECONDS);
  const narration = new Track(FILM_SECONDS - 4);
  const elements = {
    start, download, music, narration, 'feed-text': element(),
    stage: { getContext: () => gl, captureStream: () => ({ addTrack() {} }), width: 1, height: 1 },
  };

  class FakeImage {
    set src(_url) {
      const load = () => {
        this.naturalWidth = 1600; this.naturalHeight = 1200;
        if (this.onload) this.onload();
      };
      const fail = () => { if (this.onerror) this.onerror(); };
      if (imageMode === 'held') heldImages.push(load);
      else queueMicrotask(imageMode === 'error' ? fail : load);
    }
  }

  let releaseTimeline = () => {};
  const timeline = held === 'timeline'
    ? new Promise((resolve) => { releaseTimeline = resolve; }) : Promise.resolve();

  const sandbox = {
    document: {
      body: { dataset: { key: 'memory-0', lang: 'en' }, classList: classList() },
      getElementById: (id) => elements[id] ?? null,
      addEventListener(name, listener) { if (name === 'keydown') keydown = listener; },
    },
    Image: FakeImage,
    HTMLElement: class {},
    performance: { now: () => now },
    requestAnimationFrame: (frame) => { frames.push(frame); },
    setTimeout: (run, ms) => { timers.push({ id: nextTimer, at: now + ms, run }); return nextTimer++; },
    clearTimeout: (id) => { timers = timers.filter((timer) => timer.id !== id); },
    addEventListener() {},
    devicePixelRatio: 1, innerWidth: 1600, innerHeight: 900,
    fetch: async () => {
      await timeline;
      if (film === 'unreachable') throw new Error('no answer');
      const body = film === 'empty' ? { ...TIMELINE, shots: [] } : TIMELINE;
      return { json: async () => JSON.parse(JSON.stringify(body)) };
    },
    console: { error: (...parts) => errors.push(parts.join(' ')), log() {} },
    AudioContext: class {
      constructor() { this.currentTime = 0; this.destination = {}; }
      createGain() {
        return { gain: { value: 0, linearRampToValueAtTime() {} }, connect: (next) => next };
      }
      createMediaElementSource() { return { connect: (next) => next }; }
      createMediaStreamDestination() { return { stream: { getAudioTracks: () => [] } }; }
    },
    MediaRecorder: class {
      static isTypeSupported() { return true; }
      constructor() { this.state = 'inactive'; }
      start() { this.state = 'recording'; recordings += 1; }
      stop() { this.state = 'inactive'; if (this.onstop) this.onstop(); }
    },
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  // The page loads the UI-language lookup before the player (design §13.2).
  vm.runInContext(fs.readFileSync(I18N_PATH, 'utf8'), sandbox);
  vm.runInContext(fs.readFileSync(PLAYER_PATH, 'utf8'), sandbox);
  sandbox.feedNotes = { all: () => [], open() {}, seek() {} };

  const settle = () => new Promise((resolve) => setImmediate(resolve));

  const wait = async (ms) => {
    const until = now + ms;
    for (;;) {
      const due = timers.filter((timer) => timer.at <= until).sort((a, b) => a.at - b.at)[0];
      if (!due) break;
      timers = timers.filter((timer) => timer !== due);
      now = due.at;
      due.run();
      await settle();
    }
    now = until;
    await settle();
  };

  const run = async (seconds) => {
    for (let i = 0; i < Math.round(seconds * 1000 / FRAME_MS); i++) {
      await wait(FRAME_MS);
      music.tick(FRAME_MS / 1000);
      narration.tick(FRAME_MS / 1000);
      const due = frames;
      frames = [];
      for (const frame of due) frame(now);
    }
  };

  // A browser reports a throw in an event listener and carries on, and so does this.
  const fire = async (listener, event) => {
    try { await listener(event); } catch (error) { errors.push(String(error)); }
  };
  const press = (listener, event) => { fire(listener, event); return settle(); };

  const h = {
    run, wait, errors,
    uTime: () => uTime,
    draws: () => draws,
    plays: () => music.plays + narration.plays,
    recordings: () => recordings,
    label: () => playLabel.textContent,
    click: () => press(start.listeners.click),
    download: () => press(download.listeners.click),
    space: () => press(keydown, { key: ' ', target: {}, preventDefault() {} }),
    arrow: () => press(keydown, { key: 'ArrowRight', target: {}, preventDefault() {} }),
    escape: () => sandbox.feedFilm.escape(),
    release: async () => {
      releaseTimeline();
      imageMode = 'load';
      for (const load of heldImages.splice(0)) load();
      await settle();
    },
    // The picture clock just after a Play, then two seconds later.
    sample: async () => {
      await run(0.1);
      const first = uTime;
      await run(2);
      return { first, later: uTime, plays: music.plays + narration.plays };
    },
  };
  await settle();
  return h;
}
"""


def _player(scenario: str) -> dict:
    """Run `scenario`, the body of an async function with `boot` in scope; it returns JSON."""
    constants = (f"const PLAYER_PATH = {json.dumps(str(PLAYER))};\n"
                 f"const I18N_PATH = {json.dumps(str(PLAYER.parent / 'i18n.js'))};\n"
                 f"const FILM_SECONDS = {FILM_SECONDS};\nconst PLAY = {json.dumps(PLAY)};\n")
    script = (f"{constants}{HARNESS}\n(async () => {{\n{scenario}\n}})()"
              ".then((out) => console.log(JSON.stringify(out)))"
              ".catch((error) => { console.error(error); process.exit(1); });")
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60,
                          check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _assert_picture_runs_from(out: dict, seconds: float) -> None:
    assert out["first"] == pytest.approx(seconds + 0.1, abs=0.05)
    assert out["later"] == pytest.approx(seconds + 2.1, abs=0.05)


@pytest.mark.parametrize("idle", [5, 60])
def test_play_after_idling_on_the_title_card_starts_the_picture_at_zero(idle):
    out = _player(f"""
      const h = await boot();
      await h.run({idle});
      await h.click();
      return h.sample();
    """)
    _assert_picture_runs_from(out, 0)


def test_play_after_the_end_restarts_the_picture_at_zero():
    out = _player(f"""
      const h = await boot();
      await h.click();
      await h.run({FILM_SECONDS + 1});
      const ended_at = h.uTime();
      await h.click();
      return {{ ended_at, ...await h.sample() }};
    """)
    assert out["ended_at"] == pytest.approx(FILM_SECONDS)
    _assert_picture_runs_from(out, 0)


@pytest.mark.parametrize("pause", [8, 40])
def test_resume_continues_the_picture_from_the_paused_frame(pause):
    out = _player(f"""
      const h = await boot();
      await h.click();
      await h.run(10);
      await h.space();
      await h.run({pause});
      await h.space();
      return h.sample();
    """)
    _assert_picture_runs_from(out, 10)


def test_play_after_esc_and_an_idle_starts_the_picture_at_zero():
    out = _player("""
      const h = await boot();
      await h.click();
      await h.run(10);
      h.escape();
      await h.run(50);
      await h.click();
      return h.sample();
    """)
    _assert_picture_runs_from(out, 0)


@pytest.mark.parametrize("held", ["timeline", "image"])
@pytest.mark.parametrize("press", ["click", "space", "download"])
def test_a_press_before_ready_starts_nothing_then_or_when_ready_arrives(press, held):
    out = _player(f"""
      const h = await boot({{ held: '{held}' }});
      await h.{press}();
      const plays_while_held = h.plays();
      await h.release();
      await h.run(1);
      return {{
        plays_while_held, plays_after_ready: h.plays(), recordings: h.recordings(),
        errors: h.errors,
      }};
    """)
    assert out == {"plays_while_held": 0, "plays_after_ready": 0, "recordings": 0, "errors": []}


@pytest.mark.parametrize("held", ["timeline", "image"])
@pytest.mark.parametrize("press", ["click", "download"])
def test_a_click_before_ready_says_loading_until_ready(press, held):
    out = _player(f"""
      const h = await boot({{ held: '{held}' }});
      await h.{press}();
      const waiting = h.label();
      await h.release();
      return {{ waiting, ready: h.label() }};
    """)
    assert out == {"waiting": LOADING, "ready": PLAY}


def test_an_arrow_key_before_ready_does_not_move_the_film():
    out = _player("""
      const h = await boot({ held: 'image' });
      await h.arrow();
      await h.release();
      await h.click();
      return h.sample();
    """)
    _assert_picture_runs_from(out, 0)


def test_play_is_refused_just_before_the_deadline_of_an_image_that_never_finishes():
    out = _player(f"""
      const h = await boot({{ held: 'image' }});
      await h.wait({BOTH_IMAGE_WAITS_MS - 1});
      await h.click();
      return {{ plays: h.plays(), label: h.label() }};
    """)
    assert out == {"plays": 0, "label": LOADING}


def test_play_runs_at_the_deadline_of_an_image_that_never_finishes():
    out = _player(f"""
      const h = await boot({{ held: 'image' }});
      await h.wait({BOTH_IMAGE_WAITS_MS});
      await h.click();
      return h.sample();
    """)
    assert out["plays"] == BOTH_TRACKS
    _assert_picture_runs_from(out, 0)


def test_a_deadline_passing_starts_no_audio():
    out = _player(f"""
      const h = await boot({{ held: 'image' }});
      await h.wait({BOTH_IMAGE_WAITS_MS});
      await h.run(1);
      return {{ plays: h.plays() }};
    """)
    assert out == {"plays": 0}


def test_play_runs_when_the_first_image_fails_to_load():
    out = _player("""
      const h = await boot({ images: 'error' });
      await h.click();
      return h.sample();
    """)
    assert out["plays"] == BOTH_TRACKS
    _assert_picture_runs_from(out, 0)


def test_the_first_image_arriving_starts_no_audio():
    out = _player("""
      const h = await boot({ held: 'image' });
      await h.release();
      await h.run(1);
      return { plays: h.plays(), draws: h.draws() };
    """)
    assert out["plays"] == 0
    assert out["draws"] > 0


@pytest.mark.parametrize("film", ["unreachable", "empty"])
def test_a_film_that_cannot_load_keeps_play_on_its_own_label(film):
    out = _player(f"""
      const h = await boot({{ film: '{film}' }});
      await h.click();
      return {{ label: h.label(), plays: h.plays() }};
    """)
    assert out == {"label": PLAY, "plays": 0}


HARNESS_controls = r"""
const fs = require('fs');
const vm = require('vm');

const FRAME_MS = 16;
const shot = (at, photo_id) => ({
  at, seconds: 10, photo_id, line: '', grade: 'neutral', transition: 'cut',
  transition_seconds: 0,
  move: { ease: 'linear', scale_from: 1, scale_to: 1.1, x_from: 0, x_to: 0, y_from: 0, y_to: 0 },
});
const TIMELINE = {
  seconds: FILM_SECONDS,
  shots: [shot(0, 1), shot(10, 2), shot(20, 3)],
  grades: { neutral: { lift: [0, 0, 0], gamma: [1, 1, 1], gain: [1, 1, 1] } },
};

class Track {
  constructor(seconds) {
    this.seconds = seconds; this.time = 0; this.paused = true; this.ended = false;
    this.plays = 0; this.readyState = 4;
  }
  get currentTime() { return this.time; }
  set currentTime(value) { this.time = Math.min(value, this.seconds); this.ended = false; }
  play() {
    if (this.ended) { this.time = 0; this.ended = false; }
    this.plays += 1; this.paused = false;
    return Promise.resolve();
  }
  pause() { this.paused = true; }
  addEventListener() {}
  removeEventListener() {}
  tick(seconds) {
    if (this.paused) return;
    this.time += seconds;
    if (this.time >= this.seconds) { this.time = this.seconds; this.paused = true; this.ended = true; }
  }
}

const classList = () => {
  const names = new Set();
  return {
    add: (...added) => added.forEach((name) => names.add(name)),
    remove: (...removed) => removed.forEach((name) => names.delete(name)),
    contains: (name) => names.has(name),
    toggle: (name, force) => {
      const on = force === undefined ? !names.has(name) : Boolean(force);
      if (on) names.add(name); else names.delete(name);
      return on;
    },
  };
};

class FakeElement {}
class FakeHTMLElement extends FakeElement {}

const element = (children = {}) => Object.assign(new FakeHTMLElement(), {
  textContent: '', offsetWidth: 1, listeners: {}, classList: classList(),
  addEventListener(name, listener) { this.listeners[name] = listener; },
  querySelector: (selector) => children[selector] ?? null,
});

async function boot() {
  let now = 0, uTime = null, nextTimer = 1;
  let frames = [], timers = [];
  const errors = [];
  const documentListeners = {}, windowListeners = {};
  const listen = (store) => (name, listener) => { (store[name] ||= []).push(listener); };

  const gl = new Proxy({}, { get(_, name) {
    if (name === 'getShaderParameter' || name === 'getProgramParameter') return () => true;
    if (name === 'getUniformLocation') return (_program, uniform) => uniform;
    if (name === 'getAttribLocation') return () => 0;
    if (name === 'uniform1f') {
      return (location, value) => { if (location === 'uTime') uTime = value; };
    }
    return () => ({});
  } });

  const playLabel = element();
  const start = element({ '.feed-start-play': playLabel });
  const download = element({ '.feed-download-text': element() });
  const head = element();
  const music = new Track(FILM_SECONDS);
  const narration = new Track(FILM_SECONDS - 4);
  const elements = {
    start, download, music, narration, 'feed-text': element(),
    stage: { getContext: () => gl, captureStream: () => ({ addTrack() {} }), width: 1, height: 1 },
  };
  const target = (inHead) => Object.assign(new FakeHTMLElement(), {
    tagName: inHead ? 'BUTTON' : 'CANVAS',
    closest: (selector) => (inHead && selector.includes('feed-head') ? head : null),
  });

  class FakeImage {
    set src(_url) {
      queueMicrotask(() => {
        this.naturalWidth = 1600; this.naturalHeight = 1200;
        if (this.onload) this.onload();
      });
    }
  }

  const body = { dataset: { key: 'memory-0', lang: 'en' }, classList: classList() };
  const sandbox = {
    document: {
      body,
      getElementById: (id) => elements[id] ?? null,
      addEventListener: listen(documentListeners),
      removeEventListener(name, listener) {
        documentListeners[name] = (documentListeners[name] || []).filter((l) => l !== listener);
      },
    },
    Image: FakeImage,
    Element: FakeElement,
    HTMLElement: FakeHTMLElement,
    performance: { now: () => now },
    requestAnimationFrame: (frame) => { frames.push(frame); },
    setTimeout: (run, ms = 0) => {
      timers.push({ id: nextTimer, at: now + ms, run });
      return nextTimer++;
    },
    clearTimeout: (id) => { timers = timers.filter((timer) => timer.id !== id); },
    addEventListener: listen(windowListeners),
    removeEventListener(name, listener) {
      windowListeners[name] = (windowListeners[name] || []).filter((l) => l !== listener);
    },
    devicePixelRatio: 1, innerWidth: 1600, innerHeight: 900,
    fetch: async () => ({ json: async () => JSON.parse(JSON.stringify(TIMELINE)) }),
    console: { error: (...parts) => errors.push(parts.join(' ')), log() {} },
    AudioContext: class {
      constructor() { this.currentTime = 0; this.destination = {}; }
      createGain() {
        return { gain: { value: 0, linearRampToValueAtTime() {} }, connect: (next) => next };
      }
      createMediaElementSource() { return { connect: (next) => next }; }
      createMediaStreamDestination() { return { stream: { getAudioTracks: () => [] } }; }
    },
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(I18N_PATH, 'utf8'), sandbox);
  vm.runInContext(fs.readFileSync(PLAYER_PATH, 'utf8'), sandbox);
  sandbox.feedNotes = { all: () => [], open() {}, seek() {} };

  const settle = () => new Promise((resolve) => setImmediate(resolve));

  const wait = async (ms) => {
    const until = now + ms;
    for (;;) {
      const due = timers.filter((timer) => timer.at <= until).sort((a, b) => a.at - b.at)[0];
      if (!due) break;
      timers = timers.filter((timer) => timer !== due);
      now = due.at;
      due.run();
      await settle();
    }
    now = until;
    await settle();
  };

  const run = async (seconds) => {
    for (let i = 0; i < Math.round(seconds * 1000 / FRAME_MS); i++) {
      await wait(FRAME_MS);
      music.tick(FRAME_MS / 1000);
      narration.tick(FRAME_MS / 1000);
      const due = frames;
      frames = [];
      for (const frame of due) frame(now);
    }
  };

  const fire = async (listener, event) => {
    try { await listener(event); } catch (error) { errors.push(String(error)); }
  };
  const dispatch = async (name, event) => {
    for (const listener of [...(documentListeners[name] || []), ...(windowListeners[name] || [])]) {
      fire(listener, event);
    }
    await settle();
  };
  const event = (type, extra) => ({
    type, target: target(false), preventDefault() {}, stopPropagation() {}, ...extra,
  });
  const key = (name) => dispatch('keydown', event('keydown', { key: name }));

  const h = {
    run, errors,
    uTime: () => uTime,
    idle: () => body.classList.contains('is-idle'),
    playing: () => body.classList.contains('is-playing'),
    paused: () => body.classList.contains('is-paused'),
    titleCard: () => !start.classList.contains('is-hidden'),
    musicPaused: () => music.paused,
    click: async () => { fire(start.listeners.click); await settle(); },
    move: (inHead = false) => dispatch('pointermove', event('pointermove', { target: target(inHead) })),
    tap: () => dispatch('pointerdown', event('pointerdown')),
    key,
    escape: async () => {
      await key('Escape');
      const handled = sandbox.feedFilm.escape();
      await settle();
      return handled;
    },
  };
  await settle();
  return h;
}
"""


def _player_controls(scenario: str) -> dict:
    """Run `scenario`, the body of an async function with `boot` in scope; it returns JSON."""
    constants = (
        f"const PLAYER_PATH = {json.dumps(str(PLAYER))};\n"
        f"const I18N_PATH = {json.dumps(str(PLAYER.parent / 'i18n.js'))};\n"
        f"const FILM_SECONDS = {FILM_SECONDS};\n"
    )
    script = (
        f"{constants}{HARNESS_controls}\n(async () => {{\n{scenario}\n}})()"
        ".then((out) => console.log(JSON.stringify(out)))"
        ".catch((error) => { console.error(error); process.exit(1); });"
    )
    done = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_playing_film_marks_the_page_idle_after_two_and_a_half_seconds():
    out = _player_controls("""
      const h = await boot();
      await h.click();
      await h.run(3);
      return { playing: h.playing(), idle: h.idle(), errors: h.errors };
    """)
    assert out == {"playing": True, "idle": True, "errors": []}


def test_the_idle_mark_waits_the_full_two_and_a_half_seconds():
    out = _player_controls("""
      const h = await boot();
      await h.click();
      await h.run(2.4);
      const early = h.idle();
      await h.run(0.2);
      return { early, late: h.idle() };
    """)
    assert out == {"early": False, "late": True}


def test_a_resumed_film_hides_the_row_again_after_the_idle_time():
    out = _player_controls("""
      const h = await boot();
      await h.click();
      await h.run(3);
      await h.key(' ');
      await h.run(5);
      await h.key(' ');
      await h.run(2.4);
      const early = h.idle();
      await h.run(0.2);
      return { playing: h.playing(), early, late: h.idle() };
    """)
    assert out == {"playing": True, "early": False, "late": True}


def test_a_pointer_move_shows_the_row_until_the_next_idle_time():
    out = _player_controls("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      await h.move();
      const woken = h.idle();
      await h.run(2.4);
      const early = h.idle();
      await h.run(0.2);
      return { before, woken, early, late: h.idle() };
    """)
    assert out == {"before": True, "woken": False, "early": False, "late": True}


@pytest.mark.parametrize(
    "wake", [pytest.param("h.tap()", id="tap"), pytest.param("h.key('Tab')", id="tab")]
)
def test_a_press_or_tab_shows_the_hidden_row(wake):
    out = _player_controls(f"""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      await {wake};
      return {{ before, woken: h.idle() }};
    """)
    assert out == {"before": True, "woken": False}


def test_a_key_other_than_tab_leaves_the_row_hidden():
    out = _player_controls("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      await h.key('a');
      return { before, after: h.idle() };
    """)
    assert out == {"before": True, "after": True}


def test_the_row_stays_while_the_pointer_is_over_a_header_control():
    out = _player_controls("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      await h.move(true);
      const over = h.idle();
      await h.run(10);
      const stayed = h.idle();
      await h.move(false);
      await h.run(2.6);
      return { before, over, stayed, left: h.idle() };
    """)
    assert out == {"before": True, "over": False, "stayed": False, "left": True}


def test_a_pause_shows_the_row_and_stops_idle_hiding():
    out = _player_controls("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      await h.key(' ');
      const paused = h.paused() && !h.playing();
      const shown = h.idle();
      await h.run(10);
      return { before, paused, shown, later: h.idle() };
    """)
    assert out == {"before": True, "paused": True, "shown": False, "later": False}


def test_the_end_of_the_film_shows_the_row_and_stops_idle_hiding():
    out = _player_controls(f"""
      const h = await boot();
      await h.click();
      await h.run(5);
      const during = h.idle();
      await h.run({FILM_SECONDS});
      const ended = !h.playing() && h.titleCard();
      const shown = h.idle();
      await h.run(10);
      return {{ during, ended, shown, later: h.idle() }};
    """)
    assert out == {"during": True, "ended": True, "shown": False, "later": False}


def test_esc_to_the_title_card_shows_the_row_and_stops_idle_hiding():
    out = _player_controls("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      await h.escape();
      const shown = h.idle();
      await h.run(10);
      return { before, shown, later: h.idle() };
    """)
    assert out == {"before": True, "shown": False, "later": False}


def test_the_arrow_key_steps_the_film_while_the_row_is_hidden():
    out = _player_controls("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      await h.key('ArrowRight');
      await h.run(0.1);
      return { before, at: h.uTime() };
    """)
    stepped = {"before": out["before"], "at_second_shot": 10 <= out["at"] < 10.5}
    assert stepped == {"before": True, "at_second_shot": True}, out


def test_space_pauses_the_film_while_the_row_is_hidden():
    out = _player_controls("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      await h.key(' ');
      const stopped = h.uTime();
      await h.run(1);
      return { before, music_paused: h.musicPaused(), frozen: h.uTime() === stopped };
    """)
    assert out == {"before": True, "music_paused": True, "frozen": True}


def test_esc_returns_to_the_title_card_while_the_row_is_hidden():
    out = _player_controls("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      const handled = await h.escape();
      return { before, handled, title_card: h.titleCard() && !h.playing() && !h.paused() };
    """)
    assert out == {"before": True, "handled": True, "title_card": True}


PAUSE_ELEMENT = "  const pauseButton = Object.assign(element(), { blur() {} });\n"


ELEMENTS = "  const elements = {\n    start, download,"


HELPERS = "    click: async () =>"


def _harness() -> str:
    assert HARNESS_controls.count(ELEMENTS) == 1 and HARNESS_controls.count(HELPERS) == 1
    return HARNESS_controls.replace(
        ELEMENTS, f"{PAUSE_ELEMENT}  const elements = {{\n    pause: pauseButton, start, download,"
    ).replace(
        HELPERS,
        "    pauseClick: async () => { fire(pauseButton.listeners.click); await settle(); },\n"
        "    narrationPaused: () => narration.paused,\n"
        f"{HELPERS}",
    )


def _pause_player(scenario: str) -> dict:
    constants = (
        f"const PLAYER_PATH = {json.dumps(str(PLAYER))};\n"
        f"const I18N_PATH = {json.dumps(str(PLAYER.parent / 'i18n.js'))};\n"
        f"const FILM_SECONDS = {FILM_SECONDS};\n"
    )
    script = (
        f"{constants}{_harness()}\n(async () => {{\n{scenario}\n}})()"
        ".then((out) => console.log(JSON.stringify(out)))"
        ".catch((error) => { console.error(error); process.exit(1); });"
    )
    done = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_click_on_pause_stops_the_picture_and_both_tracks():
    out = _pause_player("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = { playing: h.playing(), paused: h.paused() };
      await h.pauseClick();
      const stopped = h.uTime();
      await h.run(1);
      return {
        before,
        playing: h.playing(), paused: h.paused(),
        music_paused: h.musicPaused(), narration_paused: h.narrationPaused(),
        frozen: h.uTime() === stopped, errors: h.errors,
      };
    """)
    assert out == {
        "before": {"playing": True, "paused": False},
        "playing": False,
        "paused": True,
        "music_paused": True,
        "narration_paused": True,
        "frozen": True,
        "errors": [],
    }


def test_a_film_paused_by_the_button_resumes_from_the_overlay():
    out = _pause_player("""
      const h = await boot();
      await h.click();
      await h.run(3);
      await h.pauseClick();
      await h.click();
      await h.run(1);
      return {
        playing: h.playing(), music_paused: h.musicPaused(),
        narration_paused: h.narrationPaused(),
      };
    """)
    assert out == {"playing": True, "music_paused": False, "narration_paused": False}
