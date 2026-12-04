"""TECH-74 — the film's controls leave the picture during playback (design §11.1, §11.3).

The style tests resolve the served `feed.css` against the served ready page: each rule
that matches an element competes by importance, specificity and order, `display: none`
hides the subtree, opacity multiplies down the tree and `pointer-events` inherits. The
player tests run the real `feed-gl.js` under node with a virtual clock.
"""

import json
import pathlib
import re
import subprocess
from dataclasses import dataclass, field
from functools import cache
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient

from albums.memory_store import Memory, replace_memories
from config import Settings
from tests.factories import add_photo
from tests.test_web_feed import FakeModels
from web.app import create_app

PLAYER = pathlib.Path(__file__).parent.parent / "web" / "static" / "feed-gl.js"

FILM_SECONDS = 30
PLAYING = "is-playing"
IDLE = "is-idle"
EXPORTING = "is-exporting"
HIDDEN = {"opacity": 0.0, "pointer-events": "none"}
SHOWN = {"opacity": 1.0, "pointer-events": "auto"}
ACTION_ROW = ("feed-lang", "feed-download", "feed-close", "feed-busy")
VIEWPORT_PX = 1600
REM_PX = 16
VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "source",
    "track",
    "wbr",
}
STATE_PSEUDOS = {
    "hover",
    "focus",
    "focus-visible",
    "focus-within",
    "active",
    "visited",
    "checked",
    "target",
}
CLEAR_BACKGROUNDS = {"none", "transparent", "initial", "unset"}


@dataclass(eq=False)
class Node:
    tag: str
    attrs: dict[str, str]
    parent: "Node | None" = field(repr=False)
    children: list["Node"] = field(default_factory=list, repr=False)

    @property
    def classes(self) -> set[str]:
        return set(self.attrs.get("class", "").split())

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()

    def find(self, name: str) -> "Node":
        return next(node for node in self.walk() if name in node.classes)


class _Tree(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#document", {}, None)
        self.open = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, {name: value or "" for name, value in attrs}, self.open[-1])
        self.open[-1].children.append(node)
        if tag not in VOID_TAGS:
            self.open.append(node)

    def handle_startendtag(self, tag, attrs):
        self.open[-1].children.append(
            Node(tag, {name: value or "" for name, value in attrs}, self.open[-1])
        )

    def handle_endtag(self, tag):
        for depth in range(len(self.open) - 1, 0, -1):
            if self.open[depth].tag == tag:
                del self.open[depth:]
                return


@dataclass(frozen=True)
class Declaration:
    prop: str
    value: str
    important: bool
    order: int


@dataclass(frozen=True)
class Rule:
    selectors: tuple[str, ...]
    declarations: tuple[Declaration, ...]


def _closing(text: str, opening: int) -> int:
    pair = {"{": "}", "(": ")"}[text[opening]]
    depth = 0
    for at in range(opening, len(text)):
        if text[at] == text[opening]:
            depth += 1
        elif text[at] == pair:
            depth -= 1
            if depth == 0:
                return at
    raise AssertionError(f"unbalanced {text[opening]!r} in {text[opening : opening + 80]!r}")


def _split_top(text: str, sep: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for at, char in enumerate(text):
        depth += char in "([" or -(char in ")]")
        if depth == 0 and char == sep:
            parts.append(text[start:at].strip())
            start = at + 1
    parts.append(text[start:].strip())
    return [part for part in parts if part]


def _px(value: str) -> float:
    number = float(re.match(r"[\d.]+", value).group())
    return number * REM_PX if value.endswith(("rem", "em")) else number


def _media_applies(prelude: str) -> bool:
    for query in _split_top(prelude.removeprefix("@media"), ","):
        features = re.findall(r"\(\s*([\w-]+)\s*:\s*([^)]+?)\s*\)", query)
        if all(_feature_applies(name, value) for name, value in features):
            return True
    return False


def _feature_applies(name: str, value: str) -> bool:
    if name == "max-width":
        return VIEWPORT_PX <= _px(value)
    if name == "min-width":
        return VIEWPORT_PX >= _px(value)
    return (name, value) in {
        ("hover", "hover"),
        ("pointer", "fine"),
        ("prefers-reduced-motion", "no-preference"),
    }


def _rules(css: str) -> list[Rule]:
    rules: list[Rule] = []
    _read_block(re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL), rules, [0])
    return rules


def _read_block(text: str, rules: list[Rule], counter: list[int]) -> None:
    at = 0
    while (opening := text.find("{", at)) >= 0:
        prelude = text[at:opening].strip()
        closing = _closing(text, opening)
        inner = text[opening + 1 : closing]
        if prelude.startswith("@supports") or (
            prelude.startswith("@media") and _media_applies(prelude)
        ):
            _read_block(inner, rules, counter)
        elif not prelude.startswith("@"):
            declarations = []
            for line in _split_top(inner, ";"):
                prop, _, value = line.partition(":")
                important = "!important" in value
                counter[0] += 1
                declarations.append(
                    Declaration(
                        prop.strip().lower(),
                        value.replace("!important", "").strip(),
                        important,
                        counter[0],
                    )
                )
            rules.append(Rule(tuple(_split_top(prelude, ",")), tuple(declarations)))
        at = closing + 1


@cache
def _complex(selector: str) -> tuple[tuple[str, str], ...]:
    parts, buffer, pending, depth = [], "", None, 0
    for char in selector.strip():
        depth += char in "([" or -(char in ")]")
        if depth == 0 and char in " >+~":
            if buffer:
                parts.append((pending or " ", buffer))
                buffer, pending = "", None
            pending = char if char != " " else pending or " "
            continue
        buffer += char
    if buffer:
        parts.append((pending or " ", buffer))
    return tuple(parts)


@cache
def _simple(compound: str) -> tuple[tuple[str, str, str | None], ...]:
    out, at = [], 0
    while at < len(compound):
        char = compound[at]
        if char == "*":
            at += 1
            continue
        if char == "[":
            end = compound.index("]", at)
            out.append(("[", compound[at + 1 : end], None))
            at = end + 1
            continue
        kind = "tag"
        if char in ".#":
            kind, at = char, at + 1
        elif char == ":":
            kind = "::" if compound.startswith("::", at) else ":"
            at += len(kind)
        name = re.match(r"-?[\w-]+", compound[at:])
        assert name, f"selector not modelled: {compound!r}"
        at += len(name.group())
        argument = None
        if at < len(compound) and compound[at] == "(":
            end = _closing(compound, at)
            argument, at = compound[at + 1 : end], end + 1
        out.append((kind, name.group().lower() if kind == "tag" else name.group(), argument))
    return tuple(out)


def _attribute_matches(node: Node, condition: str) -> bool:
    name, operator, wanted = re.match(r"\s*([\w-]+)\s*(=)?\s*(.*?)\s*$", condition).groups()
    assert operator or not wanted, f"attribute selector not modelled: [{condition}]"
    if not operator:
        return name in node.attrs
    return node.attrs.get(name) == wanted.strip("\"'")


def _element_siblings(node: Node) -> list[Node]:
    return [] if node.parent is None else [n for n in node.parent.children if n.tag != "#text"]


def _pseudo_matches(node: Node, name: str, argument: str | None, scope: Node | None) -> bool:
    if name == "not":
        return not any(_matches(node, s, scope) for s in _split_top(argument, ","))
    if name in ("is", "where"):
        return any(_matches(node, s, scope) for s in _split_top(argument, ","))
    if name == "has":
        return any(_has(node, relative) for relative in _split_top(argument, ","))
    if name == "scope":
        return node is scope
    if name in ("first-child", "last-child", "only-child"):
        siblings = _element_siblings(node)
        return {
            "first-child": siblings[:1] == [node],
            "last-child": siblings[-1:] == [node],
            "only-child": siblings == [node],
        }[name]
    if name == "disabled":
        return "disabled" in node.attrs
    assert name in STATE_PSEUDOS, f"pseudo-class not modelled: :{name}"
    return False


def _compound_matches(node: Node, compound: str, scope: Node | None) -> bool:
    for kind, name, argument in _simple(compound):
        if kind == "::":
            return False
        if kind == "tag" and node.tag != name:
            return False
        if kind == "." and name not in node.classes:
            return False
        if kind == "#" and node.attrs.get("id") != name:
            return False
        if kind == "[" and not _attribute_matches(node, name):
            return False
        if kind == ":" and not _pseudo_matches(node, name, argument, scope):
            return False
    return True


def _matches_from(
    node: Node, parts: tuple[tuple[str, str], ...], k: int, scope: Node | None
) -> bool:
    if not _compound_matches(node, parts[k][1], scope):
        return False
    if k == 0:
        return True
    combinator = parts[k][0]
    if combinator == ">":
        return node.parent is not None and _matches_from(node.parent, parts, k - 1, scope)
    if combinator == " ":
        ancestor = node.parent
        while ancestor is not None:
            if _matches_from(ancestor, parts, k - 1, scope):
                return True
            ancestor = ancestor.parent
        return False
    siblings = _element_siblings(node)
    if node not in siblings:
        return False
    before = siblings[: siblings.index(node)]
    if combinator == "+":
        return bool(before) and _matches_from(before[-1], parts, k - 1, scope)
    return any(_matches_from(sibling, parts, k - 1, scope) for sibling in before)


def _matches(node: Node, selector: str, scope: Node | None = None) -> bool:
    parts = _complex(selector)
    return _matches_from(node, parts, len(parts) - 1, scope)


def _has(node: Node, relative: str) -> bool:
    parts = _complex(relative)
    anchored = ((" ", ":scope"), *parts)
    root = node
    while root.parent is not None:
        root = root.parent
    return any(
        _matches_from(candidate, anchored, len(anchored) - 1, node)
        for candidate in root.walk()
        if candidate is not node
    )


@cache
def _specificity(selector: str) -> tuple[int, int, int]:
    ids = classes = types = 0
    for _, compound in _complex(selector):
        for kind, name, argument in _simple(compound):
            if kind == "#":
                ids += 1
            elif kind in (".", "["):
                classes += 1
            elif kind in ("tag", "::"):
                types += 1
            elif name in ("not", "is", "has"):
                inner = max(_specificity(s) for s in _split_top(argument, ","))
                ids, classes, types = ids + inner[0], classes + inner[1], types + inner[2]
            elif name != "where":
                classes += 1
    return ids, classes, types


class Page:
    def __init__(self, html: str, css: str) -> None:
        self.html = html
        self.rules = _rules(css)

    def dom(self, *states: str, stale: bool = False) -> Node:
        html = self.html
        if 'class="feed-busy"' not in html:
            html = html.replace("</header>", '</header><p class="feed-busy">busy</p>', 1)
        tree = _Tree()
        tree.feed(html)
        body = next(node for node in tree.root.walk() if node.tag == "body")
        body.attrs["class"] = " ".join(["feed-body", *states])
        if stale:
            submit = _submit(tree.root)
            submit.attrs["class"] = f"{submit.attrs.get('class', '')} is-stale".strip()
        return tree.root

    def cascaded(self, node: Node, *props: str) -> str | None:
        best: tuple | None = None
        for rule in self.rules:
            matching = [_specificity(s) for s in rule.selectors if _matches(node, s)]
            if not matching:
                continue
            for declaration in rule.declarations:
                if declaration.prop in props:
                    rank = (declaration.important, max(matching), declaration.order)
                    if best is None or rank > best[0]:
                        best = (rank, declaration.value)
        return None if best is None else best[1]

    def rendered(self, node: Node) -> bool:
        current: Node | None = node
        while current is not None and current.tag != "#document":
            display = self.cascaded(current, "display")
            if display is None and (
                "hidden" in current.attrs or current.attrs.get("type") == "hidden"
            ):
                display = "none"
            if display == "none":
                return False
            current = current.parent
        return True

    def opacity(self, node: Node) -> float:
        product = 1.0
        current: Node | None = node
        while current is not None:
            value = self.cascaded(current, "opacity")
            if value is not None:
                product *= float(value[:-1]) / 100 if value.endswith("%") else float(value)
            current = current.parent
        return round(product, 4)

    def pointer_events(self, node: Node) -> str:
        current: Node | None = node
        while current is not None:
            value = self.cascaded(current, "pointer-events")
            if value is not None and value != "inherit":
                return value
            current = current.parent
        return "auto"

    def look(self, node: Node) -> dict:
        return {"opacity": self.opacity(node), "pointer-events": self.pointer_events(node)}


def _submit(root: Node) -> Node:
    form = root.find("feed-regen")
    return next(
        node for node in form.walk() if node.tag == "button" and node.attrs.get("type") == "submit"
    )


def _clear(background: str | None) -> bool:
    if background is None or background in CLEAR_BACKGROUNDS:
        return True
    alpha = re.fullmatch(
        r"rgba\(\s*[\d.]+\s*,\s*[\d.]+\s*,\s*[\d.]+\s*,\s*([\d.]+)\s*\)", background
    )
    return alpha is not None and float(alpha.group(1)) == 0


@pytest.fixture(scope="module")
def page(tmp_path_factory) -> Page:
    settings = Settings(
        data_dir=tmp_path_factory.mktemp("feed"),
        use_fake_embedder=True,
        use_fake_inference=True,
        models_base_url="http://models.invalid:9000",
        require_login=False,
    )
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Settings, "build_models_client", lambda self: FakeModels())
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
        with TestClient(app) as client:
            client.post("/feed/memory-0/prepare", follow_redirects=False)
            client.app.state.await_feed_build()
            html = client.get("/feed/memory-0").text
            css = client.get("/static/feed.css").text
    assert re.search(r'class="feed-settings[\s"]', html)
    return Page(html, css)


def _row_looks(page: Page, *states: str) -> dict[str, dict]:
    dom = page.dom(*states)
    return {name: page.look(dom.find(name)) for name in ACTION_ROW}


def test_the_settings_region_is_not_displayed_while_the_film_plays(page):
    dom = page.dom(PLAYING)
    assert not page.rendered(dom.find("feed-settings"))


def test_the_idle_action_row_is_invisible(page):
    looks = _row_looks(page, PLAYING, IDLE)
    assert {name: look["opacity"] for name, look in looks.items()} == {
        name: 0.0 for name in ACTION_ROW
    }


def test_a_click_on_the_idle_action_row_does_not_reach_it(page):
    dom = page.dom(PLAYING, IDLE)
    reached = {
        f"{name}/{node.tag}.{'.'.join(sorted(node.classes))}": page.pointer_events(node)
        for name in ACTION_ROW
        for node in dom.find(name).walk()
    }
    assert reached == {label: "none" for label in reached}


def test_the_shown_action_row_during_playback_has_its_normal_look(page):
    def looks(*states: str) -> dict[str, dict]:
        dom = page.dom(*states)
        row = [*dom.find("feed-actions").walk(), dom.find("feed-busy")]
        return {f"{index}:{node.tag}": page.look(node) for index, node in enumerate(row)}

    assert looks(PLAYING) == looks()


def test_an_exporting_download_stays_visible_and_clickable_when_idle(page):
    idle = page.dom(PLAYING, IDLE)
    exporting = page.dom(PLAYING, IDLE, EXPORTING)
    assert {
        "idle": page.look(idle.find("feed-download")),
        "exporting": page.look(exporting.find("feed-download")),
    } == {"idle": HIDDEN, "exporting": SHOWN}


@pytest.mark.parametrize(
    "states", [pytest.param((PLAYING,), id="playing"), pytest.param((PLAYING, IDLE), id="idle")]
)
def test_a_lit_regenerate_shows_alone_while_the_film_plays(page, states):
    dom = page.dom(*states, stale=True)
    settings = dom.find("feed-settings")
    submit = _submit(dom)
    containers = set()
    ancestor = submit.parent
    while ancestor is not settings.parent:
        containers.add(id(ancestor))
        ancestor = ancestor.parent
    inside = {id(node) for node in submit.walk()}
    shown_others = [
        f"{index}:{node.tag}.{'.'.join(sorted(node.classes))}"
        for index, node in enumerate(settings.walk())
        if id(node) not in containers | inside and page.rendered(node)
    ]
    assert {
        "settings": page.rendered(settings),
        "button": page.rendered(submit),
        "button_look": page.look(submit),
        "shown_others": shown_others,
    } == {
        "settings": True,
        "button": True,
        "button_look": SHOWN,
        "shown_others": [],
    }


def test_a_lit_regenerate_has_no_scrim_while_the_film_plays(page):
    dom = page.dom(PLAYING, stale=True)
    background = page.cascaded(dom.find("feed-regen"), "background", "background-color")
    assert _clear(background), background


HARNESS = r"""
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


def _player(scenario: str) -> dict:
    """Run `scenario`, the body of an async function with `boot` in scope; it returns JSON."""
    constants = (
        f"const PLAYER_PATH = {json.dumps(str(PLAYER))};\n"
        f"const I18N_PATH = {json.dumps(str(PLAYER.parent / 'i18n.js'))};\n"
        f"const FILM_SECONDS = {FILM_SECONDS};\n"
    )
    script = (
        f"{constants}{HARNESS}\n(async () => {{\n{scenario}\n}})()"
        ".then((out) => console.log(JSON.stringify(out)))"
        ".catch((error) => { console.error(error); process.exit(1); });"
    )
    done = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_playing_film_marks_the_page_idle_after_two_and_a_half_seconds():
    out = _player("""
      const h = await boot();
      await h.click();
      await h.run(3);
      return { playing: h.playing(), idle: h.idle(), errors: h.errors };
    """)
    assert out == {"playing": True, "idle": True, "errors": []}


def test_the_idle_mark_waits_the_full_two_and_a_half_seconds():
    out = _player("""
      const h = await boot();
      await h.click();
      await h.run(2.4);
      const early = h.idle();
      await h.run(0.2);
      return { early, late: h.idle() };
    """)
    assert out == {"early": False, "late": True}


def test_a_resumed_film_hides_the_row_again_after_the_idle_time():
    out = _player("""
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
    out = _player("""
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
    out = _player(f"""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      await {wake};
      return {{ before, woken: h.idle() }};
    """)
    assert out == {"before": True, "woken": False}


def test_a_key_other_than_tab_leaves_the_row_hidden():
    out = _player("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      await h.key('a');
      return { before, after: h.idle() };
    """)
    assert out == {"before": True, "after": True}


def test_the_row_stays_while_the_pointer_is_over_a_header_control():
    out = _player("""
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
    out = _player("""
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
    out = _player(f"""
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
    out = _player("""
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
    out = _player("""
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
    out = _player("""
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
    out = _player("""
      const h = await boot();
      await h.click();
      await h.run(3);
      const before = h.idle();
      const handled = await h.escape();
      return { before, handled, title_card: h.titleCard() && !h.playing() && !h.paused() };
    """)
    assert out == {"before": True, "handled": True, "title_card": True}
