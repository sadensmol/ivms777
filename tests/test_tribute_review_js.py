"""TECH-89 review fix B2: `web/static/tribute-review.js` sends Create as a fetch POST that
pushes no history, then goes up one level like Close — history.back() when the review page
was opened from the Tributes grid, else location.replace to the grid — so history stays
[grid, leaf] (CLAUDE.md, design §13.1). A refusal shows its reason and stays. It runs under
node with a fake document."""

import json
import pathlib
import subprocess

import pytest

REVIEW_JS = pathlib.Path(__file__).resolve().parent.parent / "web" / "static" / "tribute-review.js"
NODE_TIMEOUT_S = 30
ORIGIN = "http://app.test"
GRID = "/organize?by=tributes"
REFUSAL = "Choose at least 2 photos."

HARNESS = r"""
const DATA = /* DATA */;
const calls = { back: 0, replace: [], fetch: [], nativeSubmit: 0 };
function listeners() { const all = {}; return {
  all, add(type, fn) { (all[type] = all[type] || []).push(fn); } }; }
function element(extra) {
  const on = listeners();
  return Object.assign({ hidden: false, disabled: false, textContent: '', dataset: {},
    addEventListener: on.add, on: on.all, querySelectorAll: () => [], querySelector: () => null },
    extra);
}
const error = element({ hidden: true });
const create = element({});
const field = element({ value: '', maxLength: 1000, scrollHeight: 40, style: {}, focus() {} });
const form = element({
  action: '/organize/tributes',
  dataset: { min: '2', max: '24' },
  submit() { calls.nativeSubmit += 1; },
  querySelector: (selector) => ({ '.tribute-error': error, '.tribute-create': create })[selector]
    || field,
  querySelectorAll: (selector) => (selector === 'input[name="photo_ids"]:checked'
    ? [{}, {}, {}] : []),
});
const page = element({});
const docOn = listeners();
globalThis.document = {
  referrer: DATA.referrer,
  getElementById: (id) => ({ 'tribute-review-page': page, 'tribute-review': form,
                             'tribute-prompt': field })[id] || null,
  querySelector: () => null,
  addEventListener: docOn.add,
};
globalThis.location = { origin: DATA.origin, replace: (url) => calls.replace.push(url) };
globalThis.history = { back: () => { calls.back += 1; } };
globalThis.FormData = class { constructor() { this.pairs = [['person_id', '1'], ['choice', 'photos']]; }
  [Symbol.iterator]() { return this.pairs[Symbol.iterator](); } };
globalThis.fetch = async (url, options) => {
  calls.fetch.push({ url, method: options.method, redirect: options.redirect,
                     body: String(options.body) });
  if (DATA.answer === 'network') { throw new TypeError('network'); }
  if (DATA.answer === 'redirect') { return { type: 'opaqueredirect', ok: false, status: 0 }; }
  return { type: 'basic', ok: false, status: 422, statusText: 'Unprocessable',
           text: async () => JSON.stringify({ detail: DATA.refusal }) };
};
require('vm').runInThisContext(DATA.code, { filename: 'tribute-review.js' });
const event = { defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
(async () => {
  await form.on.submit[0](event);
  console.log(JSON.stringify({ calls, prevented: event.defaultPrevented,
                               error: error.textContent, errorHidden: error.hidden }));
})();
"""


def _create(*, referrer: str, answer: str) -> dict:
    data = {"referrer": referrer, "origin": ORIGIN, "answer": answer, "refusal": REFUSAL,
            "code": REVIEW_JS.read_text(encoding="utf-8")}
    result = subprocess.run(
        ["node", "-e", HARNESS.replace("/* DATA */", json.dumps(data))],
        capture_output=True, text=True, timeout=NODE_TIMEOUT_S, check=True,
    )
    return json.loads(result.stdout)


def test_create_opened_from_the_grid_posts_once_and_goes_back_to_it():
    out = _create(referrer=f"{ORIGIN}{GRID}", answer="redirect")

    assert out["prevented"] is True
    assert [(call["url"], call["method"], call["redirect"]) for call in out["calls"]["fetch"]] == [
        ("/organize/tributes", "POST", "manual")]
    assert "choice=photos" in out["calls"]["fetch"][0]["body"]
    assert out["calls"]["back"] == 1
    assert out["calls"]["replace"] == []
    assert out["calls"]["nativeSubmit"] == 0


@pytest.mark.parametrize("referrer", ["", "http://elsewhere.test/organize?by=tributes",
                                      f"{ORIGIN}/people"])
def test_create_opened_from_elsewhere_replaces_the_page_with_the_grid(referrer):
    out = _create(referrer=referrer, answer="redirect")

    assert out["calls"]["back"] == 0
    assert out["calls"]["replace"] == [GRID]


def test_a_refused_create_shows_its_reason_and_stays():
    out = _create(referrer=f"{ORIGIN}{GRID}", answer="refused")

    assert out["error"] == REFUSAL and out["errorHidden"] is False
    assert out["calls"]["back"] == 0 and out["calls"]["replace"] == []


def test_a_network_failure_falls_back_to_the_plain_post():
    out = _create(referrer=f"{ORIGIN}{GRID}", answer="network")

    assert out["calls"]["nativeSubmit"] == 1
    assert out["calls"]["back"] == 0 and out["calls"]["replace"] == []


STORY_A = "The summer of the garden hose, when nobody stayed dry."
STORY_B = "Roses, mud and a very proud gardener."
STORY_C = "Every party ends with her laughing the loudest."
STORY_D = "A quiet winter of puzzles."
STORY_E = "The great cookie mystery."
STORY_F = "Snow and sleds."
CARDS = [STORY_A, STORY_B, STORY_C]
MAX_STORY = 1000
LINE_CHARS = 50
LINE_PX = 20
EMPTY_PX = 40

STEP_HARNESS = r"""
const DATA = /* DATA */;
function listeners() { const all = {}; return {
  all, add(type, fn) { (all[type] = all[type] || []).push(fn); } }; }
function element(extra) {
  const on = listeners();
  return Object.assign({ hidden: false, disabled: false, textContent: '', dataset: {}, style: {},
    addEventListener: on.add, on: on.all, querySelectorAll: () => [], querySelector: () => null },
    extra);
}
let checked = DATA.checked;
let focused = false;
const field = element({ id: 'tribute-prompt', name: 'prompt', tagName: 'TEXTAREA', value: '',
  maxLength: DATA.maxStory,
  focus() { focused = true; globalThis.document.activeElement = field; } });
Object.defineProperty(field, 'scrollHeight', { get() {
  return DATA.emptyPx + DATA.linePx * Math.ceil(field.value.length / DATA.lineChars); } });
const count = element({ textContent: `0 / ${DATA.maxStory}` });
const hint = element({ hidden: true });
const error = element({ hidden: true });
const create = element({});
const region = element({ id: 'tribute-stories' });
function card(prompt) {
  const attrs = {};
  const made = element({ tagName: 'BUTTON', dataset: { prompt }, textContent: prompt,
    setAttribute(name, value) { attrs[name] = String(value); },
    getAttribute(name) { return name in attrs ? attrs[name] : null; },
    removeAttribute(name) { delete attrs[name]; },
    closest(selector) {
      return /data-prompt|tribute-story(?![-\w])/.test(selector) ? made : null; } });
  made.attrs = attrs;
  return made;
}
let cards = DATA.cards.map(card);
function one(selector) {
  if (selector.includes('tribute-create-hint')) { return hint; }
  if (selector.includes('tribute-story-count')) { return count; }
  if (selector.includes('textarea') || selector.includes('tribute-prompt')) { return field; }
  if (selector.includes('tribute-error')) { return error; }
  if (selector.includes('tribute-create')) { return create; }
  if (selector.includes('tribute-stories')) { return region; }
  if (/data-prompt|tribute-story(?![-\w])/.test(selector)) { return cards[0] || null; }
  return null;
}
function all(selector) {
  if (selector.includes(':checked')) { return Array.from({ length: checked }, () => ({})); }
  if (/data-prompt|tribute-story(?![-\w])/.test(selector)) { return cards.slice(); }
  if (selector.includes('tribute-count') || selector.includes('tribute-suggest')) { return []; }
  const found = one(selector);
  return found ? [found] : [];
}
const form = element({ id: 'tribute-review', action: '/organize/tributes',
  dataset: { min: '2', max: '24' }, submit() {}, querySelector: one, querySelectorAll: all });
const page = element({ id: 'tribute-review-page', querySelector: one, querySelectorAll: all });
const docOn = listeners();
globalThis.document = {
  referrer: '', activeElement: null, on: docOn.all,
  getElementById: (id) => ({ 'tribute-review-page': page, 'tribute-review': form,
                             'tribute-prompt': field, 'tribute-stories': region })[id] || null,
  querySelector: one, querySelectorAll: all, addEventListener: docOn.add,
};
globalThis.location = { origin: 'http://app.test', replace: () => {} };
globalThis.history = { back: () => {} };
function dispatch(type, target, detail) {
  const event = { type, target, detail: detail || {}, defaultPrevented: false,
    preventDefault() { this.defaultPrevented = true; }, stopPropagation() {} };
  for (const node of [target, form, page, globalThis.document]) {
    for (const fn of (node && node.on && node.on[type]) || []) { fn.call(node, event); }
  }
}
function pressed(made) {
  if ('aria-pressed' in made.attrs) { return made.attrs['aria-pressed'] === 'true'; }
  return made.ariaPressed === true || made.ariaPressed === 'true';
}
function snapshot() {
  return { value: field.value, focused, marked: cards.map(pressed), count: count.textContent,
           height: field.style.height || '', createDisabled: create.disabled,
           hintHidden: hint.hidden };
}
require('vm').runInThisContext(DATA.code, { filename: 'tribute-review.js' });
const out = [];
for (const step of DATA.steps) {
  focused = false;
  if (step.click !== undefined) { dispatch('click', cards[step.click]); }
  if (step.type !== undefined) { field.value = step.type; dispatch('input', field); }
  if (step.swap !== undefined) {
    cards = step.swap.map(card);
    dispatch('htmx:afterSwap', region, { target: region, elt: region });
  }
  if (step.check !== undefined) { checked = step.check; dispatch('change', {}); }
  out.push(snapshot());
}
console.log(JSON.stringify({ steps: out }));
"""


def _steps(steps: list[dict], *, checked: int = 3, cards: list[str] | None = None) -> list[dict]:
    data = {"code": REVIEW_JS.read_text(encoding="utf-8"), "checked": checked,
            "cards": CARDS if cards is None else cards, "steps": steps, "maxStory": MAX_STORY,
            "lineChars": LINE_CHARS, "linePx": LINE_PX, "emptyPx": EMPTY_PX}
    result = subprocess.run(
        ["node", "-e", STEP_HARNESS.replace("/* DATA */", json.dumps(data))],
        capture_output=True, text=True, timeout=NODE_TIMEOUT_S, check=True,
    )
    return json.loads(result.stdout)["steps"]


def _height(text: str) -> str:
    lines = -(-len(text) // LINE_CHARS)
    return f"{EMPTY_PX + LINE_PX * lines}px"


def test_a_story_card_click_fills_and_focuses_the_field_and_marks_only_that_card():
    clicked_b, clicked_c = _steps([{"click": 1}, {"click": 2}])

    assert (clicked_b["value"], clicked_b["focused"]) == (STORY_B, True)
    assert clicked_b["marked"] == [False, True, False]
    assert (clicked_c["value"], clicked_c["focused"]) == (STORY_C, True)
    assert clicked_c["marked"] == [False, False, True]


def test_editing_the_story_away_from_its_card_leaves_no_card_marked():
    clicked, edited = _steps([{"click": 0}, {"type": f"{STORY_A} And the dog."}])

    assert clicked["marked"] == [True, False, False]
    assert edited["marked"] == [False, False, False]


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        pytest.param([{"click": 0}, {"swap": [STORY_D, STORY_A, STORY_E]},
                      {"swap": [STORY_D, STORY_E, STORY_F]}],
                     [[True, False, False], [False, True, False], [False, False, False]],
                     id="new-cards-marked-only-when-one-matches"),
        pytest.param([{"type": STORY_C}, {"type": f"{STORY_C} "}],
                     [[False, False, True], [False, False, False]],
                     id="typed-text-marks-the-card-it-equals"),
    ],
)
def test_the_card_whose_text_is_in_the_field_is_the_one_marked(steps, expected):
    assert [step["marked"] for step in _steps(steps)] == expected


def test_typing_counts_the_story_and_grows_the_field_to_its_text():
    longer = "x" * 120
    short, grown = _steps([{"type": "Hello"}, {"type": longer}])

    assert (short["count"], short["height"]) == (f"5 / {MAX_STORY}", _height("Hello"))
    assert (grown["count"], grown["height"]) == (f"120 / {MAX_STORY}", _height(longer))


@pytest.mark.parametrize(
    ("steps", "texts"),
    [
        pytest.param([{"type": "y" * MAX_STORY}], ["y" * MAX_STORY], id="full-1000"),
        pytest.param([{"type": "z" * 300}, {"type": ""}], ["z" * 300, ""],
                     id="cleared-field-shrinks-back"),
        pytest.param([{"click": 1}], [STORY_B], id="card-click-counts-the-card-text"),
    ],
)
def test_the_count_and_the_field_height_follow_every_change_of_the_story(steps, texts):
    assert [(step["count"], step["height"]) for step in _steps(steps)] == [
        (f"{len(text)} / {MAX_STORY}", _height(text)) for text in texts]


def test_the_photo_reason_line_follows_the_choice():
    outside, inside, over = _steps([{"check": 1}, {"check": 3}, {"check": 30}])

    assert (outside["createDisabled"], outside["hintHidden"]) == (True, False)
    assert (inside["createDisabled"], inside["hintHidden"]) == (False, True)
    assert (over["createDisabled"], over["hintHidden"]) == (True, False)


@pytest.mark.parametrize("checked", [pytest.param(0, id="none"), pytest.param(1, id="one"),
                                     pytest.param(25, id="25")])
def test_create_outside_2_to_24_photos_is_disabled_and_says_why(checked):
    (mounted,) = _steps([{}], checked=checked)

    assert (mounted["createDisabled"], mounted["hintHidden"]) == (True, False)


@pytest.mark.parametrize(("start", "bound"), [pytest.param(1, 2, id="2"),
                                              pytest.param(25, 24, id="24")])
def test_the_photo_reason_hides_at_the_2_and_24_bounds(start, bound):
    before, after = _steps([{}, {"check": bound}], checked=start)

    assert (before["createDisabled"], before["hintHidden"]) == (True, False)
    assert (after["createDisabled"], after["hintHidden"]) == (False, True)


def test_the_story_field_resizes_to_its_text_when_the_window_resizes():
    # Regression (review rv1): a grown story field kept its old height when the window resized.
    harness = STEP_HARNESS.replace(
        "require('vm').runInThisContext(",
        "const view = element({}); globalThis.document.defaultView = view;\n"
        "require('vm').runInThisContext(",
    ).replace(
        "  out.push(snapshot());",
        "  if (step.lineChars !== undefined) {\n"
        "    DATA.lineChars = step.lineChars;\n"
        "    for (const fn of view.on.resize || []) { fn({ type: 'resize' }); }\n"
        "  }\n"
        "  out.push(snapshot());",
    )
    story = "w" * 120
    narrow, wide = 20, 120
    data = {"code": REVIEW_JS.read_text(encoding="utf-8"), "checked": 3, "cards": CARDS,
            "steps": [{"type": story}, {"lineChars": narrow}, {"lineChars": wide}],
            "maxStory": MAX_STORY, "lineChars": LINE_CHARS, "linePx": LINE_PX,
            "emptyPx": EMPTY_PX}
    result = subprocess.run(
        ["node", "-e", harness.replace("/* DATA */", json.dumps(data))],
        capture_output=True, text=True, timeout=NODE_TIMEOUT_S, check=True,
    )

    typed, narrowed, widened = json.loads(result.stdout)["steps"]

    def height_at(line_chars: int) -> str:
        return f"{EMPTY_PX + LINE_PX * -(-len(story) // line_chars)}px"

    assert typed["height"] == height_at(LINE_CHARS)
    assert narrowed["height"] == height_at(narrow)
    assert widened["height"] == height_at(wide)
