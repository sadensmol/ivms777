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
const form = element({
  action: '/organize/tributes',
  dataset: { min: '2', max: '24' },
  submit() { calls.nativeSubmit += 1; },
  querySelector: (selector) => ({ '.tribute-error': error, '.tribute-create': create })[selector] || null,
  querySelectorAll: (selector) => (selector === 'input[name="photo_ids"]:checked'
    ? [{}, {}, {}] : []),
});
const page = element({});
const docOn = listeners();
globalThis.document = {
  referrer: DATA.referrer,
  getElementById: (id) => ({ 'tribute-review-page': page, 'tribute-review': form })[id] || null,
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
