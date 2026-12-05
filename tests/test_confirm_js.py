"""`web/static/confirm.js` (design §13): a `.js-confirm` button asks its `data-confirm`
question and cancels the click on "no". It runs under node with a fake document."""

import json
import pathlib
import subprocess

import pytest

CONFIRM_JS = pathlib.Path(__file__).resolve().parent.parent / "web" / "static" / "confirm.js"
NODE_TIMEOUT_S = 30
QUESTION = "Delete “Tom's trip');alert(1);//” from the library?"

HARNESS = r"""
const DATA = /* DATA */;
const asked = [];
let listener = null;
globalThis.document = { addEventListener: (type, fn) => { if (type === 'click') listener = fn; } };
globalThis.confirm = (question) => { asked.push(question); return DATA.answer; };
require('vm').runInThisContext(DATA.code, { filename: 'confirm.js' });
const button = {
  dataset: { confirm: DATA.question },
  closest: (selector) => (DATA.marked && selector === '.js-confirm[data-confirm]' ? button : null),
};
const event = { target: button, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
listener(event);
console.log(JSON.stringify({ asked, cancelled: event.defaultPrevented }));
"""


def _click(*, marked: bool, answer: bool) -> dict:
    data = {
        "marked": marked,
        "answer": answer,
        "question": QUESTION,
        "code": CONFIRM_JS.read_text(encoding="utf-8"),
    }
    result = subprocess.run(
        ["node", "-e", HARNESS.replace("/* DATA */", json.dumps(data))],
        capture_output=True,
        text=True,
        timeout=NODE_TIMEOUT_S,
        check=True,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize(("answer", "cancelled"), [(True, False), (False, True)])
def test_a_marked_button_asks_its_question_as_text(answer, cancelled):
    assert _click(marked=True, answer=answer) == {"asked": [QUESTION], "cancelled": cancelled}


def test_an_unmarked_click_asks_nothing():
    assert _click(marked=False, answer=False) == {"asked": [], "cancelled": False}
