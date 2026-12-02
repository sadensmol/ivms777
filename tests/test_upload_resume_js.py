"""Upload resume over a restart (design §13, AC14): `fetchThroughRestarts` and `sendOne` of
`web/static/upload.js` run under node with a fake network.

A real outage (the status call fails too) waits for the app and sends the file again. A
file the browser cannot send, or an error a proxy keeps answering while the app answers
its status call, fails for that file at once: no endless retry, no update notice.
"""

import json
import pathlib
import shutil
import subprocess

import pytest

UPLOAD_JS = pathlib.Path(__file__).resolve().parent.parent / "web" / "static" / "upload.js"
NODE_TIMEOUT_S = 30
CANNOT_SEND = "the browser could not send this file"

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

HARNESS = r"""
const SCENARIO = /* SCENARIO */;
const log = { uploads: 0, statusCalls: 0, markAway: 0, failures: [], said: [] };
const t = (text, params) => text.replace(/\{(\w+)\}/g, (whole, name) =>
  (params && name in params ? String(params[name]) : whole));
const say = (text) => log.said.push(text);
const noteFailure = (relPath, message) => log.failures.push([relPath, String(message)]);
class FormData { append() {} }
let appDown = false;
const window = { ivmsStatus: {
  markAway: () => { log.markAway += 1; },
  waitUntilBack: async () => { appDown = SCENARIO.downAgain; },
} };
async function fetch(url) {
  if (url === '/api/status') {
    log.statusCalls += 1;
    if (appDown) { throw new TypeError('Failed to fetch'); }
    return { ok: true, status: 200 };
  }
  log.uploads += 1;
  const step = SCENARIO.uploads[Math.min(log.uploads, SCENARIO.uploads.length) - 1];
  if (step === 'refused-by-browser') { throw new TypeError('ERR_UPLOAD_FILE_CHANGED'); }
  if (step === 'down') { appDown = true; throw new TypeError('Failed to fetch'); }
  return { ok: step === 200, status: step, json: async () => ({ detail: `status ${step}` }) };
}
/* CODE */
(async () => {
  await sendOne(7, { relPath: 'Trip/a.jpg', file: { name: 'a.jpg' } }, 'h1');
  console.log(JSON.stringify(log));
})();
"""


def _code() -> str:
    source = UPLOAD_JS.read_text(encoding="utf-8")
    retry = source[source.index("const AWAY_STATUSES"):source.index("async function postJSON")]
    send = source[source.index("async function sendOne"):source.index("async function run")]
    return retry + send


def _run(scenario: dict) -> dict:
    script = HARNESS.replace("/* SCENARIO */", json.dumps(scenario)).replace("/* CODE */", _code())
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True,
                            timeout=NODE_TIMEOUT_S, check=True)
    return json.loads(result.stdout)


@needs_node
def test_a_file_the_browser_cannot_send_fails_alone_without_the_update_notice():
    log = _run({"uploads": ["refused-by-browser"], "downAgain": False})

    assert log["failures"] == [["Trip/a.jpg", CANNOT_SEND]]
    assert log["uploads"] == 2
    assert log["markAway"] == 0


@needs_node
def test_a_proxy_error_while_the_app_answers_fails_the_file_without_the_update_notice():
    log = _run({"uploads": [502], "downAgain": False})

    assert log["failures"] == [["Trip/a.jpg", "status 502"]]
    assert log["uploads"] == 2
    assert log["markAway"] == 0


@needs_node
def test_a_file_sent_during_a_restart_is_sent_again_when_the_app_is_back():
    log = _run({"uploads": ["down", 200], "downAgain": False})

    assert log["failures"] == []
    assert log["uploads"] == 2
    assert log["markAway"] == 1


@needs_node
def test_an_app_that_never_stays_up_fails_the_file_after_a_bounded_wait():
    log = _run({"uploads": ["down"], "downAgain": True})

    assert log["failures"] == [["Trip/a.jpg", CANNOT_SEND]]
    assert log["uploads"] == 6
    assert log["markAway"] == 5
