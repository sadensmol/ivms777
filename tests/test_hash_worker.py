"""The browser hash worker (`web/static/hash-worker.js`, design §3.2b) under node, with a
fake worker scope. A file refuses a whole-file read, so only a bounded chunked hash
can digest it."""

import base64
import hashlib
import json
import pathlib
import subprocess

import pytest

WORKER_JS = pathlib.Path(__file__).resolve().parent.parent / "web" / "static" / "hash-worker.js"
NODE_TIMEOUT_S = 120
LARGE_BYTES = 5 * 1024 * 1024 + 3

HARNESS = r"""
const vm = require('vm');
const DATA = /* DATA */;
if (!DATA.secure) {
  Object.defineProperty(globalThis, 'crypto', { value: undefined, configurable: true });
}
const posted = [];
const reads = [];
globalThis.self = globalThis;
globalThis.postMessage = (message) => posted.push(message);
function file(name, bytes) {
  const blob = new Blob([bytes]);
  return {
    name, size: blob.size, type: '',
    arrayBuffer() { return Promise.reject(new Error('whole-file read')); },
    text() { return Promise.reject(new Error('whole-file read')); },
    slice(start, end, type) {
      reads.push(Math.min(end ?? blob.size, blob.size) - (start ?? 0));
      return blob.slice(start, end, type);
    },
    stream() { return blob.stream(); },
  };
}
vm.runInThisContext(DATA.workerJs, { filename: 'hash-worker.js' });
const files = DATA.files.map((entry) => ({
  relPath: entry.name, file: file(entry.name, Buffer.from(entry.b64, 'base64')),
}));
(async () => {
  await self.onmessage({ data: { files } });
  console.log(JSON.stringify({ posted, largestRead: Math.max(0, ...reads) }));
})();
"""


def _hash(files: dict[str, bytes], *, secure: bool) -> dict:
    data = {
        "secure": secure,
        "workerJs": WORKER_JS.read_text(encoding="utf-8"),
        "files": [
            {"name": name, "b64": base64.b64encode(content).decode()}
            for name, content in files.items()
        ],
    }
    script = HARNESS.replace("/* DATA */", json.dumps(data))
    result = subprocess.run(
        ["node", "-"],
        input=script,
        capture_output=True,
        text=True,
        timeout=NODE_TIMEOUT_S,
        check=True,
    )
    return json.loads(result.stdout)


def _expected(files: dict[str, bytes]) -> list[dict]:
    hashed = [
        {"type": "hashed", "index": index, "hash": hashlib.sha256(content).hexdigest()}
        for index, content in enumerate(files.values())
    ]
    return [*hashed, {"type": "done"}]


@pytest.mark.parametrize(
    "secure", [pytest.param(False, id="plain-http-lan"), pytest.param(True, id="https")]
)
def test_a_large_clip_hashes_to_its_digest_in_bounded_reads(secure):
    files = {"clip.mov": bytes(range(256)) * (LARGE_BYTES // 256) + b"end"}

    result = _hash(files, secure=secure)

    assert result["posted"] == _expected(files)
    assert result["largestRead"] < len(files["clip.mov"])


def test_empty_and_small_files_hash_to_their_digests_without_a_whole_file_read():
    files = {"empty.mp4": b"", "one.jpg": b"\xff", "clip.m4v": b"moov" * 1000}

    result = _hash(files, secure=False)

    assert result["posted"] == _expected(files)
