"""The board smoke step of `make run-jetson` (design §3.1): one call each to image
embedding, caption, face detection, speech and speech recognition. Any answer other than
200 fails the target, with the endpoint, its status and its message.

It runs inside the `models` container, after every model downloaded and the stack
started, so a model that is on disk but cannot load shows here and not in the first
photo job. Every call runs even after a failure, so one run names every broken model.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import sys
import time
import wave

import httpx
from PIL import Image

# A cold caption loads gemma on the board; the first call of each model loads it.
CALL_TIMEOUT_S = 600.0
TAKE_RATE = 48000


def _picture() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 160, 200)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def _take() -> bytes:
    """One second of mono PCM-16 silence at 48 kHz: the shape `/voice/transcribe` takes."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(TAKE_RATE)
        handle.writeframes(b"\x00\x00" * TAKE_RATE)
    return buffer.getvalue()


def _calls() -> list[tuple[str, dict]]:
    picture = _picture()
    take = _take()
    return [
        ("/embed/image", {"images": [picture]}),
        ("/caption", {"image": picture}),
        ("/faces/detect", {"image": picture}),
        ("/speak", {"text": "This is a test.", "language": "en"}),
        ("/voice/transcribe", {"audio": base64.b64encode(take).decode(),
                               "sha256": hashlib.sha256(take).hexdigest(), "language": "en"}),
    ]


def _detail(response: httpx.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))
    except ValueError:
        return response.text


def _call(client: httpx.Client, path: str, body: dict) -> bool:
    started = time.monotonic()
    try:
        response = client.post(path, json=body)
    except httpx.HTTPError as exc:
        print(f"  smoke      : POST {path} failed ({time.monotonic() - started:.1f} s): {exc}")
        return False
    seconds = time.monotonic() - started
    if response.status_code == 200:
        print(f"  smoke      : POST {path} 200 ({seconds:.1f} s)")
        return True
    print(f"  smoke      : POST {path} {response.status_code} ({seconds:.1f} s): "
          f"{_detail(response)}")
    return False


def main(argv: list[str] | None = None, *, client: httpx.Client | None = None) -> int:
    parser = argparse.ArgumentParser(description="Call each model endpoint once.")
    parser.add_argument("--url", default="http://localhost:9000")
    args = parser.parse_args(argv)
    calls = _calls()
    if client is None:
        with httpx.Client(base_url=args.url, timeout=CALL_TIMEOUT_S) as own:
            passed = [_call(own, path, body) for path, body in calls]
    else:
        passed = [_call(client, path, body) for path, body in calls]
    failed = passed.count(False)
    if failed:
        print(f"  smoke      : {failed} of {len(calls)} model endpoints failed; "
              "the stack is up, but these models do not answer")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
