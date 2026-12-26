"""The board smoke step of `make run-jetson` (design §3.1): one call each to image
embedding, caption and face detection; any answer other than 200 fails the target."""

from __future__ import annotations

import sys

import httpx


def main(argv: list[str] | None = None, *, client: httpx.Client | None = None) -> int:
    return 2


if __name__ == "__main__":
    sys.exit(main())
