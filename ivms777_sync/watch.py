from collections.abc import Sequence
from pathlib import Path

import httpx


class Watcher:
    def __init__(self, roots: Sequence[Path], client: httpx.Client) -> None:
        return None

    def poll(self) -> int:
        return 0

    def run(self) -> None:
        return None
