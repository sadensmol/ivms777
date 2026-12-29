"""The anemica caller token of the models service (design §5.1, §11.2, TECH-276).

The administrator gives the token in the running app; `app` hands it to the models service,
which alone keeps it, in one file that only it mounts.
"""

from pathlib import Path


class VideoTokenFile:
    def __init__(self, path: Path) -> None:
        self._path = path

    def read(self) -> str | None:
        """The kept token, or None when no token is kept."""
        return None

    def write(self, token: str) -> None:
        """Keep `token` in place of the one kept before."""

    def clear(self) -> None:
        """Forget the kept token."""
