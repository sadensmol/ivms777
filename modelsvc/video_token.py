"""The anemica caller token of the models service (design §5.1, §11.2, TECH-276).

The administrator gives the token in the running app; `app` hands it to the models service,
which alone keeps it, in one file that only it mounts.
"""

import os
import tempfile
from pathlib import Path


class VideoTokenFile:
    def __init__(self, path: Path) -> None:
        self._path = path

    def read(self) -> str | None:
        """The kept token, or None when no token is kept."""
        try:
            token = self._path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        return token or None

    def write(self, token: str) -> None:
        """Keep `token` in place of the one kept before."""
        folder = self._path.parent
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=folder, prefix=".anemica-token-")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as kept:
                kept.write(f"{token}\n")
            os.chmod(temporary, 0o600)
            os.replace(temporary, self._path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def clear(self) -> None:
        """Forget the kept token."""
        self._path.unlink(missing_ok=True)
