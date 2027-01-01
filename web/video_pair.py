"""The anemica address and caller token the administrator saves in Settings (design
§5.1, §13). `app` only checks and writes them to `Settings.video_service_path`; the
models service is the only reader. The file is never in the database, a page or a log."""

import enum
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

MAX_URL_LENGTH = 2048
MAX_TOKEN_LENGTH = 4096


class PairRefusal(enum.StrEnum):
    ADDRESS = "address"
    TOKEN = "token"


@dataclass(frozen=True, slots=True, kw_only=True)
class SettingsPair:
    url: str = field(repr=False)
    token: str = field(repr=False)


def _is_https_address(url: str) -> bool:
    if len(url) > MAX_URL_LENGTH or any(char.isspace() for char in url):
        return False
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    return parts.scheme == "https" and bool(parts.hostname) and port != 0


def parse_pair(url: str, token: str) -> SettingsPair | PairRefusal:
    """The pair as typed, or what is wrong with it: the address must be an absolute
    `https://` URL with a host, the token non-empty printable ASCII with no space, the
    only characters an HTTP header carries."""
    url, token = url.strip(), token.strip()
    if not _is_https_address(url):
        return PairRefusal.ADDRESS
    if (not token or len(token) > MAX_TOKEN_LENGTH or not token.isascii()
            or not token.isprintable() or " " in token):
        return PairRefusal.TOKEN
    return SettingsPair(url=url, token=token)


def save_pair(path: Path, pair: SettingsPair) -> None:
    """Replace the saved pair at once: a temporary file of mode 0600 in the same folder,
    then renamed over the old one, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump({"url": pair.url, "token": pair.token}, file)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def clear_pair(path: Path) -> None:
    path.unlink(missing_ok=True)
