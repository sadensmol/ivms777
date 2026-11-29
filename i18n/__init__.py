"""The UI language (design §13) — `en` (default) or `ru`, and the Russian catalog."""

import sqlite3
from collections.abc import Mapping, Sequence

LANGUAGES: tuple[str, ...] = ("en", "ru")
DEFAULT = "en"
SETTING_KEY = "ui_language"

DISPLAY: dict[str, str] = {"en": "English", "ru": "Русский"}


def get_ui_language(conn: sqlite3.Connection, owner_id: int) -> str:
    return ""


def set_ui_language(conn: sqlite3.Connection, owner_id: int, language: str) -> None:
    return None


def translate(
    language: str, text: str, /, *, context: str | None = None, **params: object
) -> str:
    return ""


def translate_plural(
    language: str,
    one: str,
    other: str,
    count: int,
    /,
    *,
    context: str | None = None,
    **params: object,
) -> str:
    return ""


def catalog(language: str) -> Mapping[str, str | Sequence[str]]:
    return {}


class UserMessage(ValueError):
    template: str
    params: Mapping[str, object]

    def __init__(self, template: str, /, **params: object) -> None:
        super().__init__("")
        self.template = ""
        self.params = {}
