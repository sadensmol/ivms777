"""The UI language (design §13) — `en` (default) or `ru`, and the Russian catalog.

The English text IS the key: with English chosen, every lookup returns the text it was
given, so the English UI needs no catalog. A text that means two things in Russian
gets a context, stored in the key as `<context>\\u0004<text>`. A plural is keyed by
its English singular and holds the three Russian forms (one, few, many).

`ru.json` holds the server's texts and `ru.scripts.json` the texts the page scripts
build; only the second is sent to the browser.
"""

import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from types import MappingProxyType

LANGUAGES: tuple[str, ...] = ("en", "ru")
DEFAULT = "en"
SETTING_KEY = "ui_language"

DISPLAY: dict[str, str] = {"en": "English", "ru": "Русский"}

CONTEXT_SEPARATOR = "\u0004"
_HERE = Path(__file__).parent
_EMPTY: Mapping[str, str | Sequence[str]] = MappingProxyType({})


def get_ui_language(conn: sqlite3.Connection, owner_id: int) -> str:
    """The stored choice, or the default; an unknown stored value reads as the default."""
    from db.settings import get_setting

    stored = get_setting(conn, owner_id, SETTING_KEY)
    return stored if stored in LANGUAGES else DEFAULT


def set_ui_language(conn: sqlite3.Connection, owner_id: int, language: str) -> None:
    from db.settings import set_setting

    if language not in LANGUAGES:
        raise ValueError(f"unknown language: {language}")
    set_setting(conn, owner_id, SETTING_KEY, language)


@cache
def _load(name: str) -> Mapping[str, str | Sequence[str]]:
    return MappingProxyType(json.loads((_HERE / name).read_text(encoding="utf-8")))


def catalog(language: str) -> Mapping[str, str | Sequence[str]]:
    """Every Russian text, keyed by its English text; empty for English."""
    if language != "ru":
        return _EMPTY
    return MappingProxyType({**_load("ru.json"), **_load("ru.scripts.json")})


def script_catalog(language: str) -> Mapping[str, str | Sequence[str]]:
    """The part of the catalog the page scripts use; empty for English."""
    return _load("ru.scripts.json") if language == "ru" else _EMPTY


def _key(text: str, context: str | None) -> str:
    return f"{context}{CONTEXT_SEPARATOR}{text}" if context else text


def _lookup(language: str, key: str) -> str | Sequence[str] | None:
    if language != "ru":
        return None
    return _load("ru.json").get(key) or _load("ru.scripts.json").get(key)


def translate(
    language: str, text: str, /, *, context: str | None = None, **params: object
) -> str:
    """`text` in `language`, with its `{placeholders}` filled from `params`.

    A text the catalog lacks reads in English rather than failing a page."""
    found = _lookup(language, _key(text, context))
    chosen = found if isinstance(found, str) else text
    return chosen.format(**params) if params else chosen


COUNTDOWN_CONTEXT = "job countdown"
COUNTDOWN_MINUTES = "about {minutes} min left"
COUNTDOWN_SECONDS = "about {seconds}s left"
COUNTDOWN_END = "nearly there"
STEP_CONTEXT = "job step"
TAKE_COUNT = "take {number} of {total}"


# What a job adds after its stage name, by the joiner before it: a countdown follows
# " — ", a take count follows " · " (design §13.2 "progress lines").
_SUFFIXES: dict[str, tuple[tuple[str, str], ...]] = {
    " — ": ((COUNTDOWN_CONTEXT, COUNTDOWN_MINUTES), (COUNTDOWN_CONTEXT, COUNTDOWN_SECONDS),
            (COUNTDOWN_CONTEXT, COUNTDOWN_END)),
    " · ": ((STEP_CONTEXT, TAKE_COUNT),),
}
_PLACEHOLDER = re.compile(r"\\\{(\w+)\\\}")


def job_stage_line(language: str, label: str) -> str:
    """A job's stage line (`<stage>`, `<stage> — <countdown>` or `<stage> · <take
    count>`) in `language`.

    The stage name and its suffix are looked up on their own: the whole line is never a
    catalog key, because the countdown changes every second. A part the catalog lacks
    stays as it is."""
    for joiner, suffixes in _SUFFIXES.items():
        stage, found, suffix = label.partition(joiner)
        if found:
            shown = translate(language, stage, context="job stage")
            return f"{shown}{joiner}{_suffix(language, suffix, suffixes)}"
    return translate(language, label, context="job stage")


def _suffix(language: str, suffix: str, templates: tuple[tuple[str, str], ...]) -> str:
    for context, template in templates:
        pattern = _PLACEHOLDER.sub(r"(?P<\1>\\d+)", re.escape(template))
        matched = re.fullmatch(pattern, suffix)
        if matched:
            return translate(language, template, context=context, **matched.groupdict())
    return suffix


def _russian_form(count: int) -> int:
    if count % 10 == 1 and count % 100 != 11:
        return 0
    if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
        return 1
    return 2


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
    """The plural form of `count` in `language`; `{count}` is filled with the number."""
    return plural_form(language, one, other, count, context=context).format(
        count=count, **params)


def plural_form(
    language: str, one: str, other: str, count: int, /, *, context: str | None = None
) -> str:
    """The form of `count` in `language`, its placeholders not filled yet."""
    found = _lookup(language, _key(one, context))
    if found is not None and not isinstance(found, str):
        return found[_russian_form(count)]
    return one if count == 1 else other


class UserMessage(ValueError):
    """A refusal the UI shows: its English template and the values that fill it.

    `str()` is the English text, for logs; `translated()` is the text in the UI language.
    """

    template: str
    params: Mapping[str, object]

    def __init__(self, template: str, /, **params: object) -> None:
        super().__init__(template.format(**params) if params else template)
        self.template = template
        self.params = MappingProxyType(dict(params))

    def translated(self, language: str) -> str:
        return translate(language, self.template, **self.params)
