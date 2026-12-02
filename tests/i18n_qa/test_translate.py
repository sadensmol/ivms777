"""The lookup, the plurals and the refusal message of the UI language (PLAN S2).

AC4 (lookup), AC6 (UserMessage) and AC7 (Russian plural forms).
"""

import re

import i18n

CONTEXT_SEPARATOR = "\u0004"
MISSING_TEXT = "No catalog has this text: {value}"
PERSON_TAKEN = "A person named «{name}» already exists."
NAME = "Ann"

RUSSIAN_ONE = "фотография"
RUSSIAN_FEW = "фотографии"
RUSSIAN_MANY = "фотографий"


def _photo_plural() -> tuple[str, str | None, list[str]]:
    """The catalog's plural entry whose Russian singular is "фотография"."""
    for key, value in i18n.catalog("ru").items():
        if isinstance(value, str) or len(value) != 3 or RUSSIAN_ONE not in value[0]:
            continue
        context, _, english = key.rpartition(CONTEXT_SEPARATOR)
        return english, context or None, list(value)
    raise AssertionError("the Russian catalog has no plural entry for photos")


def _russian_photos(count: int) -> str:
    english, context, _ = _photo_plural()
    return i18n.translate_plural("ru", english, english, count, context=context)


def test_english_returns_the_text_with_its_values_filled():
    assert i18n.translate("en", MISSING_TEXT, value=NAME) == f"No catalog has this text: {NAME}"


def test_russian_returns_the_catalog_text():
    entries = {
        key: value for key, value in i18n.catalog("ru").items()
        if isinstance(value, str) and CONTEXT_SEPARATOR not in key and "{" not in key
    }
    assert entries, "the Russian catalog has no plain entry"

    for english, russian in entries.items():
        assert i18n.translate("ru", english) == russian


def test_russian_falls_back_to_the_english_text_with_its_values_filled():
    assert i18n.translate("ru", MISSING_TEXT, value=NAME) == f"No catalog has this text: {NAME}"


def test_the_english_catalog_is_empty():
    assert i18n.catalog("en") == {}
    assert i18n.translate("en", "Upload") == "Upload"


def test_english_plural_uses_one_for_a_single_item_and_other_for_the_rest():
    assert i18n.translate_plural("en", "{count} photo", "{count} photos", 1) == "1 photo"
    assert i18n.translate_plural("en", "{count} photo", "{count} photos", 5) == "5 photos"
    assert i18n.translate_plural("en", "{count} photo", "{count} photos", 0) == "0 photos"


def test_russian_plural_picks_the_one_few_and_many_forms():
    for count, word in ((1, RUSSIAN_ONE), (2, RUSSIAN_FEW), (3, RUSSIAN_FEW),
                        (4, RUSSIAN_FEW), (5, RUSSIAN_MANY), (25, RUSSIAN_MANY)):
        text = _russian_photos(count)
        assert str(count) in text, (count, text)
        assert re.search(rf"\b{word}\b", text), (count, text)


def test_russian_plural_of_the_teens_and_the_twenties():
    for count, word in ((11, RUSSIAN_MANY), (12, RUSSIAN_MANY), (14, RUSSIAN_MANY),
                        (21, RUSSIAN_ONE), (22, RUSSIAN_FEW), (0, RUSSIAN_MANY)):
        text = _russian_photos(count)
        assert str(count) in text, (count, text)
        assert re.search(rf"\b{word}\b", text), (count, text)


def test_a_user_message_keeps_its_template_and_values_and_reads_as_english():
    message = i18n.UserMessage(PERSON_TAKEN, name=NAME)

    assert isinstance(message, ValueError)
    assert message.template == PERSON_TAKEN
    assert dict(message.params) == {"name": NAME}
    assert str(message) == f"A person named «{NAME}» already exists."
