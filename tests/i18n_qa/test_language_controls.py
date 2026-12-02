"""The language switch in the top panel (AC1), the Language section of the ⚙ dialog
(AC2) and the ⚙ button's new name (AC11)."""

import re

from tests.i18n_qa.support import NAV_LABELS, html_lang, nav, store_language

ROUTE = "/settings/language"
SHELL_PAGES = ("/upload", "/library", "/chat", "/organize", "/people", "/voices")


def _after_settings_button(body: str) -> str:
    panel = nav(body)
    opener = panel.find('id="settings-open"')
    assert opener != -1, "the top panel has no ⚙ button"
    return panel[panel.index("</button>", opener) + len("</button>"):]


def _switch(body: str) -> str:
    after = _after_settings_button(body)
    assert ROUTE in after, "no language switch after ⚙"
    return after


def _offers(markup: str, language: str) -> bool:
    return (re.search(rf'value="{language}"', markup) is not None
            or re.search(rf'"language"\s*:\s*"{language}"', markup) is not None)


def _settings_section(client) -> str:
    """The ⚙ dialog in the shell and the fragment it loads."""
    body = client.get("/library").text
    dialog = body[body.index('<dialog id="settings"'):body.index("</dialog>")]
    return dialog + client.get("/settings/models").text


def _checked_languages(markup: str) -> set[str]:
    inputs = re.findall(r"<input\b[^>]*>", markup)
    return {
        re.search(r'value="([^"]*)"', tag).group(1)
        for tag in inputs
        if 'name="language"' in tag and re.search(r"\bchecked\b", tag)
        and re.search(r'value="([^"]*)"', tag)
    }


def test_every_shell_page_shows_the_switch_right_after_settings(client):
    for page in SHELL_PAGES:
        after = _after_settings_button(client.get(page).text)

        assert ROUTE in after, page
        before_switch = after[:after.index(ROUTE)]
        assert "<a " not in before_switch, page
        assert _offers(after, "en") and _offers(after, "ru"), page


def test_the_switch_marks_the_current_language(client):
    english = _switch(client.get("/library").text)
    store_language(client, "ru")
    russian = _switch(client.get("/library").text)

    assert english != russian


def test_the_settings_dialog_has_a_language_section_with_english_checked(client):
    section = _settings_section(client)

    assert "English" in section and "Русский" in section
    assert ROUTE in section
    assert _checked_languages(section) == {"en"}


def test_the_settings_dialog_checks_russian_when_it_is_chosen(client):
    store_language(client, "ru")

    assert _checked_languages(_settings_section(client)) == {"ru"}


def test_english_shell_names_the_settings_button_settings(client):
    body = client.get("/library").text
    opener = re.search(r'<button\b[^>]*id="settings-open"[^>]*>', body)

    assert html_lang(body) == "en"
    assert opener is not None
    assert 'aria-label="Settings"' in opener.group(0)
    assert [label for label in NAV_LABELS if f">{label}</a>" in nav(body)] == list(NAV_LABELS)
