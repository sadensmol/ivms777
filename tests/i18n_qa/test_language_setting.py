"""AC3: the UI language is an owner setting with an English default (PLAN S2)."""

import i18n
from db.settings import get_setting, set_setting
from tests.i18n_qa.support import OWNER, SETTING_KEY

OTHER_OWNER = 2
UNKNOWN_LANGUAGE = "de"


def test_with_no_stored_choice_the_language_is_english(conn):
    assert i18n.get_ui_language(conn, OWNER) == "en"


def test_a_stored_russian_choice_is_read_back(conn):
    i18n.set_ui_language(conn, OWNER, "ru")

    assert i18n.get_ui_language(conn, OWNER) == "ru"
    assert get_setting(conn, OWNER, SETTING_KEY) == "ru"


def test_the_choice_belongs_to_one_owner(conn):
    i18n.set_ui_language(conn, OWNER, "ru")

    assert i18n.get_ui_language(conn, OWNER) == "ru"
    assert i18n.get_ui_language(conn, OTHER_OWNER) == "en"


def test_an_unknown_stored_value_reads_as_english(conn):
    set_setting(conn, OWNER, SETTING_KEY, UNKNOWN_LANGUAGE)

    assert i18n.get_ui_language(conn, OWNER) == "en"


def test_setting_an_unknown_language_is_refused_and_keeps_the_choice(conn):
    i18n.set_ui_language(conn, OWNER, "ru")

    try:
        i18n.set_ui_language(conn, OWNER, UNKNOWN_LANGUAGE)
    except ValueError:
        refused = True
    else:
        refused = False

    assert refused, "an unknown language must raise ValueError"
    assert get_setting(conn, OWNER, SETTING_KEY) == "ru"
