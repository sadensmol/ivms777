"""AC4: with Russian chosen, every page sets `<html lang="ru">` and shows its fixed
text in Russian. The full read of every string is the owner's manual check."""

import hashlib
import hmac
import json
import re

from fastapi.testclient import TestClient

from config import Settings
from db.settings import set_setting
from i18n import translate
from inference.fakes import FakeInferenceClient
from tests.factories import add_person, add_photo
from tests.i18n_qa.support import (
    NAV_LABELS,
    SETTING_KEY,
    has_cyrillic,
    html_lang,
    main,
    nav,
    nav_link_texts,
    store_language,
    visible_text,
)
from web.accounts_api import NO_TOKENS
from web.app import create_app

SHELL_PAGES = ("/upload", "/library", "/chat", "/organize", "/people", "/voices")
PERSON = "Ann"
PASSWORD = "pass8chr"
ADMIN_LOGIN = "ru_admin"
USER_LOGIN = "ru_user"
USER_ID = 2
QUESTION = "hello there"


def _assert_russian_page(client, page: str) -> None:
    response = client.get(page)
    assert response.status_code == 200, page
    body = response.text

    assert html_lang(body) == "ru", page
    links = nav_link_texts(body)
    assert not set(links) & set(NAV_LABELS), (page, links)
    assert all(has_cyrillic(text) for text in links), (page, links)
    assert has_cyrillic(visible_text(main(body))), page


def test_every_shell_page_renders_in_russian(client):
    store_language(client, "ru")

    for page in SHELL_PAGES:
        _assert_russian_page(client, page)


def test_the_photo_and_person_leaves_render_in_russian(client):
    conn = client.app.state.context.conn
    photo = add_photo(conn, content_hash="a1b2c3d4", thumb_key="a1b2c3d4.jpg",
                      shot_at="2024-03-05T09:00:00")
    person = add_person(conn, name=PERSON)
    store_language(client, "ru")

    _assert_russian_page(client, f"/photo/{photo}")
    _assert_russian_page(client, f"/people/{person}")



def _accounts(tmp_path) -> tuple[TestClient, TestClient]:
    app = create_app(Settings(
        data_dir=tmp_path, use_fake_embedder=True, use_fake_inference=True,
        models_base_url="http://models.invalid:9000", require_login=True,
    ))
    clients = []
    for login in (ADMIN_LOGIN, USER_LOGIN):
        client = TestClient(app, follow_redirects=False)
        signed_up = client.post("/signup", data={"login": login, "password": PASSWORD})
        assert signed_up.status_code == 303
        clients.append(client)
    return clients[0], clients[1]


def test_the_accounts_page_renders_in_russian(tmp_path):
    admin, _ = _accounts(tmp_path)
    store_language(admin, "ru")

    _assert_russian_page(admin, "/admin/accounts")
    assert "unlimited" not in visible_text(admin.get("/admin/accounts").text)


def test_the_token_count_in_the_nav_reads_in_russian(tmp_path):
    _, user = _accounts(tmp_path)
    set_setting(user.app.state.context.conn, USER_ID, SETTING_KEY, "ru")

    count = visible_text(nav(user.get("/library").text))

    assert "token" not in count
    assert re.search(r"\b100\s+[А-Яа-яЁё]", count)


def test_the_no_tokens_refusal_reads_in_russian(tmp_path, monkeypatch):
    fake = FakeInferenceClient(responses=[json.dumps({"tool": "none", "query": None})],
                               streams=[["Hello."]])
    monkeypatch.setattr(Settings, "build_inference_client", lambda self: (fake, "fake"))
    _, user = _accounts(tmp_path)
    conn = user.app.state.context.conn
    set_setting(conn, USER_ID, SETTING_KEY, "ru")
    conn.execute("UPDATE accounts SET tokens_spent = ? WHERE id = ?",
                 (user.app.state.context.settings.free_tokens, USER_ID))

    marker = hmac.new(user.cookies["ivms777_session"].encode("ascii"), b"ivms777 csrf",
                      hashlib.sha256).hexdigest()
    body = user.get("/chat/stream", params={"q": QUESTION, "csrf": marker}).text
    deltas = [json.loads(line[len("data: "):])["delta"] for line in body.splitlines()
              if line.startswith("data: ") and '"delta"' in line]
    refusal = "".join(deltas)

    assert refusal == translate("ru", NO_TOKENS)
    assert has_cyrillic(refusal)
