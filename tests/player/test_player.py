"""The share-link player (design §11.4): what it answers for good, bad, locked and expired
links, which photos a link opens, the people-name rule, the headers, the unlock cookie, the
film script on its page, and that it serves a link alone with no model library."""

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import jwt
import pytest

from albums.memory_store import delete_memory
from albums.share_links import LinkOptions, create_memory_link, revoke_link
from db.settings import set_setting
from tests.factories import add_face, add_face_group, add_person
from tests.pages import Page, forms, has_cyrillic, visible_text
from tests.player.support import (
    CLOSED_METRICS,
    EN_TIMELINE,
    FOREIGN_PHOTO,
    LOGIN,
    OTHER_FILM_PHOTO,
    OWNER,
    PASSWORD,
    PLAYER_BASE,
    PUBLIC_URL,
    REGENERATED_TIMELINE,
    TITLE,
    assert_link_dead,
    assert_no_film_data,
    detail_bytes,
    jwt_for,
    media_paths,
    merged,
    open_link,
    ready_film,
    references,
    share_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

WRONG_KEY = b"not-the-share-secret-not-the-key"
PERSON = "Anna Petrova"


def _parts(token: str) -> list[str]:
    parts = token.split(".")
    assert len(parts) == 3, f"not a JWT: {token!r}"
    return parts


def _real_secret(settings) -> bytes:
    secret = merged("albums.share_links", "share_secret")(settings, create=True)
    assert secret is not None, "the app made no share key"
    return secret


def _plays(player, token: str, timeline: dict) -> None:
    answer = player.get(f"/s/{token}/timeline.json?lang=en")
    assert answer.status_code == 200
    assert answer.json() == timeline


def _assert_locked(client, token: str) -> None:
    for path in media_paths(token):
        answer = client.get(path)
        assert answer.status_code == 401, path
        assert_no_film_data(answer.content)


def _assert_login_form(page) -> None:
    unlock = [form for form in forms(page.text) if form.action.endswith("/unlock")]
    assert len(unlock) == 1
    assert {"login", "password"} <= unlock[0].fields
    assert TITLE not in page.text


def _unlock(client, token: str, login: str, password: str):
    return client.post(f"/s/{token}/unlock", data={"login": login, "password": password},
                       follow_redirects=False)




def test_a_good_link_answers_the_page_and_every_media_url(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film)

    assert player.get(f"/s/{token}").status_code == 200
    for path in media_paths(token):
        assert player.get(path).status_code == 200, path


def test_a_token_signed_with_another_key_does_not_work(settings, conn, library, player):
    link, _ = open_link(conn, settings, library.film)

    assert_link_dead(player, jwt.encode({"sub": str(link.id)}, WRONG_KEY, algorithm="HS256"))


def test_a_token_whose_payload_names_another_link_does_not_work(
    settings, conn, library, player,
):
    _, own = open_link(conn, settings, library.film)
    _, other = open_link(conn, settings, library.other_film)
    header, _, signature = _parts(own)

    assert_link_dead(player, f"{header}.{_parts(other)[1]}.{signature}")


def test_an_unsigned_token_does_not_work(settings, conn, library, player):
    link, _ = open_link(conn, settings, library.film)

    assert_link_dead(player, jwt.encode({"sub": str(link.id)}, None, algorithm="none"))


def test_a_signed_token_for_an_unknown_link_does_not_work(settings, conn, library, player):
    open_link(conn, settings, library.film)

    assert_link_dead(player, jwt.encode({"sub": "999999"}, _real_secret(settings),
                                        algorithm="HS256"))


def test_a_signed_token_past_its_own_expiry_does_not_work(settings, conn, library, player):
    link, _ = open_link(conn, settings, library.film)
    claims = {"sub": str(link.id), "exp": int(datetime.now(tz=UTC).timestamp()) - 3600}

    assert_link_dead(player, jwt.encode(claims, _real_secret(settings), algorithm="HS256"))


def test_a_revoked_link_does_not_work(settings, conn, library, player):
    link, token = open_link(conn, settings, library.film)

    assert revoke_link(conn, OWNER, link.id) is True
    assert_link_dead(player, token)


def test_the_links_stored_token_does_not_work_on_the_player(settings, conn, library, player):
    link, token = open_link(conn, settings, library.film)

    assert player.get(f"/s/{token}").status_code == 200
    assert_link_dead(player, link.token)


def test_a_token_that_is_not_a_jwt_does_not_work(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film)

    assert player.get(f"/s/{token}").status_code == 200
    assert_link_dead(player, "not-a-token")




def test_a_link_past_its_expiry_date_does_not_work(settings, conn, library, player):
    link, token = open_link(conn, settings, library.film)
    conn.execute("UPDATE share_links SET expires_at = '2001-01-01T00:00:00Z' WHERE id = ?",
                 (link.id,))

    assert_link_dead(player, token)




def test_a_link_opens_the_photographs_of_its_memory(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film)

    for photo_id in (1, 4):
        answer = player.get(f"/s/{token}/img/{photo_id}?size=detail")
        assert answer.status_code == 200, photo_id
        assert answer.content == detail_bytes(photo_id)


@pytest.mark.parametrize("photo_id", [
    pytest.param(OTHER_FILM_PHOTO, id="a-photo-of-another-memory"),
    pytest.param(FOREIGN_PHOTO, id="a-photo-of-another-account"),
    pytest.param(999, id="no-such-photo"),
])
def test_a_photo_outside_the_link_answers_404(settings, conn, library, player, photo_id):
    _, token = open_link(conn, settings, library.film)

    for path in (f"/s/{token}/img/{photo_id}?size=detail", f"/s/{token}/photo/{photo_id}"):
        answer = player.get(path)
        assert answer.status_code == 404, path
        assert answer.content != detail_bytes(photo_id)
    assert player.get(f"/s/{token}/img/1").status_code == 200


def test_an_audio_kind_other_than_music_or_narration_answers_404(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film)

    assert player.get(f"/s/{token}/audio/voice?lang=en").status_code == 404
    assert player.get(f"/s/{token}/audio/music?lang=en").status_code == 200


def test_a_viewer_who_opened_a_link_reaches_no_owner_route_on_the_player(
    settings, conn, library, player,
):
    _, link = open_link(conn, settings, library.film)
    assert player.get(f"/s/{link}").status_code == 200

    answers = {
        path: player.get(path)
        for path in ("/", "/library", "/organize", "/shares", "/login", "/photo/1", "/thumb/1")
    }
    made = player.post("/shares", data={"by": "memories", "key": "memory-0"})

    for path, answer in [*answers.items(), ("POST /shares", made)]:
        assert answer.status_code == 404, path
        assert answer.content != detail_bytes(1), path
    assert share_rows(conn) == 1




def test_a_locked_link_shows_the_login_form_and_its_media_answer_401_on_the_player(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    _assert_login_form(player.get(f"/s/{token}"))
    _assert_locked(player, token)


def test_a_locked_link_shows_the_login_form_and_its_media_answer_401_on_the_lan(
    settings, conn, library, app_client,
):
    link, _ = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    _assert_login_form(app_client.get(f"/s/{link.token}"))
    _assert_locked(app_client, link.token)


def test_a_wrong_login_and_a_wrong_password_get_one_and_the_same_refusal(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)
    wrong_login = "boris.m"

    by_login = _unlock(player, token, wrong_login, PASSWORD)
    by_password = _unlock(player, token, LOGIN, "lake-house-2024")

    assert by_login.status_code == 401
    assert by_password.status_code == 401
    assert (by_login.text.replace(wrong_login, "<login>")
            == by_password.text.replace(LOGIN, "<login>"))
    assert any("password" in form.fields for form in forms(by_login.text))
    _assert_locked(player, token)


def test_the_right_login_and_password_unlock_the_link(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    unlocked = _unlock(player, token, LOGIN, PASSWORD)

    assert unlocked.status_code == 303
    assert unlocked.headers["location"].endswith(f"/s/{token}")
    page = player.get(f"/s/{token}")
    assert page.status_code == 200
    assert TITLE in visible_text(page.text)
    _plays(player, token, EN_TIMELINE)


def test_the_unlock_of_one_link_does_not_open_another(settings, conn, library, player):
    _, first = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)
    _, second = open_link(conn, settings, library.other_film, login=LOGIN, password=PASSWORD)
    assert _unlock(player, first, LOGIN, PASSWORD).status_code == 303
    cookies = "; ".join(f"{name}={value}" for name, value in player.cookies.items())
    assert cookies, "the unlock set no cookie"
    player.cookies.clear()

    for path in media_paths(second, photo_id=OTHER_FILM_PHOTO):
        assert player.get(path, headers={"Cookie": cookies}).status_code == 401, path




def _name_the_face_on_photo_1(conn) -> None:
    person = add_person(conn, owner_id=OWNER, name=PERSON)
    add_face(conn, photo_id=1, group_id=add_face_group(conn, owner_id=OWNER, person_id=person),
             vector=[0.1] * 8)


def test_with_names_off_the_player_withholds_the_title_and_films_as_the_lan_does(
    settings, conn, library, player, app_client,
):
    _name_the_face_on_photo_1(conn)
    link, token = open_link(conn, settings, library.film, show_names=False)

    on_player = player.get(f"/s/{token}")
    on_lan = app_client.get(f"/s/{link.token}")

    assert on_player.status_code == 200 and on_lan.status_code == 200
    assert TITLE not in on_player.text and TITLE not in on_lan.text
    assert player.get(f"/s/{token}/timeline.json?lang=en").status_code == 404
    assert app_client.get(f"/s/{link.token}/timeline.json?lang=en").status_code == 404


def test_with_names_on_the_player_shows_the_title_and_plays_the_film(
    settings, conn, library, player,
):
    _name_the_face_on_photo_1(conn)
    _, token = open_link(conn, settings, library.film, show_names=True)

    assert TITLE in visible_text(player.get(f"/s/{token}").text)
    _plays(player, token, EN_TIMELINE)


def test_a_link_plays_the_regenerated_film(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film)

    ready_film(conn, library.film, "film", "en", REGENERATED_TIMELINE)

    _plays(player, token, REGENERATED_TIMELINE)


def test_deleting_the_memory_deletes_its_links_and_the_link_stops(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film)

    assert delete_memory(conn, OWNER, library.film) is True

    assert share_rows(conn) == 0
    assert_link_dead(player, token)




def _assert_viewer_headers(answer) -> None:
    assert "no-store" in answer.headers.get("cache-control", "")
    assert answer.headers.get("referrer-policy") == "same-origin"
    assert "noindex" in answer.headers.get("x-robots-tag", "")


def test_the_player_page_carries_plan_31s_headers_and_only_plays(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film)

    page = player.get(f"/s/{token}")

    assert page.status_code == 200
    _assert_viewer_headers(page)
    assert not [b for b in Page(page.text).buttons() if "download" in b.lower()]
    for address in references(page.text):
        assert not address.startswith(("/prepare", "/feed/", "/thumb/")), address


def test_every_other_player_answer_carries_plan_31s_headers(settings, conn, library, player):
    _, token = open_link(conn, settings, library.film)
    _, locked = open_link(conn, settings, library.other_film, login=LOGIN, password=PASSWORD)

    answers = [player.get(path) for path in media_paths(token)]
    answers.append(player.get(f"/s/{token}/photo/1"))
    answers.append(player.get("/s/not-a-token"))
    answers.append(player.get(f"/s/{locked}"))
    answers.append(player.get(f"/s/{locked}/img/{OTHER_FILM_PHOTO}"))
    answers.append(_unlock(player, locked, LOGIN, "wrong-password"))
    answers.append(_unlock(player, locked, LOGIN, PASSWORD))

    for answer in answers:
        assert answer.status_code != 500
        _assert_viewer_headers(answer)


FORBIDDEN = ("torch", "transformers", "bitsandbytes", "onnx", "onnx2torch", "modelsvc",
             "web.app", "embedding.siglip")

# Runs in a fresh interpreter: only what the player itself imports is in `sys.modules`.
PLAYER_ALONE = """
import json, sys
from pathlib import Path
from fastapi.testclient import TestClient
from config import Settings
from player.app import create_player

data_dir, token, base, public_url, metrics, forbidden = sys.argv[1:7]
settings = Settings(data_dir=Path(data_dir), use_fake_embedder=True, use_fake_inference=True,
                    models_base_url="http://models.invalid:9000", require_login=False,
                    player_public_url=public_url, tunnel_metrics_url=metrics)
with TestClient(create_player(settings), base_url=base) as client:
    page = client.get(f"/s/{token}")
    timeline = client.get(f"/s/{token}/timeline.json?lang=en")
loaded = sorted(name for name in sys.modules
                for banned in json.loads(forbidden)
                if name == banned or name.startswith(banned + "."))
print(json.dumps({
    "page": page.status_code,
    "timeline_status": timeline.status_code,
    "timeline": timeline.json() if timeline.status_code == 200 else None,
    "loaded": loaded,
}))
"""


def test_the_player_plays_a_shared_film_alone_and_loads_no_model_library(
    settings, conn, library,
):
    _, token = open_link(conn, settings, library.film)

    done = subprocess.run(
        [sys.executable, "-c", PLAYER_ALONE, str(settings.data_dir), token, PLAYER_BASE,
         PUBLIC_URL, CLOSED_METRICS, json.dumps(FORBIDDEN)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120, check=False)

    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["page"] == 200
    assert out["timeline_status"] == 200
    assert out["timeline"] == EN_TIMELINE
    assert out["loaded"] == []


STATIC = REPO_ROOT / "web" / "static"
FIRST_PHOTO = 7

# Boots the real script on a fake page and reports the URLs it asked for.
HARNESS = """
const fs = require('fs');
const vm = require('vm');

const fetched = [];
const images = [];
const TIMELINE = {
  seconds: 10,
  shots: [FIRST_PHOTO, FIRST_PHOTO + 1].map((photo_id, index) => ({
    at: index * 5, seconds: 5, photo_id, line: '', grade: 'neutral', transition: 'cut',
    transition_seconds: 0,
    move: { ease: 'linear', scale_from: 1, scale_to: 1, x_from: 0, x_to: 0, y_from: 0, y_to: 0 },
  })),
  grades: { neutral: { lift: [0, 0, 0], gamma: [1, 1, 1], gain: [1, 1, 1] } },
};

const classList = () => {
  const names = new Set();
  return {
    add: (...added) => added.forEach((name) => names.add(name)),
    remove: (...removed) => removed.forEach((name) => names.delete(name)),
    contains: (name) => names.has(name),
    toggle: (name) => (names.has(name) ? names.delete(name) : names.add(name)),
  };
};
const element = (children = {}) => ({
  textContent: '', offsetWidth: 1, classList: classList(), dataset: {},
  addEventListener() {}, removeEventListener() {}, setAttribute() {},
  querySelector: (selector) => children[selector] ?? null,
});
class Track {
  constructor() { this.currentTime = 0; this.paused = true; this.readyState = 4; }
  play() { this.paused = false; return Promise.resolve(); }
  pause() { this.paused = true; }
  load() {}
  addEventListener() {}
  removeEventListener() {}
}
const gl = new Proxy({}, { get(_, name) {
  if (name === 'getShaderParameter' || name === 'getProgramParameter') return () => true;
  if (name === 'getUniformLocation') return (_program, uniform) => uniform;
  if (name === 'getAttribLocation') return () => 0;
  return () => ({});
} });
const elements = {
  start: element({ '.feed-start-play': element() }),
  download: element({ '.feed-download-text': element() }),
  music: new Track(), narration: new Track(), 'feed-text': element(),
  stage: { getContext: () => gl, captureStream: () => ({ addTrack() {} }), width: 1, height: 1 },
};
class FakeImage {
  set src(url) {
    images.push(String(url));
    queueMicrotask(() => {
      this.naturalWidth = 1600; this.naturalHeight = 1200;
      if (this.onload) this.onload();
    });
  }
}
const sandbox = {
  document: {
    body: { dataset: DATASET, classList: classList() },
    getElementById: (id) => elements[id] ?? null,
    querySelector: () => null,
    addEventListener() {},
  },
  Image: FakeImage,
  HTMLElement: class {},
  performance: { now: () => 0 },
  requestAnimationFrame() {},
  setTimeout: () => 0,
  clearTimeout() {},
  addEventListener() {},
  devicePixelRatio: 1, innerWidth: 1600, innerHeight: 900,
  fetch: async (url) => {
    fetched.push(String(url));
    return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(TIMELINE)) };
  },
  console: { error() {}, log() {}, warn() {} },
  AudioContext: class {
    constructor() { this.currentTime = 0; this.destination = {}; }
    createGain() { return { gain: { value: 0, linearRampToValueAtTime() {} }, connect: (n) => n }; }
    createMediaElementSource() { return { connect: (next) => next }; }
    createMediaStreamDestination() { return { stream: { getAudioTracks: () => [] } }; }
  },
  MediaRecorder: class {
    static isTypeSupported() { return true; }
    start() {}
    stop() {}
  },
};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(I18N_PATH, 'utf8'), sandbox);
vm.runInContext(fs.readFileSync(PLAYER_PATH, 'utf8'), sandbox);
sandbox.feedNotes = { all: () => [], open() {}, seek() {} };
(async () => {
  for (let i = 0; i < 50; i++) await new Promise((resolve) => setImmediate(resolve));
  console.log(JSON.stringify({ fetched, images }));
})();
"""


def _urls_asked(dataset: dict[str, str]) -> dict[str, list[str]]:
    script = (f"const PLAYER_PATH = {json.dumps(str(STATIC / 'feed-gl.js'))};\n"
              f"const I18N_PATH = {json.dumps(str(STATIC / 'i18n.js'))};\n"
              f"const FIRST_PHOTO = {FIRST_PHOTO};\n"
              f"const DATASET = {json.dumps(dataset)};\n{HARNESS}")
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60,
                          check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def _body_dataset(page: str) -> dict[str, str]:
    """`document.body.dataset` of `page`: its `data-*` attributes, camel-cased."""
    bodies = Page(page).find_all("body")
    assert bodies, "the page has no <body>"
    dataset = {}
    for name, value in bodies[0].attrs.items():
        if name.startswith("data-"):
            head, *rest = name[len("data-"):].split("-")
            dataset[head + "".join(part.capitalize() for part in rest)] = value
    return dataset


def test_on_the_player_page_the_script_asks_the_players_own_urls(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film)
    dataset = _body_dataset(player.get(f"/s/{token}").text)

    asked = _urls_asked(dataset)

    assert [urlsplit(url).path for url in asked["fetched"]] == [f"/s/{token}/timeline.json"]
    assert asked["images"], "the script loaded no photo"
    assert urlsplit(asked["images"][0]).path == f"/s/{token}/img/{FIRST_PHOTO}"


def test_a_locked_links_photo_leaf_shows_the_login_form_and_no_photo(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    leaf = player.get(f"/s/{token}/photo/1")

    assert leaf.status_code == 200
    assert any("password" in form.fields for form in forms(leaf.text))
    assert f"/s/{token}/img/1" not in references(leaf.text)
    assert TITLE not in leaf.text


def test_a_link_with_an_expiry_date_opens_on_the_player_and_its_jwt_ends_then(
    settings, conn, library, player,
):
    last_day = datetime.now(tz=UTC).date() + timedelta(days=3)
    link = create_memory_link(conn, OWNER, library.film,
                              LinkOptions(expires_on=last_day, show_names=True),
                              datetime.now(tz=UTC))
    token = jwt_for(settings, link)

    claims = jwt.decode(token, options={"verify_signature": False})
    expires = datetime.fromtimestamp(claims["exp"], tz=UTC)
    assert expires.date() == last_day + timedelta(days=1)
    assert player.get(f"/s/{token}").status_code == 200


def test_the_player_pages_never_show_the_links_stored_token(settings, conn, library, player):
    link, token = open_link(conn, settings, library.film)

    for path in (f"/s/{token}", f"/s/{token}/photo/1"):
        page = player.get(path)
        assert page.status_code == 200, path
        assert link.token not in page.text, path


def _cookie_names(player, token: str) -> list[str]:
    """The cookie names the unlock sets, learnt from a real unlock of `token`."""
    answer = player.post(f"/s/{token}/unlock", data={"login": LOGIN, "password": PASSWORD},
                         follow_redirects=False)
    assert answer.status_code == 303
    names = list(player.cookies.keys())
    assert names, "the unlock set no cookie"
    player.cookies.clear()
    return names


def _assert_still_locked(player, token: str, cookie: str) -> None:
    for path in media_paths(token):
        answer = player.get(path, headers={"Cookie": cookie})
        assert answer.status_code == 401, path


def test_the_links_own_token_sent_as_the_unlock_cookie_does_not_unlock(
    settings, conn, library, player,
):
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)
    names = _cookie_names(player, token)

    _assert_still_locked(player, token, "; ".join(f"{name}={token}" for name in names))


def test_an_unlock_cookie_signed_with_another_key_does_not_unlock(
    settings, conn, library, player,
):
    link, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)
    names = _cookie_names(player, token)
    expires = int((datetime.now(UTC) + timedelta(hours=1)).timestamp())
    forged = jwt.encode({"sub": str(link.id), "use": "unlock", "exp": expires}, WRONG_KEY,
                        algorithm="HS256")

    _assert_still_locked(player, token, "; ".join(f"{name}={forged}" for name in names))


def test_an_unlock_of_a_link_that_does_not_work_answers_404_and_sets_no_cookie(
    settings, conn, library, player,
):
    answer = player.post("/s/not-a-token/unlock", data={"login": LOGIN, "password": PASSWORD},
                         follow_redirects=False)

    assert answer.status_code == 404
    assert "set-cookie" not in answer.headers


def test_a_locked_links_login_form_speaks_russian_on_the_player(
    settings, conn, library, player,
):
    set_setting(conn, OWNER, "ui_language", "ru")
    _, token = open_link(conn, settings, library.film, login=LOGIN, password=PASSWORD)

    form = visible_text(player.get(f"/s/{token}").text)

    assert has_cyrillic(form)
    for word in ("Login", "Password", "protected"):
        assert word not in form, word
