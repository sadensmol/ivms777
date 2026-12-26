"""The `make lint` project-file checks (design §14): each tool reads a tree given by
`--root`, returns 0 when the tree keeps its rule and 1 with a diagnostic per breach.
Every case builds a synthetic tree; none reads this repository."""

import importlib
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

type Tree = Mapping[str, str | None]

CONTEXT = "\u0004"
TOOL_MISSING = 127


def _write_tree(root: Path, base: Tree, overrides: Tree) -> None:
    for rel, source in {**base, **overrides}.items():
        if source is None:
            continue
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _run(tool: str, root: Path, base: Tree, overrides: Tree) -> int:
    _write_tree(root, base, overrides)
    try:
        module = importlib.import_module(f"scripts.{tool}")
    except ModuleNotFoundError as err:
        if err.name != f"scripts.{tool}":
            raise
        return TOOL_MISSING
    return module.main(["--root", str(root)])


def _assert_refused(
    status: int, err: str, locations: tuple[str, ...], names: tuple[str, ...]
) -> None:
    assert status == 1
    lines = [d.lower() for d in err.splitlines() if any(loc in d for loc in locations)]
    assert any(all(n.lower() in d for n in names) for d in lines), err


# --- check_feed_shader -------------------------------------------------------------

_EFFECTS = "feed/effects.py"
_SHADER = "web/static/feed-gl.js"


def _effects_py(effects: str = "", transitions: str = "") -> str:
    return (
        "SHOT_EFFECTS = {\n"
        '    "plain": {"id": 0, "params": []},\n'
        '    "glitch": {"id": 3, "params": ["amount"]},\n'
        f"{effects}}}\n"
        "TRANSITIONS = {\n"
        '    "dissolve": {"id": 0},\n'
        '    "wipe": {"id": 2},\n'
        f"{transitions}}}\n"
    )


_FRAG = (
    "precision mediump float;\n"
    "uniform int uMode;\n"
    "uniform int fx;\n"
    "float beatEnv(float t) {\n"
    "  return t;\n"
    "}\n"
    "vec3 glitch(vec3 c) {\n"
    "  return c * beatEnv(0.5);\n"
    "}\n"
    "void main() {\n"
    "  if (fx == 3) { gl_FragColor = vec4(glitch(vec3(1.0)), 1.0); }\n"
    "  if (uMode == 2) { gl_FragColor = vec4(0.0); }\n"
    "}\n"
)
_CALL_BEFORE_DECLARATION = (
    "precision mediump float;\n"
    "uniform int uMode;\n"
    "uniform int fx;\n"
    "vec3 glitch(vec3 c) {\n"
    "  return c * beatEnv(0.5);\n"
    "}\n"
    "float beatEnv(float t) {\n"
    "  return t;\n"
    "}\n"
    "void main() {\n"
    "  if (fx == 3) { gl_FragColor = vec4(glitch(vec3(1.0)), 1.0); }\n"
    "  if (uMode == 2) { gl_FragColor = vec4(0.0); }\n"
    "}\n"
)


def _shader_js(frag: str, tail: str = "") -> str:
    return f"const VERT = 'attribute vec2 p;';\nconst FRAG = `\n{frag}`;\n{tail}"


_SHADER_TREE = {_EFFECTS: _effects_py(), _SHADER: _shader_js(_FRAG)}


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="clean-tree"),
        pytest.param(
            {
                _EFFECTS: _effects_py(
                    '    "shake": {"id": 5, "params": []},\n    "blur": {"id": 6, "params": []},\n'
                ),
                _SHADER: _shader_js(
                    _FRAG.replace(
                        "void main() {\n",
                        "void main() {\n"
                        "  if (fx.x == 5) { gl_FragColor = vec4(1.0); }\n"
                        "  if (fx.y == 6) { gl_FragColor = vec4(1.0); }\n",
                    )
                ),
            },
            id="effect-branch-on-fx-component",
        ),
        pytest.param(
            {
                _EFFECTS: _effects_py(transitions='    "whip": {"id": 7},\n'),
                _SHADER: _shader_js(_FRAG, "const uniforms = { whip: 0.0 };\n"),
            },
            id="transition-named-instead-of-branched",
        ),
    ],
)
def test_feed_shader_lint_accepts_tree(tmp_path: Path, overrides: Tree) -> None:
    assert _run("check_feed_shader", tmp_path, _SHADER_TREE, overrides) == 0


@pytest.mark.parametrize(
    ("overrides", "locations", "names"),
    [
        pytest.param(
            {_EFFECTS: _effects_py('    "shake": {"id": 5, "params": []},\n')},
            (_EFFECTS, _SHADER),
            ("shake",),
            id="effect-without-shader-branch",
        ),
        pytest.param(
            {_EFFECTS: _effects_py(transitions='    "fade": {"id": 4},\n')},
            (_EFFECTS, _SHADER),
            ("fade",),
            id="transition-without-branch-or-name",
        ),
        pytest.param(
            {_SHADER: _shader_js(_FRAG).replace("const FRAG = `", "const SHADER = `")},
            (_SHADER,),
            ("FRAG",),
            id="frag-literal-missing",
        ),
        pytest.param(
            {
                _SHADER: _shader_js(
                    _FRAG.replace("uniform int uMode;", "uniform int uMode; // ${m}")
                )
            },
            (f"{_SHADER}:2",),
            ("FRAG",),
            id="frag-literal-interpolates",
        ),
        pytest.param(
            {_SHADER: _shader_js(_FRAG.replace("  return t;", "  return t; // the `beat` curve"))},
            (f"{_SHADER}:2",),
            ("FRAG",),
            id="frag-literal-ends-early-at-backtick",
        ),
        pytest.param(
            {_SHADER: _shader_js(_CALL_BEFORE_DECLARATION)},
            (f"{_SHADER}:7",),
            ("beatEnv",),
            id="glsl-function-called-before-declaration",
        ),
        pytest.param({_EFFECTS: None}, (_EFFECTS,), (_EFFECTS,), id="effects-file-missing"),
        pytest.param({_SHADER: None}, (_SHADER,), (_SHADER,), id="shader-file-missing"),
    ],
)
def test_feed_shader_lint_refuses_breach(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    overrides: Tree,
    locations: tuple[str, ...],
    names: tuple[str, ...],
) -> None:
    status = _run("check_feed_shader", tmp_path, _SHADER_TREE, overrides)

    _assert_refused(status, capsys.readouterr().err, locations, names)


# --- check_translations ------------------------------------------------------------

_RU = "i18n/ru.json"
_RU_SCRIPTS = "i18n/ru.scripts.json"
_PAGE = "web/templates/page.html"
_APP_JS = "web/static/app.js"
_MESSAGES = "web/messages.py"
_CATALOG = {
    "Hello": "Привет",
    "Sea": "Море",
    f"tag{CONTEXT}Sea": "Море (метка)",
    "{count} photo": ["{count} фотография", "{count} фотографии", "{count} фотографий"],
    "A person named {name} already exists.": "Человек по имени {name} уже есть.",
}


def _ru(**changes: str | list[str]) -> str:
    return json.dumps({**_CATALOG, **changes}, ensure_ascii=False)


_PAGE_HTML = "<h1>{{ t(\"Hello\") }}</h1>\n<p>{{ t('Sea', context='tag') }}</p>\n"
_APP = "el.textContent = t('Saved');\ncount.textContent = tn(\"{count} photo\", n);\n"
_MESSAGES_PY = (
    "from i18n import UserMessage, translate, translate_plural\n"
    "\n"
    "\n"
    "class PersonTaken(UserMessage):\n"
    "    pass\n"
    "\n"
    "\n"
    "def greet(lang, n):\n"
    '    return translate(lang, "Hello"), translate_plural(lang, "{count} photo", n)\n'
    "\n"
    "\n"
    "def taken():\n"
    '    return PersonTaken("A person named {name} already exists.")\n'
)
_TRANSLATIONS_TREE = {
    _RU: _ru(),
    _RU_SCRIPTS: json.dumps({"Saved": "Сохранено"}, ensure_ascii=False),
    _PAGE: _PAGE_HTML,
    _APP_JS: _APP,
    _MESSAGES: _MESSAGES_PY,
}


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="clean-tree"),
        pytest.param(
            {
                "tests/test_page.py": 'translate(lang, "Untranslated")\n',
                "scripts/tool.py": 'translate(lang, "Untranslated")\n',
                "docs/conf.py": 'translate(lang, "Untranslated")\n',
                ".venv/lib/pkg/text.py": 'translate(lang, "Untranslated")\n',
                "web/static/vendor.min.js": 't("Untranslated");\n',
            },
            id="skipped-paths-and-minified-scripts",
        ),
        pytest.param(
            {
                "web/dynamic.py": (
                    "from web.messages import PersonTaken\n"
                    "\n"
                    "\n"
                    "def show(lang, text):\n"
                    "    return translate(lang, text), PersonTaken(text)\n"
                ),
                "web/static/dynamic.js": "el.textContent = t(label);\n",
            },
            id="non-literal-arguments-ignored",
        ),
        pytest.param(
            {_RU_SCRIPTS: None, _APP_JS: 'count.textContent = tn("{count} photo", n);\n'},
            id="missing-scripts-catalog-is-empty",
        ),
    ],
)
def test_translations_lint_accepts_tree(tmp_path: Path, overrides: Tree) -> None:
    assert _run("check_translations", tmp_path, _TRANSLATIONS_TREE, overrides) == 0


@pytest.mark.parametrize(
    ("overrides", "locations", "names"),
    [
        pytest.param(
            {_PAGE: f'{_PAGE_HTML}<p>{{{{ t("Goodbye") }}}}</p>\n'},
            (f"{_PAGE}:3",),
            ("Goodbye",),
            id="template-text-without-russian",
        ),
        pytest.param(
            {_APP_JS: f"{_APP}gone.textContent = t('It is gone');\n"},
            (f"{_APP_JS}:3",),
            ("It is gone",),
            id="script-text-without-russian",
        ),
        pytest.param(
            {_APP_JS: f'{_APP}sea.textContent = t("Sea", {{context: "place"}});\n'},
            (f"{_APP_JS}:3",),
            ("Sea", "place"),
            id="script-text-in-unknown-context",
        ),
        pytest.param(
            {"web/greet.py": 'def welcome(lang):\n    return translate(lang, "Welcome back")\n'},
            ("web/greet.py:2",),
            ("Welcome back",),
            id="python-translate-without-russian",
        ),
        pytest.param(
            {
                "web/greet.py": 'def sea(lang):\n    return translate(lang, "Sea", context="place")\n'
            },
            ("web/greet.py:2",),
            ("Sea", "place"),
            id="python-translate-in-unknown-context",
        ),
        pytest.param(
            {
                "web/errors.py": (
                    "from web.messages import PersonTaken\n"
                    "\n"
                    "\n"
                    "class AlbumTaken(PersonTaken):\n"
                    "    pass\n"
                    "\n"
                    "\n"
                    "def refuse():\n"
                    '    raise AlbumTaken("An album named {name} already exists.")\n'
                )
            },
            ("web/errors.py:9",),
            ("An album named {name} already exists.",),
            id="user-message-grandchild-without-russian",
        ),
        pytest.param(
            {_RU: _ru(**{"{count} photo": ["{count} фотография", "{count} фотографии"]})},
            (f"{_APP_JS}:2",),
            ("{count} photo",),
            id="plural-with-two-forms",
        ),
        pytest.param(
            {_RU: _ru(**{"{count} photo": "{count} фото"})},
            (f"{_MESSAGES}:9",),
            ("{count} photo",),
            id="plural-with-one-text",
        ),
        pytest.param(
            {_APP_JS: f'{_APP}label.textContent = t("{{count}} photo");\n'},
            (f"{_APP_JS}:3",),
            ("{count} photo",),
            id="singular-mark-of-plural-forms",
        ),
    ],
)
def test_translations_lint_refuses_breach(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    overrides: Tree,
    locations: tuple[str, ...],
    names: tuple[str, ...],
) -> None:
    status = _run("check_translations", tmp_path, _TRANSLATIONS_TREE, overrides)

    _assert_refused(status, capsys.readouterr().err, locations, names)


# --- check_app_image ---------------------------------------------------------------

_DOCKERFILE = (
    "FROM python:3.12-slim\n"
    "COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv\n"
    "COPY pyproject.toml ./\n"
    "COPY config.py vocab.yaml ./\n"
    "COPY accounts ./accounts\n"
    "COPY ingest ./ingest\n"
    "COPY player ./player\n"
    "COPY web ./web\n"
)
_WHEEL = '["config.py", "accounts", "ingest", "player", "web"]'


def _pyproject(only_include: str = _WHEEL) -> str:
    return (
        '[project]\nname = "image"\n\n'
        f"[tool.hatch.build.targets.wheel]\nonly-include = {only_include}\n"
    )


_IMAGE_TREE = {
    "Dockerfile": _DOCKERFILE,
    "pyproject.toml": _pyproject(),
    "config.py": "",
    "accounts/__init__.py": "",
    "web/__init__.py": "",
    "web/app.py": "import json\n\nimport accounts\nimport config\n",
    "web/notice.py": "",
    "ingest/__init__.py": "",
    "ingest/cli.py": "import web.app\n",
    "player/__init__.py": "",
    "player/app.py": "import accounts\n",
}
_IMPORTS_ALBUMS = {
    "albums/__init__.py": "",
    "player/app.py": "import accounts\nimport albums\n",
}


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="clean-tree"),
        pytest.param(
            {
                ".venv/lib/vendored.py": "",
                "web/app.py": (
                    "import sys\n"
                    "from pathlib import Path\n"
                    "\n"
                    'sys.path.append(str(Path(__file__).resolve().parents[1] / ".venv" / "lib"))\n'
                    "\n"
                    "import accounts\n"
                    "import config\n"
                    "import vendored\n"
                ),
            },
            id="module-under-venv-ignored",
        ),
    ],
)
def test_app_image_lint_accepts_tree(tmp_path: Path, overrides: Tree) -> None:
    assert _run("check_app_image", tmp_path, _IMAGE_TREE, overrides) == 0


@pytest.mark.parametrize(
    ("overrides", "locations", "names"),
    [
        pytest.param(
            {
                **_IMPORTS_ALBUMS,
                "pyproject.toml": _pyproject(
                    '["config.py", "accounts", "albums", "ingest", "player", "web"]'
                ),
            },
            ("Dockerfile",),
            ("albums",),
            id="package-not-copied-into-image",
        ),
        pytest.param(
            {**_IMPORTS_ALBUMS, "Dockerfile": f"{_DOCKERFILE}COPY albums ./albums\n"},
            ("pyproject.toml",),
            ("albums",),
            id="package-not-in-wheel",
        ),
        pytest.param(
            {
                **_IMPORTS_ALBUMS,
                "Dockerfile": f"{_DOCKERFILE}COPY --from=builder albums ./albums\n",
                "pyproject.toml": _pyproject(
                    '["config.py", "accounts", "albums", "ingest", "player", "web"]'
                ),
            },
            ("Dockerfile",),
            ("albums",),
            id="package-copied-only-from-another-image",
        ),
        pytest.param(
            {"player/app.py": 'raise ImportError("broken player")\n'},
            ("player.app",),
            ("player.app",),
            id="entry-module-fails-to-import",
        ),
        pytest.param(
            {"web/notice.py": None}, ("web.notice",), ("web.notice",), id="entry-module-missing"
        ),
        pytest.param(
            {"Dockerfile": None}, ("Dockerfile",), ("Dockerfile",), id="dockerfile-missing"
        ),
        pytest.param(
            {"pyproject.toml": None},
            ("pyproject.toml",),
            ("pyproject.toml",),
            id="pyproject-missing",
        ),
    ],
)
def test_app_image_lint_refuses_breach(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    overrides: Tree,
    locations: tuple[str, ...],
    names: tuple[str, ...],
) -> None:
    status = _run("check_app_image", tmp_path, _IMAGE_TREE, overrides)

    _assert_refused(status, capsys.readouterr().err, locations, names)


# --- check_player_deployment -------------------------------------------------------

_APP_SERVICE = '  app:\n    image: ivms777\n    ports:\n      - "8000:8000"\n'
_PLAYER_SERVICE = "  player:\n    image: ivms777\n    restart: unless-stopped\n"
_CLOUDFLARED_SERVICE = (
    "  cloudflared:\n"
    "    image: cloudflare/cloudflared:2026.11.2\n"
    "    depends_on: [player]\n"
    "    restart: unless-stopped\n"
)


def _compose(*services: str) -> str:
    return f"services:\n{''.join(services)}"


_DEPLOYMENT_TREE = {
    "compose.yaml": _compose(_APP_SERVICE, _PLAYER_SERVICE, _CLOUDFLARED_SERVICE),
    "compose.dev.yaml": _compose(_APP_SERVICE),
    "compose.jetson.yaml": _compose("  player:\n    environment:\n      IVMS777_PROFILE: jetson\n"),
}


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="clean-tree"),
        pytest.param(
            {"compose.cloud.yaml": _compose('  app:\n    ports:\n      - "9000:8000"\n')},
            id="overlay-without-player",
        ),
    ],
)
def test_player_deployment_lint_accepts_tree(tmp_path: Path, overrides: Tree) -> None:
    assert _run("check_player_deployment", tmp_path, _DEPLOYMENT_TREE, overrides) == 0


@pytest.mark.parametrize(
    ("overrides", "locations", "names"),
    [
        pytest.param(
            {
                "compose.yaml": _compose(
                    _APP_SERVICE,
                    f'{_PLAYER_SERVICE}    ports:\n      - "8001:8001"\n',
                    _CLOUDFLARED_SERVICE,
                )
            },
            ("compose.yaml",),
            ("ports",),
            id="player-publishes-port",
        ),
        pytest.param(
            {"compose.cloud.yaml": _compose('  player:\n    ports:\n      - "8001:8001"\n')},
            ("compose.cloud.yaml",),
            ("ports",),
            id="overlay-player-publishes-port",
        ),
        pytest.param(
            {
                "compose.yaml": _compose(
                    _APP_SERVICE, f"{_PLAYER_SERVICE}    depends_on: [app]\n", _CLOUDFLARED_SERVICE
                )
            },
            ("compose.yaml",),
            ("depends_on",),
            id="player-depends-on-list",
        ),
        pytest.param(
            {
                "compose.jetson.yaml": _compose(
                    "  player:\n    depends_on:\n      models:\n        condition: service_started\n"
                )
            },
            ("compose.jetson.yaml",),
            ("depends_on",),
            id="overlay-player-depends-on-mapping",
        ),
        pytest.param(
            {
                "compose.yaml": _compose(
                    _APP_SERVICE, "  player:\n    image: ivms777\n", _CLOUDFLARED_SERVICE
                )
            },
            ("compose.yaml",),
            ("player", "restart"),
            id="player-not-always-on",
        ),
        pytest.param(
            {
                "compose.yaml": _compose(
                    _APP_SERVICE,
                    _PLAYER_SERVICE,
                    _CLOUDFLARED_SERVICE.replace("unless-stopped", '"no"'),
                )
            },
            ("compose.yaml",),
            ("cloudflared", "restart"),
            id="tunnel-not-always-on",
        ),
        pytest.param(
            {"compose.yaml": _compose(_APP_SERVICE, _CLOUDFLARED_SERVICE)},
            ("compose.yaml",),
            ("player",),
            id="player-service-missing",
        ),
        pytest.param(
            {"compose.yaml": _compose(_APP_SERVICE, _PLAYER_SERVICE)},
            ("compose.yaml",),
            ("cloudflared",),
            id="tunnel-service-missing",
        ),
        pytest.param(
            {"compose.yaml": None}, ("compose.yaml",), ("compose.yaml",), id="compose-missing"
        ),
    ],
)
def test_player_deployment_lint_refuses_breach(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    overrides: Tree,
    locations: tuple[str, ...],
    names: tuple[str, ...],
) -> None:
    status = _run("check_player_deployment", tmp_path, _DEPLOYMENT_TREE, overrides)

    _assert_refused(status, capsys.readouterr().err, locations, names)
