"""The player (design §11.4): its own process that serves the viewer's pages of share links
(`/s/<token>`, §3.2) to the internet through the Cloudflare tunnel. It reads the main
app's database read-only, writes nothing, loads no model and runs while `app`, `worker`
and `models` are down. A token here is the link's JWT, never its stored token, so a copy
of the database alone opens nothing on the internet."""

import sqlite3
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

from albums.share_links import ShareLink, active_link_by_id, link_id_from_jwt, share_secret
from config import Settings
from storage.local import LocalStorage
from web.deps import AppContext
from web.share_viewer import register_viewer
from web.translation import template_context

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
TEMPLATE_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"


class ReadOnlyContext(AppContext):
    """`AppContext` whose per-thread connection opens the database read-only: the player
    never writes and never migrates."""

    @property
    def conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(f"{self._db_path.as_uri()}?mode=ro", uri=True,
                                   check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000")
            self._local.conn = conn
        return conn


def create_player(settings: Settings) -> FastAPI:
    app = FastAPI(title="ivms777 player")
    context = ReadOnlyContext(
        settings=settings,
        db_path=settings.db_path,
        derived=LocalStorage(settings.thumb_dir),
        originals=LocalStorage(settings.originals_dir),
        audio=LocalStorage(settings.audio_dir),
        voices=LocalStorage(settings.voices_dir),
        videos=LocalStorage(settings.videos_dir),
    )
    app.state.context = context
    templates = Jinja2Templates(directory=str(TEMPLATE_DIR),
                                context_processors=[template_context])

    def _static_v(name: str) -> str:
        try:
            return str(int((STATIC_DIR / name).stat().st_mtime))
        except OSError:
            return "0"

    templates.env.globals["static_v"] = _static_v
    templates.env.globals["Markup"] = Markup
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def find(token: str, now: datetime) -> ShareLink | None:
        secret = share_secret(settings, create=False)
        link_id = link_id_from_jwt(token, secret) if secret is not None else None
        return active_link_by_id(context.conn, link_id, now) if link_id is not None else None

    register_viewer(app, lambda: context, templates, find, writes_secret=False)
    return app


def app_factory() -> FastAPI:
    from config import get_settings

    return create_player(get_settings())
