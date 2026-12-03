"""The planned-update notice (design §13): `make run-jetson` posts it before the
containers restart, every open page shows it, and the new app clears it on start.

    python -m web.notice update --in 20
"""

import argparse
import sqlite3
import sys
from datetime import UTC, datetime, timedelta

from db.settings import APP_SCOPE, delete_setting, get_setting, set_setting

NOTICE_KEY = "notice.update_at"
# A notice whose update never came (a build that failed after the notice) stops
# showing after this long.
STALE_AFTER = timedelta(minutes=5)


def post_update(conn: sqlite3.Connection, seconds: int) -> datetime:
    update_at = datetime.now(UTC) + timedelta(seconds=seconds)
    set_setting(conn, APP_SCOPE, NOTICE_KEY, update_at.isoformat(timespec="seconds"))
    return update_at


def planned_update(conn: sqlite3.Connection) -> datetime | None:
    stored = get_setting(conn, APP_SCOPE, NOTICE_KEY)
    if stored is None:
        return None
    update_at = datetime.fromisoformat(stored)
    if update_at + STALE_AFTER < datetime.now(UTC):
        return None
    return update_at


def clear_update(conn: sqlite3.Connection) -> None:
    delete_setting(conn, APP_SCOPE, NOTICE_KEY)


def _seconds(value: str) -> int:
    seconds = int(value)
    if seconds < 0:
        raise ValueError(value)
    return seconds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m web.notice")
    commands = parser.add_subparsers(dest="command", required=True)
    update = commands.add_parser("update", help="tell open pages a new version is coming")
    update.add_argument("--in", dest="seconds", type=_seconds, default=20,
                        help="seconds until the restart (default 20)")
    args = parser.parse_args(argv)

    from config import get_settings
    from db.connection import connect, migrate

    settings = get_settings()
    conn = connect(settings.db_path)
    try:
        migrate(conn)
        update_at = post_update(conn, args.seconds)
    finally:
        conn.close()
    print(f"update notice posted: the new version starts at {update_at.isoformat()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
