"""`ivms777-sync`: the source-side command (design §14)."""

import argparse
import getpass
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn
from urllib.parse import urlsplit

import httpx

from ivms777_sync.watch import LoginRequired, Watcher, WatchError

logger = logging.getLogger(__name__)

_TIMEOUT = httpx.Timeout(60.0, connect=10.0)


class LoginRefused(Exception):
    pass


def _folder(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"{value} is not a folder")
    if not os.access(path, os.R_OK | os.X_OK):
        raise argparse.ArgumentTypeError(f"{value} cannot be read")
    return path.resolve()


def _app_url(value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise argparse.ArgumentTypeError(f"{value} is not an http(s) address")
    if parts.username is not None or parts.password is not None:
        raise argparse.ArgumentTypeError("the address must not hold a login or password")
    if parts.query or parts.fragment:
        raise argparse.ArgumentTypeError("the address must not hold a query or a fragment")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ivms777-sync", description="Copy photos from this computer into an ivms777 app."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    watch = commands.add_parser(
        "watch",
        help="upload the photos the app lacks, then keep watching for new ones",
        description=(
            "Upload every photo in the folders that the app does not hold yet, then check "
            "for new photos every few seconds. The folders are only read. Ctrl-C stops."
        ),
    )
    watch.add_argument("folders", nargs="+", type=_folder, metavar="folder")
    watch.add_argument("--url", required=True, type=_app_url, help="the app's address")
    watch.add_argument(
        "--login", help="the account to log in as; the password and the emailed code are asked for")
    return parser


def _post(client: httpx.Client, path: str, form: dict[str, str]) -> httpx.Response:
    try:
        return client.post(path, data=form, follow_redirects=False)
    except httpx.TransportError as error:
        raise LoginRefused(f"cannot reach the app to log in: {error}") from error


def _step(response: httpx.Response) -> str:
    return urlsplit(response.headers.get("location", "")).path


def _log_in(client: httpx.Client, login: str) -> None:
    """Log in as the browser does (design §3.2): the password, then the one-time code
    the app emails to the account."""
    password = getpass.getpass(f"Password for {login}: ")
    response = _post(client, "/login", {"login": login, "password": password})
    if response.status_code == 401:
        raise LoginRefused(f"login refused for {login}: wrong login or password")
    if response.status_code == 400:
        # The only 400 of /login: the Cloudflare bot check failed (it needs a browser).
        raise LoginRefused(
            "the app's login asks for the Cloudflare bot check (Turnstile), which this "
            "command cannot pass: watch an app without the Turnstile keys set")
    if response.status_code == 503:
        raise LoginRefused("the app cannot send login codes: its account email is not set up")
    if response.is_redirect and _step(response) == "/login/email":
        raise LoginRefused(f"{login} has no email yet: log in once in the browser to add it")
    if response.is_redirect and _step(response) == "/login/code":
        code = input(f"Code from the email of {login}: ").strip()
        response = _post(client, "/login/code", {"code": code})
        if response.status_code == 401 or _step(response) == "/login":
            raise LoginRefused(f"login refused for {login}: the code is wrong or has expired")
    if not response.is_redirect or not response.cookies:
        raise LoginRefused(f"log in failed: the app answered {response.status_code}")
    logger.info("logged in as %s", login)


def _watch(client: httpx.Client, folders: Sequence[Path], login: str | None) -> NoReturn:
    watcher = Watcher(folders, client)
    if login is not None:
        _log_in(client, login)
    while True:
        try:
            watcher.run()
        except LoginRequired as required:
            if login is not None:
                raise LoginRefused(f"{required}; the session ended, log in again") from required
            try:
                login = input("Login: ").strip()
            except EOFError as error:
                raise LoginRefused(f"{required}; pass --login to log in") from error
            _log_in(client, login)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    for folder in args.folders:
        for other in args.folders:
            if folder != other and folder.is_relative_to(other):
                parser.error(f"{folder} is inside {other}; watch only the outer folder")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    with httpx.Client(base_url=args.url, timeout=_TIMEOUT, follow_redirects=False) as client:
        try:
            _watch(client, args.folders, args.login)
        except (LoginRefused, WatchError) as refusal:
            logger.error("stopped: %s", refusal)
            return 1
        except KeyboardInterrupt:
            logger.info("stopped by Ctrl-C")
            return 130


if __name__ == "__main__":
    sys.exit(main())
