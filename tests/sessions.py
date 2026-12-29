"""Logged-in browsers for route tests: an account made through the account pages, as a
person makes it (design §3.2), with the code read from a recording mailer."""

import re

from fastapi.testclient import TestClient
from httpx import Response

from accounts.mail import MailMessage

_CODE = re.compile(r"(?<!\d)\d{6}(?!\d)")


class RecordingMailer:
    def __init__(self) -> None:
        self.sent: list[MailMessage] = []

    def send(self, message: MailMessage) -> None:
        self.sent.append(message)

    def last_code(self, address: str) -> str:
        received = [m for m in self.sent if m.to.lower() == address.lower()]
        assert received, f"no code email went to {address}"
        found = _CODE.search(received[-1].text)
        assert found, "the code email holds no 6-digit code"
        return found.group()


def mailer_of(client: TestClient) -> RecordingMailer:
    """The app's recording mailer; installed on first use, so the account pages work."""
    ctx = client.app.state.context
    if not isinstance(ctx.mailer, RecordingMailer):
        ctx.mailer = RecordingMailer()
    return ctx.mailer


def email_of(login: str) -> str:
    return f"{login.lower()}@example.test"


def sign_up(client: TestClient, login: str, password: str) -> Response:
    """Create the account and enter the emailed code; the answer of the code step (a 303
    with the session cookie, set on `client`)."""
    mailer = mailer_of(client)
    created = client.post("/signup", data={
        "login": login, "email": email_of(login), "password": password,
        "password_repeat": password}, follow_redirects=False)
    assert created.status_code == 303, created.text
    return client.post("/login/code", data={"code": mailer.last_code(email_of(login))},
                       follow_redirects=False)


def log_in(client: TestClient, login: str, password: str, **form: str) -> Response:
    """Log in with the password and the emailed code; the answer of the code step."""
    mailer = mailer_of(client)
    asked = client.post("/login", data={"login": login, "password": password, **form},
                        follow_redirects=False)
    assert asked.status_code == 303, asked.text
    return client.post("/login/code", data={"code": mailer.last_code(email_of(login))},
                       follow_redirects=False)
