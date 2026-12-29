"""Account email through Cloudflare Email Service (design §3.2): the second-factor codes,
the email confirmation and the password restore."""

import logging
from dataclasses import dataclass
from typing import Protocol

import httpx
from pydantic import SecretStr

from config import Settings

SEND_TIMEOUT_S = 10.0
_API = "https://api.cloudflare.com/client/v4"

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class MailMessage:
    to: str
    subject: str
    text: str


class MailNotSent(Exception):
    """Cloudflare refused the message or could not be reached."""


class Mailer(Protocol):
    def send(self, message: MailMessage) -> None: ...


class CloudflareMailer:
    def __init__(
        self,
        account_id: str,
        token: SecretStr,
        sender: str,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._url = f"{_API}/accounts/{account_id}/email/sending/send"
        self._token = token
        self._sender = sender
        self._transport = transport

    def send(self, message: MailMessage) -> None:
        body = {"to": message.to, "from": self._sender, "subject": message.subject,
                "text": message.text}
        headers = {"Authorization": f"Bearer {self._token.get_secret_value()}"}
        try:
            with httpx.Client(transport=self._transport, timeout=SEND_TIMEOUT_S) as client:
                answer = client.post(self._url, json=body, headers=headers)
        except httpx.HTTPError as error:
            raise MailNotSent(f"Cloudflare was not reached: {type(error).__name__}") from error
        if answer.status_code == 200 and _succeeded(answer):
            return
        raise MailNotSent(
            f"Cloudflare refused the email: HTTP {answer.status_code}, codes {_codes(answer)}")


def _payload(answer: httpx.Response) -> dict[str, object]:
    try:
        payload = answer.json()
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _succeeded(answer: httpx.Response) -> bool:
    return _payload(answer).get("success") is True


def _codes(answer: httpx.Response) -> list[object]:
    errors = _payload(answer).get("errors")
    if not isinstance(errors, list):
        return []
    return [error.get("code") for error in errors if isinstance(error, dict)]


def build_mailer(settings: Settings) -> Mailer | None:
    """The mailer when every email setting is set, else None: the account pages then
    refuse with `EMAIL_NOT_SET_UP` (§3.2)."""
    token = settings.cloudflare_email_token
    if not (settings.cloudflare_account_id and token and token.get_secret_value()
            and settings.mail_from):
        return None
    return CloudflareMailer(settings.cloudflare_account_id, token, settings.mail_from)


def missing_mail_settings(settings: Settings) -> list[str]:
    """The names of the email settings that are not set (never their values)."""
    token = settings.cloudflare_email_token
    given = {
        "cloudflare_account_id": bool(settings.cloudflare_account_id),
        "cloudflare_email_token": bool(token and token.get_secret_value()),
        "mail_from": bool(settings.mail_from),
    }
    return [name for name, present in given.items() if not present]
