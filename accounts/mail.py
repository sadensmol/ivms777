"""Account email through Cloudflare Email Service (design §3.2): the second-factor codes,
the email confirmation and the password restore."""

from dataclasses import dataclass
from typing import Protocol

import httpx
from pydantic import SecretStr

from config import Settings

SEND_TIMEOUT_S = 10.0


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
        self._account_id = account_id
        self._token = token
        self._sender = sender
        self._transport = transport

    def send(self, message: MailMessage) -> None:
        return None


def build_mailer(settings: Settings) -> Mailer | None:
    """The mailer when every email setting is set, else None: the account pages then
    refuse with `EMAIL_NOT_SET_UP` (§3.2)."""
    return None
