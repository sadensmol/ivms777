"""The Cloudflare Turnstile bot check of the public account forms (design §3.2)."""

from typing import Protocol

import httpx
from pydantic import SecretStr

from config import Settings

FORM_FIELD = "cf-turnstile-response"
VERIFY_TIMEOUT_S = 5.0


class Turnstile(Protocol):
    def passes(self, token: str, remote_ip: str | None) -> bool: ...


class CloudflareTurnstile:
    def __init__(self, secret: SecretStr, transport: httpx.BaseTransport | None = None) -> None:
        self._secret = secret
        self._transport = transport

    def passes(self, token: str, remote_ip: str | None) -> bool:
        return False


def build_turnstile(settings: Settings) -> Turnstile | None:
    """The check when its site key and secret are set, else None: no check."""
    return None
