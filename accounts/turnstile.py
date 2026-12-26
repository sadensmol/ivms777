"""The Cloudflare Turnstile bot check of the public account forms (design §3.2)."""

import logging
from typing import Protocol

import httpx
from pydantic import SecretStr

from config import Settings

FORM_FIELD = "cf-turnstile-response"
VERIFY_TIMEOUT_S = 5.0
SITEVERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"

logger = logging.getLogger(__name__)


class Turnstile(Protocol):
    def passes(self, token: str, remote_ip: str | None) -> bool: ...


class CloudflareTurnstile:
    def __init__(self, secret: SecretStr, transport: httpx.BaseTransport | None = None) -> None:
        self._secret = secret
        self._transport = transport

    def passes(self, token: str, remote_ip: str | None) -> bool:
        """True only when Cloudflare confirms the check. An unreachable Cloudflare fails
        the check: the form stays closed rather than open to bots."""
        if not token:
            return False
        form = {"secret": self._secret.get_secret_value(), "response": token}
        if remote_ip:
            form["remoteip"] = remote_ip
        try:
            with httpx.Client(transport=self._transport, timeout=VERIFY_TIMEOUT_S) as client:
                answer = client.post(SITEVERIFY_URL, data=form)
            payload = answer.json()
        except (httpx.HTTPError, ValueError) as error:
            logger.warning("the Turnstile check could not be confirmed: %s",
                           type(error).__name__)
            return False
        if isinstance(payload, dict) and payload.get("success") is True:
            return True
        codes = payload.get("error-codes") if isinstance(payload, dict) else None
        logger.info("a Turnstile check failed: %s", codes)
        return False


def build_turnstile(settings: Settings) -> Turnstile | None:
    """The check when its site key and secret are set, else None: no check."""
    secret = settings.turnstile_secret
    if not (settings.turnstile_site_key and secret and secret.get_secret_value()):
        return None
    return CloudflareTurnstile(secret)
