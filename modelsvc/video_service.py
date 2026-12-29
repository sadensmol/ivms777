"""The anemica address and caller token Make video uses (design §5.1, §11.2): the pair
the administrator saved in Settings (`Settings.video_service_path`, written by `app`),
else the pair of the models service environment. The two values are one pair: a token
from one source is never sent to an address from the other."""

import enum
import json
import logging
from dataclasses import dataclass, field

from config import Settings

logger = logging.getLogger(__name__)

HINT_LENGTH = 4


class PairSource(enum.StrEnum):
    SETTINGS = "settings"
    ENVIRONMENT = "environment"
    NONE = "none"


@dataclass(frozen=True, slots=True, kw_only=True)
class VideoPair:
    """The anemica address and caller token in use; both empty when `source` is NONE."""

    url: str = field(repr=False)
    token: str = field(repr=False)
    source: PairSource

    @property
    def is_set(self) -> bool:
        return self.source is not PairSource.NONE


NO_PAIR = VideoPair(url="", token="", source=PairSource.NONE)


def _saved_pair(settings: Settings) -> VideoPair | None:
    path = settings.video_service_path
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning("the saved video service pair cannot be read (%s); the environment "
                       "pair applies", type(exc).__name__)
        return None
    if not isinstance(stored, dict):
        logger.warning("the saved video service pair is not an object; the environment "
                       "pair applies")
        return None
    url, token = stored.get("url"), stored.get("token")
    if not (isinstance(url, str) and isinstance(token, str) and url and token):
        return None
    return VideoPair(url=url, token=token, source=PairSource.SETTINGS)


def resolve_pair(settings: Settings) -> VideoPair:
    """The Settings pair when its file holds both values, else the environment pair
    when both values are set, else no pair."""
    saved = _saved_pair(settings)
    if saved is not None:
        return saved
    token = settings.anemica_api_key.get_secret_value() if settings.anemica_api_key else ""
    if settings.anemica_url and token:
        return VideoPair(url=settings.anemica_url, token=token, source=PairSource.ENVIRONMENT)
    return NO_PAIR


def token_hint(token: str) -> str | None:
    """The last 4 characters of a token, the only part Settings shows; none for a token
    so short that they would show it whole."""
    return token[-HINT_LENGTH:] if len(token) > HINT_LENGTH else None
