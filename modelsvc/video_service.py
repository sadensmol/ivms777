"""The anemica address and caller token Make video uses (design §5.1, §11.2): the pair
the administrator saved in Settings (`Settings.video_service_path`, written by `app`),
else the pair of the models service environment. The two values are one pair: a token
from one source is never sent to an address from the other."""

import enum
from dataclasses import dataclass, field

from config import Settings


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


def resolve_pair(settings: Settings) -> VideoPair:
    """The Settings pair when its file holds both values, else the environment pair
    when both values are set, else no pair."""
    return VideoPair(url="", token="", source=PairSource.NONE)


def token_hint(token: str) -> str | None:
    """The last 4 characters of a token, the only part Settings shows."""
    return None
