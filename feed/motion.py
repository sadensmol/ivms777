"""The camera directions of a generated video (design §11.2).

ONE planner call writes, for every shot, a short English prompt for its motion, from the
story line under the shot, the photograph's description and its tags. A shot the answer
misses — or every shot, when the call fails — gets a template prompt built from the same
facts, so a failed call never fails the video.
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class ShotFacts:
    photo_id: int
    line: str
    description: str
    tags: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class MotionPrompt:
    photo_id: int
    prompt: str
    source: str   # "planner" | "template"


def template_prompt(facts: ShotFacts) -> str:
    """The prompt a shot gets when the planner gave it none."""
    return ""


def motion_prompts(client, planner_model: str,
                   shots: Sequence[ShotFacts]) -> list[MotionPrompt]:
    """One prompt per shot, in the shots' order. `client` is the models client the film
    build takes."""
    return []
