"""The camera directions of a generated video (design §11.2).

ONE planner call writes, for every shot, a short English prompt for its motion, from the
story line under the shot, the photograph's description and its tags. A shot the answer
misses — or every shot, when the call fails — gets a template prompt built from the same
facts, so a failed call never fails the video.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from feed.conductor import _loads as loads_answer

logger = logging.getLogger(__name__)

# One line per shot goes into the prompt; a fact longer than this is cut so that a
# 40-shot film still fits the planner's context.
FACT_CHARS = 240
PROMPT_CHARS = 400
MOTION_SCHEMA = {
    "type": "object",
    "properties": {
        "shots": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"shot": {"type": "integer"}, "prompt": {"type": "string"}},
                "required": ["shot", "prompt"],
            },
        },
    },
    "required": ["shots"],
}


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
    parts = [f"{facts.description.strip().rstrip('.')}."] if facts.description.strip() else []
    if facts.tags:
        parts.append(f"Scene: {', '.join(facts.tags)}.")
    if facts.line.strip():
        parts.append(f"The moment: {facts.line.strip()}")
    parts.append("The people and things in the photograph move gently and naturally; "
                 "the camera moves slowly. Realistic, cinematic, soft natural light.")
    return " ".join(parts)


def motion_prompts(client, planner_model: str,
                   shots: Sequence[ShotFacts]) -> list[MotionPrompt]:
    """One prompt per shot, in the shots' order. `client` is the models client the film
    build takes."""
    written: dict[int, str] = {}
    if shots:
        try:
            raw = client.text_complete(
                planner_model, [{"role": "user", "content": _brief(shots)}],
                json_schema=MOTION_SCHEMA, temperature=0.5, max_tokens=150 * len(shots) + 200)
            written = _prompts(loads_answer(raw), len(shots))
        except Exception:  # a failed call costs only the planner's words, never the video
            logger.exception("the camera directions call failed; every shot gets its template")
    return [
        MotionPrompt(photo_id=facts.photo_id, prompt=written[index], source="planner")
        if index in written
        else MotionPrompt(photo_id=facts.photo_id, prompt=template_prompt(facts),
                          source="template")
        for index, facts in enumerate(shots, start=1)
    ]


def _brief(shots: Sequence[ShotFacts]) -> str:
    lines = [
        ("You direct the motion of a short film made from still photographs. An "
         "image-to-video model animates each photograph into a clip of a few seconds, "
         "steered by one English prompt. For every shot below, write that prompt: what in "
         "the photograph moves and how (people, water, leaves, light, smoke), and one slow "
         "camera move. Stay true to what the description says is in the picture: add no "
         "person, object or place it does not name. One or two sentences per shot."),
        ('Answer JSON only: {"shots": [{"shot": <number>, "prompt": "<prompt>"}]}, one '
         "entry per shot."),
        "",
    ]
    for index, facts in enumerate(shots, start=1):
        tags = ", ".join(facts.tags)
        lines.append(f"Shot {index}: description: {facts.description[:FACT_CHARS]} | tags: "
                     f"{tags[:FACT_CHARS]} | the story here: {facts.line[:FACT_CHARS]}")
    return "\n".join(lines)


def _prompts(payload: dict, count: int) -> dict[int, str]:
    """The usable prompts of an answer, by shot number from 1."""
    found: dict[int, str] = {}
    entries = payload.get("shots")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        number, prompt = entry.get("shot"), entry.get("prompt")
        if (isinstance(number, int) and 1 <= number <= count and isinstance(prompt, str)
                and prompt.strip()):
            found[number] = prompt.strip()[:PROMPT_CHARS]
    return found
