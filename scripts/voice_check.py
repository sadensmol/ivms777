"""Validate voice copy of any voice-copy model in the user's own stack (design §4.1, PLAN S9).

One run per model and clip, then one blind set over every run, then the key:

    uv run --no-sync python -m scripts.voice_check --wav /data/voice-en.wav --language en \\
        --cross --model omnivoice
    uv run --no-sync python -m scripts.voice_check --blind <run ids>
    uv run --no-sync python -m scripts.voice_check --unblind blind-<stamp>

A run selects the model in the voice slot and puts the old slot back at the end. It measures
Whisper first and then the voice model, each alone in memory: it unloads every resident unit,
reads a baseline of free memory, loads only that unit, and samples free memory while the unit
does its work. Whisper hears the clip; those words go to the voice model, as in a film. The
voice model speaks the fixed sentences with no stored conditioning (pass 1, "fresh"), is
unloaded, and speaks them again with the blob pass 1 built (pass 2, "restored"). The run lands
in `<data_dir>/voice-check/runs/<opaque id>/` and prints only its id and the count of passed
automatic checks, so no run tells which model it was.

`--blind` mixes the A/B pairs of all the given runs into one folder with a `scores.csv` sheet
and keeps the key in `keys/`. `--unblind` opens the key only when every score is filled in.

A thin client (CLAUDE.md § "One model process"): no torch, no model. Every call goes to the
models service the user's stack runs. It keeps its own small clip check because it lands
before the saved-voice store exists.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import os
import random
import re
import shutil
import statistics
import sys
import threading
import time
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from config import Settings
from models import catalog
from storage.wav import decode_wav

logger = logging.getLogger(__name__)

TOKEN = "check"  # pragma: allowlist secret
CLIP_SAMPLE_RATE = 48000
MAX_BYTES = 4 * 1024 * 1024
MIN_SECONDS, MAX_SECONDS = 5.0, 30.0
SILENCE_RMS = 0.00316  # -50 dBFS
ASR_UNIT, VOICE_UNIT = "asr", "voice"
SAMPLE_INTERVAL_S = 0.5
BASELINE_SAMPLES, BASELINE_GAP_S = 3, 1.0
ENSURE_TIMEOUT_S = 600.0
# A dead child (`modelsvc/torch_process.py`) or a governor refusal (`modelsvc/governor.py`).
FAILURE_MARKERS = ("worker died during", "cannot fit")
PASSES = ("fresh", "restored")
SCORE_COLUMNS = ("pair", "text language", "likeness", "naturalness", "wrong words",
                 "same voice")
YES, NO = ("yes", "y", "true", "1"), ("no", "n", "false", "0")

# The fixed test sentences of findings §10. Never change them: every result is compared
# against the same text.
SENTENCES: dict[str, list[tuple[str, str]]] = {
    "en": [
        ("EN-1", "We drove to the lake early on Saturday, before the fog had lifted."),
        ("EN-2", "Julia laughed when the dog jumped into the water for the third time."),
        ("EN-3", "It was the fourteenth of July, 2023, and nobody wanted to go home."),
        ("EN-4", "Was it really that cold, or do we only remember it that way?"),
        ("EN-5", ("The road wound through the hills for hours. Every turn showed another valley, "
                  "greener than the last. By evening we reached the old house, tired and happy, "
                  "and sat on the porch until the stars came out. Nobody said much. "
                  "Nobody needed to.")),
    ],
    "ru": [
        ("RU-1", "В субботу рано утром мы поехали к озеру, пока туман ещё не рассеялся."),
        ("RU-2", "Юля засмеялась, когда собака в третий раз прыгнула в воду."),
        ("RU-3", "Это было четырнадцатое июля 2023 года, и никто не хотел уезжать домой."),
        ("RU-4", "Неужели тогда было так холодно, или нам это только кажется?"),
        ("RU-5", ("Дорога часами петляла между холмами. За каждым поворотом открывалась новая "
                  "долина, зеленее прежней. К вечеру мы добрались до старого дома, усталые и "
                  "счастливые, и сидели на крыльце, пока не показались звёзды. Никто почти "
                  "ничего не говорил. Слова были не нужны.")),
    ],
}

# Help text only: what the user reads into the microphone (PLAN §2.7).
RECORDING_PROMPTS = {
    "en": "The quick morning light crept across the kitchen table. I poured a cup of coffee, "
          "opened the window, and listened to the city slowly waking up below.",
    "ru": "Утренний свет медленно скользил по кухонному столу. За окном понемногу просыпался "
          "город, а в комнате пахло свежим кофе и тёплым хлебом.",
}

# The speed rule of each profile (U3). Cloud has none of its own and takes the mac rule.
RTF_MAX = {"jetson": 3.0, "mac": 1.0}


class ClipError(ValueError):
    """The clip breaks the example contract (§2.7). The message names what was found."""


class CheckRefused(RuntimeError):
    """The service is not in a state to measure in: busy, a unit leased, or a unit still
    resident after the unloads. Nothing is saved."""


class BlindError(ValueError):
    """`--blind` or `--unblind` cannot go on; the message says why."""


class UnitFailed(RuntimeError):
    """A unit failed to load or to do its work: the run stops and is saved as failed."""

    def __init__(self, unit: str, stage: str, reason: str) -> None:
        super().__init__(f"{unit} {stage}: {reason}")
        self.unit = unit
        self.step = f"{unit} {stage}"
        self.reason = reason


class ModelsService(Protocol):
    def models_state(self) -> dict: ...

    def set_slots(self, slots: dict) -> dict: ...

    def model_ensure(self, name: str, *, timeout: float = ...) -> None: ...

    def model_unload(self, name: str) -> None: ...

    def transcribe(self, audio: bytes, language: str) -> dict: ...

    def speak(self, text: str, language: str = ..., voice: str | None = ...,
              segments: list[str] | None = ..., voices: list[str | None] | None = ..., *,
              references: dict | None = ...) -> dict: ...


# Reads `free_mb` while it runs the operation; returns every reading.
Sampler = Callable[[Callable[[], float], Callable[[], None]], list[float]]


@dataclass(frozen=True)
class Clip:
    data: bytes
    sha256: str
    seconds: float
    rms: float


@dataclass(frozen=True)
class Call:
    """One `/speak` call of a pass."""

    id: str
    language: str
    text: str
    segments: list[str] | None
    cross: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class SpeedRule:
    rtf_max: float
    text: str


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckRequest:
    clip: Clip
    language: str
    model: str
    profile: str
    root: Path
    cross: bool = False
    words: bool = True


def sample_free_mb(read: Callable[[], float], operation: Callable[[], None], *,
                   interval: float = SAMPLE_INTERVAL_S) -> list[float]:
    """Read free memory now and every `interval` seconds while `operation` runs."""
    samples: list[float] = []
    stop = threading.Event()

    def loop() -> None:
        while True:
            try:
                samples.append(read())
            except httpx.HTTPError as exc:
                logger.warning("a free-memory sample failed: %s", exc)
            if stop.wait(interval):
                return

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        operation()
    finally:
        stop.set()
        thread.join()
    return samples


@dataclass(frozen=True, slots=True, kw_only=True)
class Bench:
    """The models service and the instruments a run reads it with."""

    client: ModelsService
    rng: random.Random = field(default_factory=random.Random)
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    sampler: Sampler = sample_free_mb


def check_clip(data: bytes) -> Clip:
    """The clip contract of `add_example` (§2.7): ≤ 4 MiB, an uncompressed 16-bit mono
    48 kHz WAV with every frame present, 5-30 s long and not silent."""
    if len(data) > MAX_BYTES:
        raise ClipError(f"The clip is {len(data)} bytes; the limit is {MAX_BYTES} bytes.")
    try:
        with wave.open(io.BytesIO(data), "rb") as handle:
            comptype = handle.getcomptype()
            width = handle.getsampwidth()
            channels = handle.getnchannels()
            rate = handle.getframerate()
            nframes = handle.getnframes()
            payload = handle.readframes(nframes)
    except (wave.Error, EOFError) as exc:
        raise ClipError("This file is not a WAV file.") from exc
    if comptype != "NONE" or width != 2 or channels != 1 or rate != CLIP_SAMPLE_RATE:
        found = "compressed" if comptype != "NONE" else f"{width * 8}-bit"
        layout = "mono" if channels == 1 else ("stereo" if channels == 2 else f"{channels}-channel")
        raise ClipError(
            f"The clip must be mono 16-bit PCM at {CLIP_SAMPLE_RATE} Hz; "
            f"this file is {found} {layout} at {rate} Hz."
        )
    if nframes <= 0:
        raise ClipError("The clip has no audio frames.")
    if len(payload) != nframes * 2:
        raise ClipError(
            f"The clip is truncated: its header declares {nframes} frames, "
            f"but only {len(payload) // 2} are present."
        )
    seconds = nframes / rate
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        raise ClipError(
            f"The clip is {seconds:.2f} s long; it must be {MIN_SECONDS:g}-{MAX_SECONDS:g} s."
        )
    samples, _rate = decode_wav(data)
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms < SILENCE_RMS:
        raise ClipError(f"The clip is silent: RMS {_dbfs(rms):.1f} dBFS is below -50 dBFS.")
    return Clip(data=data, sha256=hashlib.sha256(data).hexdigest(), seconds=seconds, rms=rms)


def split_sentences(text: str) -> list[str]:
    """The passages of EN-5 / RU-5, one per sentence, for the 5-segment call."""
    return [part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part]


def plan_calls(language: str, cross: bool) -> list[Call]:
    """The calls of ONE pass, in order: the language's sentences, its long sentence as
    5 segments in one call, then (with `--cross`) the other language's sentences."""
    calls = [Call(sid, language, text, None, False) for sid, text in SENTENCES[language]]
    long_id, long_text = SENTENCES[language][-1]
    calls.append(Call(f"{long_id}-segments", language, long_text,
                      split_sentences(long_text), False))
    if cross:
        other = "ru" if language == "en" else "en"
        calls += [Call(sid, other, text, None, True) for sid, text in SENTENCES[other]]
    return calls


def speed_rule(profile: str) -> SpeedRule:
    if profile in RTF_MAX:
        return SpeedRule(rtf_max=RTF_MAX[profile], text=f"the {profile} rule")
    return SpeedRule(rtf_max=RTF_MAX["mac"],
                     text=f"{profile} has no rule of its own; the mac rule applies")


def thresholds(profile: str) -> str:
    """The pass rules of U3, with the speed rule of `profile`."""
    rule = speed_rule(profile)
    return (
        "PASS needs: same-language mean likeness >= 4 and naturalness >= 4 in en and in ru; "
        "<= 1 wrong word per sentence; fresh and restored judged the same voice; "
        f"RTF <= {rule.rtf_max:.1f} ({rule.text}). Cross-language results are reported only."
    )


def wav_metrics(data: bytes) -> dict:
    """Duration, header sample rate, byte count, RMS and NaN of one reply WAV."""
    with wave.open(io.BytesIO(data), "rb") as handle:
        rate = handle.getframerate()
        seconds = handle.getnframes() / rate if rate else 0.0
    samples, _rate = decode_wav(data)
    nan = bool(np.isnan(samples).any())
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if samples.size else 0.0
    return {"duration_s": round(seconds, 3), "wav_sample_rate": rate, "bytes": len(data),
            "rms": round(rms, 6), "rms_dbfs": round(_dbfs(rms), 1) if rms > 0 else None, "nan": nan,
            "silent": rms < SILENCE_RMS}


def segments_monotonic(segments: list[dict], expected: int | None) -> bool:
    """Every passage has `start <= end` and starts no earlier than the one before ends;
    with `expected`, exactly that many passages came back."""
    if expected is not None and len(segments) != expected:
        return False
    previous_end = 0.0
    for segment in segments:
        start, end = float(segment["start"]), float(segment["end"])
        if start > end or start < previous_end - 1e-3:
            return False
        previous_end = end
    return True


def is_void(reply: dict, model: str, revision: str | None) -> bool:
    """Findings §10 "Declared identity": a reply from any other model or Hub commit than
    the selected one proves nothing about it and is neither a pass nor a fail."""
    return reply.get("model") != model or reply.get("revision") != revision


def reference(clip: Clip, language: str, transcript: str | None,
              conditioning: list[dict]) -> dict:
    return {TOKEN: {"audio": clip.data, "sha256": clip.sha256, "language": language,
                    "transcript": transcript, "conditioning": conditioning}}


def baseline_free_mb(read: Callable[[], float], sleep: Callable[[float], None]) -> float:
    """The median of three `free_mb` reads 1 s apart: one read is one noisy `psutil` call."""
    samples = [read()]
    for _ in range(BASELINE_SAMPLES - 1):
        sleep(BASELINE_GAP_S)
        samples.append(read())
    return statistics.median(samples)


def is_dead_child_or_refusal(reason: str) -> bool:
    return any(marker in reason for marker in FAILURE_MARKERS)


def _dbfs(rms: float) -> float:
    return 20 * math.log10(rms) if rms > 0 else float("-inf")


def _reason(exc: Exception) -> str:
    """The first line of what failed. An HTTP error carries the service's own `detail`,
    which names a dead child or a refusal; the exception text alone does not."""
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            body = exc.response.json()
        except ValueError:
            body = None
        detail = body.get("detail") if isinstance(body, dict) else None
        text = str(detail) if detail else exc.response.text
        if text.strip():
            return f"{exc.response.status_code} {text.strip().splitlines()[0]}"
    text = str(exc).strip()
    return text.splitlines()[0] if text else repr(exc)


def _refuse_busy(state: dict) -> None:
    if state.get("active"):
        raise CheckRefused(f"the models service is busy ({state['active']}); "
                           "run the check while the app is idle")


def _isolate(client: ModelsService, unit: str) -> None:
    """Unload every resident unit, so `unit` is measured alone (main: plan review 1)."""
    state = client.models_state()
    _refuse_busy(state)
    for name in state.get("resident") or []:
        try:
            client.model_unload(name)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 409:
                raise CheckRefused(f"{name} is leased ({_reason(exc)}); "
                                   "run the check while the app is idle") from exc
            raise
    left = client.models_state().get("resident") or []
    if left:
        raise CheckRefused(f"still resident after the unloads: {', '.join(left)}")


def measure_unit(bench: Bench, unit: str, operation: Callable[[], None]) -> dict:
    """Load `unit` alone, run its representative operation while sampling free memory, and
    unload it. The load cost and the observed peak count only when every baseline read saw
    nothing resident, every read from the load to the end of the operation saw exactly
    `[unit]`, and the operation was sampled at least once."""
    client = bench.client
    _isolate(client, unit)
    others: list[list[str]] = []

    def free_mb_with(expected: list[str]) -> Callable[[], float]:
        """A `free_mb` read that notes every resident set other than `expected`."""
        def read() -> float:
            state = client.models_state()
            if sorted(state.get("resident") or []) != expected:
                others.append(sorted(state.get("resident") or []))
            return state["free_mb"]
        return read

    baseline = baseline_free_mb(free_mb_with([]), bench.sleep)
    started = bench.clock()
    try:
        client.model_ensure(unit, timeout=ENSURE_TIMEOUT_S)
    except httpx.HTTPError as exc:
        raise UnitFailed(unit, "load", _reason(exc)) from exc
    load_s = bench.clock() - started
    after = client.models_state()
    changed = sorted(set(after.get("resident") or []) ^ {unit})
    try:
        samples = bench.sampler(free_mb_with([unit]), operation)
    except httpx.HTTPError as exc:
        raise UnitFailed(unit, "operation", _reason(exc)) from exc
    free_mb_with([unit])()  # the resident set once the operation is done
    client.model_unload(unit)
    free_after = after["free_mb"]
    if changed:
        note = f"evicted or extra units: {', '.join(changed)} — not a cost"
    elif others:
        note = "another unit was resident during the measurement — not a cost"
    elif not samples:
        note = "no free-memory sample during the operation — not a cost"
    else:
        note = None
    measured = note is None
    return {
        "unit": unit,
        "baseline_free_mb": baseline,
        "load_s": round(load_s, 3),
        "free_mb_after_load": free_after,
        "resident_after_load": after.get("resident") or [],
        "load_cost_mb": round(baseline - free_after, 1) if measured else None,
        "observed_peak_mb": round(free_after - min(samples), 1) if measured else None,
        "samples": len(samples),
        "note": note,
    }


def _speak(bench: Bench, call: Call, refs: dict, expected: dict) -> tuple[dict, dict | None]:
    """`(row, reply)` for one call. A failed call is a row with `error`, not a crash:
    one bad sentence must not hide the results of the others."""
    row: dict = {"id": call.id, "language": call.language, "cross": call.cross,
                 "chars": len(call.text), "segments_sent": len(call.segments or [])}
    started = bench.clock()
    try:
        reply = bench.client.speak(call.text, call.language, TOKEN, call.segments, None,
                                   references=refs)
    except Exception as exc:  # noqa: BLE001 - every reason is reported, none swallowed
        row["wall_s"] = round(bench.clock() - started, 3)
        row["error"] = _reason(exc)
        return row, None
    wall = bench.clock() - started
    metrics = wav_metrics(reply["audio"])
    state = (reply.get("conditioning") or {}).get(TOKEN) or {}
    seconds = metrics["duration_s"]
    row.update(metrics)
    row.update({
        "sample_rate": reply.get("sample_rate"),
        "model": reply.get("model"),
        "revision": reply.get("revision"),
        "conditioning_state": state.get("state"),
        "conditioning_reason": state.get("reason"),
        "wall_s": round(wall, 3),
        "rtf": round(wall / seconds, 3) if seconds else None,
        "chars_per_s": round(len(call.text) / seconds, 2) if seconds else None,
        "segments_monotonic": segments_monotonic(
            reply.get("segments") or [], len(call.segments) if call.segments else None),
        "void": is_void(reply, expected["model"], expected["revision"]),
    })
    return row, reply


def run_check(bench: Bench, request: CheckRequest) -> dict:
    """Select the model, measure Whisper and then the voice model alone, speak both passes,
    put the old voice slot back, and save the run under `<root>/runs/<opaque id>/`.
    Returns the report; `CheckRefused` means nothing was measured or saved."""
    client = bench.client
    revision = catalog.get("voice", request.model).source.revision
    expected = {"model": request.model, "revision": revision}
    calls = plan_calls(request.language, request.cross)
    planned = [ASR_UNIT, VOICE_UNIT] if request.words else [VOICE_UNIT]
    units: dict[str, dict] = {unit: {"unit": unit} for unit in planned}
    failures: list[dict] = []
    rows: list[dict] = []
    audio: dict[tuple[str, str], bytes] = {}
    heard: dict | None = None
    blob: dict | None = None

    def speak_pass(which: str, stored: list[dict]) -> None:
        """One pass; keeps the first blob a call built."""
        nonlocal blob
        transcript = heard["text"] if heard else None
        refs = reference(request.clip, request.language, transcript, stored)
        for call in calls:
            row, reply = _speak(bench, call, refs, expected)
            row["pass"] = which
            rows.append(row)
            if reply is None:
                continue
            audio[(call.id, which)] = reply["audio"]
            state = (reply.get("conditioning") or {}).get(TOKEN) or {}
            if blob is None and state.get("blob"):
                blob = {"model": state["model"], "revision": state["revision"],
                        "blob": state["blob"]}

    # A slot change unloads the old voice child, so a busy service is refused before it.
    state = client.models_state()
    _refuse_busy(state)
    old_voice = (state.get("slots") or {}).get("voice")
    client.set_slots({"voice": request.model})
    try:
        if request.words:
            def hear() -> None:
                nonlocal heard
                heard = client.transcribe(request.clip.data, request.language)

            units[ASR_UNIT] = measure_unit(bench, ASR_UNIT, hear)
        units[VOICE_UNIT] = measure_unit(bench, VOICE_UNIT, lambda: speak_pass("fresh", []))
        # Pass 2 — restored: the voice unit was unloaded, so a fresh child gets the blob.
        speak_pass("restored", [blob] if blob else [])
    except UnitFailed as exc:
        failures.append({"step": exc.step, "error": exc.reason})
        units[exc.unit] |= {"error": exc.reason}
        done = {(row["id"], row["pass"]) for row in rows}
        rows += [{"id": call.id, "language": call.language, "cross": call.cross,
                  "pass": which, "error": f"not run: {exc.step} failed"}
                 for which in PASSES for call in calls if (call.id, which) not in done]
    finally:
        if old_voice and old_voice != request.model:
            client.set_slots({"voice": old_voice})

    for row in rows:
        row["file"] = None if "error" in row else f"{row['id']}-{row['pass']}.wav"
    fresh = [row for row in rows if row["pass"] == "fresh" and "error" not in row]
    seconds = sum(row["duration_s"] for row in fresh)
    rule = speed_rule(request.profile)
    report = {
        "clip": {"sha256": request.clip.sha256, "seconds": round(request.clip.seconds, 3),
                 "rms_dbfs": round(_dbfs(request.clip.rms), 1), "language": request.language},
        "profile": request.profile,
        "expected": expected,
        "speed_rule": {"rtf_max": rule.rtf_max, "text": rule.text},
        "heard": heard,
        "units": units,
        "failures": failures,
        "calls": rows,
        "rtf": round(sum(row["wall_s"] for row in fresh) / seconds, 3) if seconds else None,
        "checks": automatic_checks(rows, units, failures),
        "thresholds": thresholds(request.profile),
    }
    run_dir = _new_run_dir(request.root / "runs", bench.rng)
    report["run_id"] = run_dir.name
    for (call_id, which), data in audio.items():
        (run_dir / f"{call_id}-{which}.wav").write_bytes(data)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def _new_run_dir(runs: Path, rng: random.Random) -> Path:
    """An opaque id: the path must not say which model the run is."""
    runs.mkdir(parents=True, exist_ok=True)
    while True:
        run_dir = runs / f"{rng.getrandbits(32):08x}"
        try:
            run_dir.mkdir()
        except FileExistsError:
            continue
        return run_dir


def automatic_checks(rows: list[dict], units: Mapping[str, dict],
                     failures: list[dict]) -> dict[str, bool]:
    """The machine-checkable half of §6.1 step 4. The other half is the user's ears."""
    ok = [row for row in rows if "error" not in row]
    reasons = [f["error"] for f in failures] + [row["error"] for row in rows if "error" in row]
    return {
        "every call answered": len(ok) == len(rows),
        "no VOID reply": all(not row["void"] for row in ok),
        "sample rate matches the WAV": all(row["sample_rate"] == row["wav_sample_rate"]
                                           for row in ok),
        "audio, not silent, no NaN": all(
            row["duration_s"] > 0 and not row["silent"] and not row["nan"] for row in ok),
        "segments monotonic": all(row["segments_monotonic"] for row in ok),
        "pass 1 built": all(row["conditioning_state"] == "built"
                            for row in ok if row["pass"] == "fresh"),
        "pass 2 restored": all(row["conditioning_state"] == "restored"
                               for row in ok if row["pass"] == "restored"),
        "every unit measured alone": all(
            unit.get("load_cost_mb") is not None and unit.get("observed_peak_mb") is not None
            for unit in units.values()),
        "no dead child or headroom refusal": not any(
            is_dead_child_or_refusal(reason) for reason in reasons),
    }


def format_run(report: dict) -> str:
    """Only the id and the count: anything more would tell which model the run was."""
    passed = sum(report["checks"].values())
    return f"run {report['run_id']}: {passed}/{len(report['checks'])} automatic checks passed"


def build_blind(root: Path, run_ids: Sequence[str], rng: random.Random) -> Path:
    """One listening set over every A/B pair of `run_ids`, shuffled across runs, renamed,
    with an empty `scores.csv`; the key goes to `<root>/keys/`, outside the set."""
    runs = list(dict.fromkeys(run_ids))
    pairs: list[dict] = []
    for run_id in runs:
        report_path = root / "runs" / run_id / "report.json"
        if not report_path.is_file():
            raise BlindError(f"no run {run_id} under {root / 'runs'}")
        takes: dict[str, dict[str, dict]] = {}
        for row in json.loads(report_path.read_text())["calls"]:
            if "error" not in row:
                takes.setdefault(row["id"], {})[row["pass"]] = row
        pairs += [{"run": run_id, "call": call_id, "language": by_pass["fresh"]["language"]}
                  for call_id, by_pass in takes.items() if set(by_pass) == set(PASSES)]
    if not pairs:
        raise BlindError("the runs hold no pair with both a fresh and a restored take")
    rng.shuffle(pairs)

    name = f"blind-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    blind_dir = root / name
    key_path = root / "keys" / f"{name}.json"
    if blind_dir.exists() or key_path.exists():
        raise BlindError(f"{blind_dir} exists already; wait a second and run --blind again")
    blind_dir.mkdir(parents=True)
    key: dict[str, dict] = {}
    for number, pair in enumerate(pairs, start=1):
        label = f"{number:03d}"
        order = list(PASSES)
        rng.shuffle(order)
        for side, which in zip(("A", "B"), order):
            source = root / "runs" / pair["run"] / f"{pair['call']}-{which}.wav"
            shutil.copyfile(source, blind_dir / f"{label}-{side}.wav")
        key[label] = pair | {"A": order[0], "B": order[1]}
    with (blind_dir / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(SCORE_COLUMNS)
        writer.writerows([label, pair["language"], "", "", "", ""] for label, pair in key.items())
    key_path.parent.mkdir(parents=True, exist_ok=True)
    # Every run, also one with no pair: a failed run must still reach the verdict.
    key_path.write_text(json.dumps({"runs": runs, "pairs": key}, indent=2) + "\n")
    return blind_dir


def _read_scores(path: Path, labels: Sequence[str]) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {row["pair"].strip(): row for row in csv.DictReader(handle)}
    missing = [label for label in labels if label not in rows]
    if missing:
        raise BlindError(f"scores.csv has no row for pair {', '.join(missing)}")
    empty = [label for label in labels
             if any(not (rows[label].get(column) or "").strip() for column in SCORE_COLUMNS[2:])]
    if empty:
        raise BlindError(f"score every pair before the key opens; empty: {', '.join(empty)}")
    scores: dict[str, dict] = {}
    for label in labels:
        row = rows[label]
        same = row["same voice"].strip().lower()
        try:
            likeness, naturalness = float(row["likeness"]), float(row["naturalness"])
            wrong = int(row["wrong words"])
        except ValueError as exc:
            raise BlindError(f"pair {label}: a score is not a number ({exc})") from exc
        if not (1 <= likeness <= 5 and 1 <= naturalness <= 5) or wrong < 0 or same not in YES + NO:
            raise BlindError(f"pair {label}: likeness and naturalness are 1-5, wrong words "
                             "0 or more, same voice yes or no")
        scores[label] = {"likeness": likeness, "naturalness": naturalness, "wrong": wrong,
                         "same": same in YES}
    return scores


def unblind(root: Path, name: str) -> str:
    """The scored blind set joined with its key and the run reports: the results per
    candidate and clip language, scored from same-language pairs only."""
    blind_dir = root / name
    key_path = root / "keys" / f"{name}.json"
    if not key_path.is_file() or not (blind_dir / "scores.csv").is_file():
        raise BlindError(f"no blind set {name} under {root}")
    document = json.loads(key_path.read_text())
    key = document["pairs"]
    scores = _read_scores(blind_dir / "scores.csv", list(key))
    reports = {run_id: json.loads((root / "runs" / run_id / "report.json").read_text())
               for run_id in document["runs"]}

    groups: dict[tuple[str, str], dict] = {}
    for run_id, report in reports.items():
        group = groups.setdefault((report["expected"]["model"], report["clip"]["language"]),
                                  {"runs": [], "same": [], "cross": [], "pairs": {}})
        group["runs"].append(report)
        group["pairs"][run_id] = 0
    for label, pair in key.items():
        report = reports[pair["run"]]
        group = groups[(report["expected"]["model"], report["clip"]["language"])]
        side = "same" if pair["language"] == report["clip"]["language"] else "cross"
        group[side].append(scores[label])
        group["pairs"][pair["run"]] += 1

    lines: list[str] = []
    verdicts: dict[str, dict[str, bool]] = {}
    for (model, language), group in sorted(groups.items()):
        passed, text = _group_result(group)
        verdicts.setdefault(model, {})[language] = passed
        lines.append(f"{model} · {language}: {'PASS' if passed else 'FAIL'}")
        lines += [f"  {line}" for line in text]
    lines.append("")
    for model, by_language in sorted(verdicts.items()):
        parts = [f"{language} {('PASS' if by_language[language] else 'FAIL')}"
                 if language in by_language else f"{language} no run"
                 for language in sorted(SENTENCES)]
        whole = all(by_language.get(language, False) for language in SENTENCES)
        lines.append(f"{model}: {'PASS' if whole else 'FAIL'} ({', '.join(parts)})")
    lines.append("")
    lines += sorted({report["thresholds"] for report in reports.values()})
    return "\n".join(lines)


def _group_result(group: dict) -> tuple[bool, list[str]]:
    """The verdict of one candidate in one clip language against U3, and its lines. Any
    failed run, or a run with no pair, fails the group."""
    same, cross, runs = group["same"], group["cross"], group["runs"]
    lines = [f"runs: {', '.join(report['run_id'] for report in runs)}"]
    passed = bool(same)
    if same:
        likeness = statistics.mean(score["likeness"] for score in same)
        naturalness = statistics.mean(score["naturalness"] for score in same)
        wrong = max(score["wrong"] for score in same)
        alike = sum(score["same"] for score in same)
        passed = (likeness >= 4 and naturalness >= 4 and wrong <= 1 and alike == len(same))
        lines.append(f"same-language ({len(same)} pairs): likeness {likeness:.2f}, "
                     f"naturalness {naturalness:.2f}, most wrong words {wrong}, "
                     f"same voice {alike}/{len(same)}")
    else:
        lines.append("same-language: no scored pair")
    if cross:
        lines.append(f"cross-language, reported only ({len(cross)} pairs): likeness "
                     f"{statistics.mean(s['likeness'] for s in cross):.2f}, naturalness "
                     f"{statistics.mean(s['naturalness'] for s in cross):.2f}")
    for report in runs:
        checks = report["checks"]
        rule = report["speed_rule"]
        rtf = report["rtf"]
        pairs = group["pairs"][report["run_id"]]
        passed = (passed and all(checks.values()) and not report["failures"] and pairs > 0
                  and rtf is not None and rtf <= rule["rtf_max"])
        failed = [name for name, ok in checks.items() if not ok]
        lines.append(f"run {report['run_id']}: {pairs} pairs, automatic checks "
                     f"{sum(checks.values())}/{len(checks)}"
                     + (f" (failed: {', '.join(failed)})" if failed else ""))
        lines += [f"  failed: {failure['step']}: {failure['error']}"
                  for failure in report["failures"]]
        lines.append(f"  speed: RTF {'-' if rtf is None else f'{rtf:.2f}'} "
                     f"(RTF <= {rule['rtf_max']:.1f}, {rule['text']})")
        lines += [f"  {_unit_line(unit)}" for unit in report["units"].values()]
    return passed, lines


def _unit_line(unit: dict) -> str:
    if "error" in unit:
        return f"{unit['unit']}: failed: {unit['error']}"
    if "load_s" not in unit:
        return f"{unit['unit']}: not reached"
    if unit["load_cost_mb"] is None:
        return f"{unit['unit']}: cold load {unit['load_s']:.1f} s; {unit['note']}"
    peak = unit["observed_peak_mb"]
    return (f"{unit['unit']}: load cost {unit['load_cost_mb']:.0f} MB, cold load "
            f"{unit['load_s']:.1f} s, observed peak "
            f"{'-' if peak is None else f'{peak:.0f} MB'} above the load")


def _data_dir(settings: Settings) -> Path:
    """The data dir of the user's stack. A plain shell on a mac has no
    `IVMS777_DATA_DIR`, and `Settings` then means the container path `/data`; `make up`
    uses `~/.ivms777` there, so this does too."""
    if "IVMS777_DATA_DIR" not in os.environ and settings.profile == "mac":
        return Path.home() / ".ivms777"
    return settings.data_dir


def _model_for(key: str | None, profile: str, language: str) -> str:
    """The model to check: `key`, or the profile's voice-copy entry for `language`."""
    if key is None:
        entry = catalog.cloning_entry_for(profile, language)
        if entry is None:
            raise ValueError(f"no voice-copy model speaks {language} on {profile}")
        return entry.key
    if not catalog.has("voice", key) or not catalog.get("voice", key).clones:
        raise ValueError(f"{key} is not a voice-copy model")
    if profile not in catalog.get("voice", key).profiles:
        raise ValueError(f"{key} is not offered on {profile}")
    return key


def main(argv: list[str] | None = None, *, client: ModelsService | None = None,
         settings: Settings | None = None, rng: random.Random | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate voice copy of any voice-copy model in the running models "
                    "service, blind to the candidate: one run per model and clip, then one "
                    "blind set over all runs, then the key.",
        epilog=(
            "Usage, in this order (S11):\n"
            "  python -m scripts.voice_check --wav /data/voice-en.wav --language en --cross "
            "--model omnivoice\n"
            "  python -m scripts.voice_check --blind <run ids>\n"
            "  (listen to every pair and fill scores.csv)\n"
            "  python -m scripts.voice_check --unblind blind-<stamp>\n"
            "Do not open voice-check/runs/ or voice-check/keys/ before --unblind.\n"
            f"Speed rule: RTF <= {RTF_MAX['jetson']:.1f} on jetson, <= {RTF_MAX['mac']:.1f} on "
            "mac; cloud takes the mac rule.\n"
            "Record 12-15 s in a quiet room, reading once:\n"
            f"  en: {RECORDING_PROMPTS['en']}\n"
            f"  ru: {RECORDING_PROMPTS['ru']}\n"
            "Convert it: afconvert -f WAVE -d LEI16@48000 -c 1 in.m4a ~/voice-en.wav"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wav", type=Path,
                      help="run the check on this clip: mono 16-bit PCM WAV at 48000 Hz, 5-30 s")
    mode.add_argument("--blind", nargs="+", metavar="RUN_ID",
                      help="build one blind listening set from these runs")
    mode.add_argument("--unblind", metavar="BLIND",
                      help="open the key of this scored blind set (blind-<stamp>)")
    parser.add_argument("--language", choices=sorted(SENTENCES),
                        help="the language spoken in the clip (with --wav)")
    parser.add_argument("--model", default=None,
                        help="the voice-copy model to check (default: the profile's voice-copy "
                             "model for the clip's language)")
    parser.add_argument("--cross", action="store_true",
                        help="also speak the other language's sentences (reported only)")
    parser.add_argument("--no-words", dest="words", action="store_false",
                        help="send the clip with no heard words and skip Whisper")
    args = parser.parse_args(argv)
    if args.wav is not None and args.language is None:
        parser.error("--wav needs --language")

    settings = settings or Settings()
    root = _data_dir(settings) / "voice-check"
    rng = rng or random.Random()
    if args.blind:
        try:
            blind_dir = build_blind(root, args.blind, rng)
        except BlindError as exc:
            print(f"  ! {exc}", file=sys.stderr)
            return 1
        print(f"Blind set: {blind_dir}\nListen to every A/B pair, fill in scores.csv, then run "
              f"--unblind {blind_dir.name}.")
        return 0
    if args.unblind:
        try:
            print(unblind(root, Path(args.unblind).name))
        except BlindError as exc:
            print(f"  ! {exc}", file=sys.stderr)
            return 1
        return 0

    try:
        clip = check_clip(args.wav.read_bytes())
    except (OSError, ClipError) as exc:
        print(f"  ! {args.wav}: {exc}", file=sys.stderr)
        return 1
    try:
        model = _model_for(args.model, settings.profile, args.language)
    except ValueError as exc:
        print(f"  ! {exc}", file=sys.stderr)
        return 1
    bench = Bench(client=client or settings.build_models_client(), rng=rng)
    request = CheckRequest(clip=clip, language=args.language, model=model,
                           profile=settings.profile, root=root, cross=args.cross,
                           words=args.words)
    try:
        report = run_check(bench, request)
    except CheckRefused as exc:
        print(f"  ! the check did not start: {exc}", file=sys.stderr)
        return 1
    except httpx.HTTPError as exc:
        print(f"  ! the models service at {settings.models_base_url} failed: {_reason(exc)}",
              file=sys.stderr)
        return 1
    print(format_run(report))
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
