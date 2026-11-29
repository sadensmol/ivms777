import csv
import io
import itertools
import json
import random
import struct
import threading
import wave

import httpx
import numpy as np
import pytest

from config import Settings
from models import catalog
from scripts import voice_check
from scripts.voice_check import (
    Bench,
    BlindError,
    CheckRefused,
    CheckRequest,
    ClipError,
    baseline_free_mb,
    build_blind,
    check_clip,
    is_void,
    plan_calls,
    run_check,
    sample_free_mb,
    segments_monotonic,
    split_sentences,
    thresholds,
    unblind,
    wav_metrics,
)
from storage.wav import encode_wav

OMNIVOICE, QWEN = "omnivoice", "qwen3-tts-0.6b-base"
OLD_VOICE = "kokoro-82m"
REVISION = catalog.get("voice", OMNIVOICE).source.revision
HEARD = "the words whisper heard in the clip"
TOTAL_MB = 20000.0
COSTS = {"asr": 4000.0, "voice": 3000.0, "text": 2000.0, "image_embed": 500.0}
CALLS = len(plan_calls("en", False))


def tone(seconds: float, rate: int = 48000, amplitude: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def clip_bytes(seconds: float = 12.0, rate: int = 48000, channels: int = 1,
               width: int = 2) -> bytes:
    frames = int(seconds * rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        if width == 2:
            samples = (tone(seconds, rate) * 32767).astype(np.int16)
            handle.writeframes(np.repeat(samples, channels).tobytes())
        else:
            handle.writeframes(b"\x10" * (frames * channels * width))
    return buffer.getvalue()


def http_error(status: int, detail: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://models.test/call")
    response = httpx.Response(status, json={"detail": detail}, request=request)
    return httpx.HTTPStatusError(f"{status}", request=request, response=response)


class FakeClient:
    """A models service stand-in. Free memory is the total minus the cost of each resident
    unit; a speak loads the voice unit, builds a blob with no stored conditioning and
    restores when handed it back. It answers as the model in the voice slot."""

    def __init__(self, *, model: str | None = None, revision: str | None = None,
                 rate: int = 48000, claimed_rate: int | None = None,
                 resident=(), active: str | None = None) -> None:
        self.model, self.revision = model, revision
        self.rate, self.claimed_rate = rate, claimed_rate
        self.resident = list(resident)
        self.active = active
        self.slots = {"voice": OLD_VOICE}
        self.errors: dict[str, Exception] = {}
        self.sticky: set[str] = set()
        self.extra_on_ensure: list[str] = []
        self.evicted_on_ensure = False
        self.events: list[tuple] = []

    def models_state(self) -> dict:
        self.events.append(("state",))
        return {"resident": list(self.resident), "active": self.active,
                "free_mb": TOTAL_MB - sum(COSTS[unit] for unit in self.resident),
                "slots": dict(self.slots)}

    def set_slots(self, slots: dict) -> dict:
        self.events.append(("slots", dict(slots)))
        # As `SlotManager.apply`: a new voice model unloads the old voice child.
        if slots.get("voice", self.slots["voice"]) != self.slots["voice"] and (
                "voice" in self.resident):
            self.resident.remove("voice")
        self.slots.update(slots)
        return {"slots": dict(self.slots)}

    def model_ensure(self, name: str, *, timeout: float = 120.0) -> None:
        self.events.append(("ensure", name))
        if f"ensure {name}" in self.errors:
            raise self.errors[f"ensure {name}"]
        if not self.evicted_on_ensure and name not in self.resident:
            self.resident.append(name)
        self.resident += [unit for unit in self.extra_on_ensure if unit not in self.resident]

    def model_unload(self, name: str) -> None:
        self.events.append(("unload", name))
        if f"unload {name}" in self.errors:
            raise self.errors[f"unload {name}"]
        if name in self.resident and name not in self.sticky:
            self.resident.remove(name)

    def transcribe(self, audio: bytes, language: str) -> dict:
        self.events.append(("transcribe", audio, language))
        if "transcribe" in self.errors:
            raise self.errors["transcribe"]
        entry = catalog.transcriber_for("jetson")
        return {"text": HEARD, "model": entry.key, "revision": entry.source.revision,
                "seconds": 12.0, "elapsed_s": 0.5}

    def speak(self, text, language, voice, segments, voices, *, references=None,
              timeout=None):
        self.events.append(("speak", text, language, voice, segments, voices, references))
        if "speak" in self.errors:
            raise self.errors["speak"]
        if "voice" not in self.resident:
            self.resident.append("voice")
        key = self.slots["voice"]
        revision = catalog.get("voice", key).source.revision
        stored = references[voice]["conditioning"]
        if stored and stored[0]["blob"] == b"blob-1":
            state = {"state": "restored", "model": key, "revision": revision,
                     "reason": None, "blob": None}
        else:
            state = {"state": "built", "model": key, "revision": revision,
                     "reason": "no stored conditioning", "blob": b"blob-1"}
        parts = segments or [text]
        timings = [{"text": part, "start": i * 0.4, "end": (i + 1) * 0.4}
                   for i, part in enumerate(parts)]
        return {"audio": encode_wav(tone(2.0, self.rate), self.rate),
                "sample_rate": self.claimed_rate or self.rate,
                "model": self.model or key, "revision": self.revision or revision,
                "segments": timings, "conditioning": {voice: state}}

    def kinds(self) -> list[str]:
        return [event[0] for event in self.events]

    def speaks(self) -> list[tuple]:
        return [event for event in self.events if event[0] == "speak"]


def sample_once(read, operation) -> list[float]:
    operation()
    return [read()]


def run(tmp_path, client=None, *, model=OMNIVOICE, profile="jetson", language="en", seed=0,
        sampler=sample_once, clock=None, sleep=lambda _s: None, **kwargs):
    client = client or FakeClient()
    tools = {"clock": clock} if clock else {}
    bench = Bench(client=client, rng=random.Random(seed), sleep=sleep, sampler=sampler,
                  **tools)
    request = CheckRequest(clip=check_clip(clip_bytes()), language=language, model=model,
                           profile=profile, root=tmp_path, **kwargs)
    return client, run_check(bench, request)


def jetson_settings(tmp_path) -> Settings:
    return Settings(profile="jetson", data_dir=tmp_path)


def fill_scores(blind_dir, score) -> None:
    """Write `score(pair, text language)` → (likeness, naturalness, wrong, same) into every
    row of the blind set's sheet."""
    path = blind_dir / "scores.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        likeness, naturalness, wrong, same = score(row["pair"], row["text language"])
        row.update({"likeness": likeness, "naturalness": naturalness, "wrong words": wrong,
                    "same voice": same})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_a_valid_clip_is_accepted():
    data = clip_bytes(12.0)
    clip = check_clip(data)
    assert clip.seconds == pytest.approx(12.0)
    assert clip.rms > voice_check.SILENCE_RMS
    assert len(clip.sha256) == 64


@pytest.mark.parametrize("data, text", [
    (clip_bytes(rate=44100), "this file is 16-bit mono at 44100 Hz"),
    (clip_bytes(channels=2), "this file is 16-bit stereo at 48000 Hz"),
    (clip_bytes(width=3), "this file is 24-bit mono at 48000 Hz"),
    (clip_bytes()[:-1000], "truncated"),
    (clip_bytes(4.9), "4.90 s"),
    (clip_bytes(30.5), "30.50 s"),
    (b"not a wav at all", "not a WAV file"),
])
def test_the_clip_contract_refuses_a_breach(data, text):
    with pytest.raises(ClipError, match=text):
        check_clip(data)


def test_a_silent_clip_is_refused():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes(b"\x00\x00" * 48000 * 6)
    with pytest.raises(ClipError, match="silent"):
        check_clip(buffer.getvalue())


def test_a_clip_over_4_mib_is_refused():
    with pytest.raises(ClipError, match="limit"):
        check_clip(b"RIFF" + b"\x00" * (4 * 1024 * 1024))


def test_a_compressed_header_is_refused():
    # A WAVE_FORMAT_ADPCM (2) header: stdlib `wave` raises on it.
    fmt = struct.pack("<HHIIHH", 2, 1, 48000, 48000, 2, 4)
    data = (b"RIFF" + struct.pack("<I", 36) + b"WAVE" + b"fmt " + struct.pack("<I", 16)
            + fmt + b"data" + struct.pack("<I", 0))
    with pytest.raises(ClipError):
        check_clip(data)


@pytest.mark.parametrize("data", [
    clip_bytes(rate=44100), clip_bytes(channels=2), clip_bytes(width=3), clip_bytes()[:-1000],
])
def test_main_refuses_a_bad_clip_before_any_client_call(tmp_path, data, capsys):
    path = tmp_path / "clip.wav"
    path.write_bytes(data)
    client = FakeClient()
    code = voice_check.main(["--wav", str(path), "--language", "en"], client=client,
                            settings=jetson_settings(tmp_path))
    assert code == 1
    assert client.events == []
    assert "clip" in capsys.readouterr().err.lower()


def test_the_long_sentences_split_into_five_passages():
    for language in ("en", "ru"):
        long_text = voice_check.SENTENCES[language][-1][1]
        parts = split_sentences(long_text)
        assert len(parts) == 5
        assert " ".join(parts) == long_text


def test_plan_calls_without_and_with_cross():
    calls = plan_calls("en", cross=False)
    assert [c.id for c in calls] == ["EN-1", "EN-2", "EN-3", "EN-4", "EN-5", "EN-5-segments"]
    assert calls[-1].segments and len(calls[-1].segments) == 5
    crossed = plan_calls("ru", cross=True)
    assert [c.id for c in crossed][-5:] == ["EN-1", "EN-2", "EN-3", "EN-4", "EN-5"]
    assert all(c.cross and c.language == "en" for c in crossed[-5:])


def test_wav_metrics():
    metrics = wav_metrics(encode_wav(tone(2.0, amplitude=0.5), 48000))
    assert metrics["duration_s"] == pytest.approx(2.0)
    assert metrics["wav_sample_rate"] == 48000
    assert metrics["bytes"] == 44 + 2 * 96000
    assert metrics["rms"] == pytest.approx(0.5 / np.sqrt(2), rel=1e-3)
    assert metrics["nan"] is False
    assert metrics["silent"] is False


def test_wav_metrics_of_silence():
    metrics = wav_metrics(encode_wav(np.zeros(4800, dtype=np.float32), 48000))
    assert metrics["silent"] is True
    assert metrics["rms_dbfs"] is None


def test_segments_monotonic():
    good = [{"start": 0.0, "end": 1.0}, {"start": 1.0, "end": 2.5}]
    assert segments_monotonic(good, 2)
    assert not segments_monotonic(good, 5)
    assert not segments_monotonic([{"start": 0.0, "end": 1.0}, {"start": 0.5, "end": 2.0}], 2)
    assert not segments_monotonic([{"start": 1.0, "end": 0.5}], None)
    assert segments_monotonic([], None)


def test_is_void():
    assert not is_void({"model": OMNIVOICE, "revision": REVISION}, OMNIVOICE, REVISION)
    assert is_void({"model": "hexgrad/Kokoro-82M", "revision": None}, OMNIVOICE, REVISION)
    assert is_void({"model": OMNIVOICE, "revision": "0" * 40}, OMNIVOICE, REVISION)
    assert is_void({"model": OMNIVOICE}, OMNIVOICE, REVISION)


def test_the_model_is_selected_in_the_voice_slot_and_the_old_slot_restored(tmp_path):
    client, report = run(tmp_path, model=QWEN)
    slot_events = [event for event in client.events if event[0] == "slots"]
    assert slot_events == [("slots", {"voice": QWEN}), ("slots", {"voice": OLD_VOICE})]
    assert client.kinds().index("slots") < client.kinds().index("ensure")
    assert client.kinds()[-1] == "slots"
    assert report["expected"] == {"model": QWEN,
                                  "revision": catalog.get("voice", QWEN).source.revision}


def test_the_old_slot_is_restored_when_the_check_is_refused(tmp_path):
    client = FakeClient(resident=["text"])
    client.errors["unload text"] = http_error(409, "text is leased")
    with pytest.raises(CheckRefused):
        run(tmp_path, client)
    assert client.slots == {"voice": OLD_VOICE}
    assert client.events[-1] == ("slots", {"voice": OLD_VOICE})


def test_whisper_is_measured_before_the_voice_model(tmp_path):
    client, report = run(tmp_path)
    kinds = client.kinds()
    ensures = [event[1] for event in client.events if event[0] == "ensure"]
    assert ensures == ["asr", "voice"]
    assert kinds.index("transcribe") < kinds.index("speak")
    assert list(report["units"]) == ["asr", "voice"]


def test_whisper_is_unloaded_before_the_voice_model_loads(tmp_path):
    client, _report = run(tmp_path)
    events = client.events
    assert events.index(("unload", "asr")) > events.index(next(
        e for e in events if e[0] == "transcribe"))
    assert events.index(("unload", "asr")) < events.index(("ensure", "voice"))


def test_the_heard_words_are_the_reference_transcript(tmp_path):
    client, report = run(tmp_path)
    _kind, audio, language = next(e for e in client.events if e[0] == "transcribe")
    assert audio == clip_bytes() and language == "en"
    assert all(event[6]["check"]["transcript"] == HEARD for event in client.speaks())
    assert report["heard"]["text"] == HEARD


def test_no_words_skips_whisper_and_sends_no_transcript(tmp_path):
    client, report = run(tmp_path, words=False)
    assert "transcribe" not in client.kinds()
    assert ("ensure", "asr") not in client.events
    assert all(event[6]["check"]["transcript"] is None for event in client.speaks())
    assert list(report["units"]) == ["voice"]
    assert all(report["checks"].values())


def test_the_reference_carries_the_clip(tmp_path):
    client, _report = run(tmp_path)
    _kind, text, _language, voice, segments, voices, refs = client.speaks()[0]
    assert voice == "check"
    assert refs["check"]["audio"] == clip_bytes()
    assert refs["check"]["language"] == "en"
    assert len(refs["check"]["sha256"]) == 64
    assert text == voice_check.SENTENCES["en"][0][1]
    assert segments is None and voices is None


def test_units_resident_at_the_start_are_unloaded_first(tmp_path):
    client, _report = run(tmp_path, FakeClient(resident=["text", "image_embed"]))
    first_ensure = client.kinds().index("ensure")
    unloaded = {event[1] for event in client.events[:first_ensure] if event[0] == "unload"}
    assert unloaded == {"text", "image_embed"}


def test_a_leased_unit_stops_the_check_and_saves_nothing(tmp_path):
    client = FakeClient(resident=["text"])
    client.errors["unload text"] = http_error(409, "text is leased")
    with pytest.raises(CheckRefused, match="leased"):
        run(tmp_path, client)
    assert "ensure" not in client.kinds()
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_a_busy_service_is_refused_before_any_mutating_call(tmp_path):
    client = FakeClient(active="speaking", resident=["voice"])
    with pytest.raises(CheckRefused, match="busy"):
        run(tmp_path, client)
    assert set(client.kinds()) == {"state"}
    assert client.resident == ["voice"] and client.slots == {"voice": OLD_VOICE}


def test_a_service_that_turns_busy_stops_the_check_before_the_next_unit(tmp_path):
    class TurnsBusy(FakeClient):
        def model_unload(self, name: str) -> None:
            super().model_unload(name)
            if name == "asr":
                self.active = "embedding"

    client = TurnsBusy()
    with pytest.raises(CheckRefused, match="busy"):
        run(tmp_path, client)
    assert ("ensure", "voice") not in client.events


def test_a_unit_still_resident_after_the_unloads_stops_the_check(tmp_path):
    client = FakeClient(resident=["text"])
    client.sticky.add("text")
    with pytest.raises(CheckRefused, match="still resident.*text"):
        run(tmp_path, client)
    assert "ensure" not in client.kinds()


@pytest.mark.parametrize("change, units", [
    pytest.param("extra", "text", id="an extra unit"),
    pytest.param("evicted", "asr", id="the unit evicted"),
])
def test_a_changed_resident_set_after_the_load_is_not_a_cost(tmp_path, change, units):
    client = FakeClient()
    if change == "extra":
        client.extra_on_ensure = ["text"]
    else:
        client.evicted_on_ensure = True
    _client, report = run(tmp_path, client)
    asr = report["units"]["asr"]
    assert asr["note"] == f"evicted or extra units: {units} — not a cost"
    assert asr["load_cost_mb"] is None and asr["observed_peak_mb"] is None
    assert report["checks"]["every unit measured alone"] is False


def test_the_load_cost_is_the_baseline_minus_free_memory_after_the_load(tmp_path):
    _client, report = run(tmp_path)
    assert report["units"]["asr"]["load_cost_mb"] == COSTS["asr"]
    assert report["units"]["voice"]["load_cost_mb"] == COSTS["voice"]
    assert report["units"]["voice"]["baseline_free_mb"] == TOTAL_MB


def test_the_baseline_is_the_median_of_three_reads_a_second_apart():
    reads = iter([10300.0, 9900.0, 10000.0])
    sleeps: list[float] = []
    assert baseline_free_mb(lambda: next(reads), sleeps.append) == 10000.0
    assert sleeps == [1.0, 1.0]


def test_the_observed_peak_is_the_lowest_sample_during_the_operation(tmp_path):
    def dips(read, operation):
        operation()
        after_load = read()
        return [after_load - 100.0, after_load - 700.0, after_load - 250.0]

    _client, report = run(tmp_path, sampler=dips)
    assert report["units"]["asr"]["observed_peak_mb"] == 700.0
    assert report["units"]["voice"]["observed_peak_mb"] == 700.0


@pytest.mark.parametrize("unit", ["asr", "voice"])
def test_an_unsampled_operation_fails_the_run(tmp_path, unit):
    order = iter(["asr", "voice"])

    def empty_for(read, operation):
        operation()
        return [] if next(order) == unit else [read()]

    _client, report = run(tmp_path, sampler=empty_for)
    measured = report["units"][unit]
    assert measured["note"] == "no free-memory sample during the operation — not a cost"
    assert measured["load_cost_mb"] is None and measured["observed_peak_mb"] is None
    assert report["checks"]["every unit measured alone"] is False


def test_a_run_whose_every_sampling_read_fails_is_failed(tmp_path):
    class NoSamples(FakeClient):
        def models_state(self) -> dict:
            if self.sampling:
                raise httpx.ConnectError("the models service did not answer")
            return super().models_state()

    def failing_reads(read, operation):
        client.sampling = True
        try:
            return sample_free_mb(read, operation, interval=0.001)
        finally:
            client.sampling = False

    client = NoSamples()
    client.sampling = False
    _client, report = run(tmp_path, client, sampler=failing_reads)
    assert all(unit["samples"] == 0 for unit in report["units"].values())
    assert all(unit["observed_peak_mb"] is None for unit in report["units"].values())
    assert report["checks"]["every unit measured alone"] is False


ANOTHER_UNIT = "another unit was resident during the measurement — not a cost"


def test_a_unit_resident_during_the_baseline_invalidates_the_measurement(tmp_path):
    client = FakeClient()
    toggles = iter([lambda: client.resident.append("image_embed"),
                    lambda: client.resident.remove("image_embed")])

    def sleep(_seconds):
        next(toggles, lambda: None)()

    _client, report = run(tmp_path, client, sleep=sleep)
    asr = report["units"]["asr"]
    assert asr["note"] == ANOTHER_UNIT
    assert asr["load_cost_mb"] is None and asr["observed_peak_mb"] is None
    assert report["units"]["voice"]["note"] is None
    assert report["checks"]["every unit measured alone"] is False


def test_a_unit_loaded_during_the_operation_invalidates_the_measurement(tmp_path):
    def intruder(read, operation):
        operation()
        client.resident.append("image_embed")
        sample = read()
        client.resident.remove("image_embed")
        return [sample]

    client = FakeClient()
    _client, report = run(tmp_path, client, sampler=intruder)
    for unit in ("asr", "voice"):
        assert report["units"][unit]["note"] == ANOTHER_UNIT
        assert report["units"][unit]["observed_peak_mb"] is None
    assert report["checks"]["every unit measured alone"] is False


def test_a_unit_resident_after_the_operation_invalidates_the_measurement(tmp_path):
    def leaves_a_unit(read, operation):
        operation()
        sample = read()
        client.resident.append("image_embed")
        return [sample]

    client = FakeClient()
    _client, report = run(tmp_path, client, sampler=leaves_a_unit)
    assert report["units"]["asr"]["note"] == ANOTHER_UNIT
    assert report["units"]["asr"]["load_cost_mb"] is None


def test_the_fresh_pass_runs_while_the_voice_unit_is_sampled(tmp_path):
    seen: list[int] = []

    def counting(read, operation):
        before = len(client.speaks())
        operation()
        seen.append(len(client.speaks()) - before)
        return [read()]

    client = FakeClient()
    run(tmp_path, client, sampler=counting)
    assert seen == [0, CALLS]


def test_the_default_sampler_reads_free_memory_while_the_operation_runs():
    reads: list[float] = []
    enough = threading.Event()

    def read() -> float:
        reads.append(1000.0 - len(reads))
        if len(reads) >= 3:
            enough.set()
        return reads[-1]

    samples = sample_free_mb(read, lambda: enough.wait(5), interval=0.001)
    assert samples[:3] == [1000.0, 999.0, 998.0]


@pytest.mark.parametrize("where, detail", [
    pytest.param("transcribe", "asr worker died during transcribe", id="hearing, dead child"),
    pytest.param("ensure voice", "cannot fit ['voice']: budget=5000 projected=9000",
                 id="voice load, refusal"),
    pytest.param("speak", "voice worker died during speak", id="speak, dead child"),
    pytest.param("speak", "cannot fit ['voice']: budget=5000 projected=9000",
                 id="speak, refusal"),
])
def test_a_dead_child_or_a_refusal_fails_the_run(tmp_path, where, detail):
    client = FakeClient()
    client.errors[where] = http_error(500, detail)
    _client, report = run(tmp_path, client)
    assert report["checks"]["no dead child or headroom refusal"] is False
    assert not all(report["checks"].values())


def test_a_failed_hearing_saves_the_run_with_no_takes(tmp_path):
    client = FakeClient()
    client.errors["transcribe"] = http_error(503, "hearing is not offered")
    _client, report = run(tmp_path, client)
    assert report["failures"] == [{"step": "asr operation", "error": "503 hearing is not offered"}]
    assert "speak" not in client.kinds()
    assert len(report["calls"]) == 2 * CALLS
    assert all(row["error"] == "not run: asr operation failed" for row in report["calls"])
    assert (tmp_path / "runs" / report["run_id"] / "report.json").exists()
    assert client.slots == {"voice": OLD_VOICE}


def test_a_reply_from_another_model_is_marked_void(tmp_path):
    _client, report = run(tmp_path, FakeClient(model="fake-voice"))
    assert all(row["void"] for row in report["calls"])
    assert report["checks"]["no VOID reply"] is False


def test_a_reply_at_another_revision_is_marked_void(tmp_path):
    _client, report = run(tmp_path, FakeClient(revision="f" * 40))
    assert all(row["void"] for row in report["calls"])


@pytest.mark.parametrize("rate, claimed, passed", [
    pytest.param(24000, None, True, id="24 kHz reply and WAV"),
    pytest.param(48000, None, True, id="48 kHz reply and WAV"),
    pytest.param(24000, 48000, False, id="reply says 48 kHz, WAV is 24 kHz"),
])
def test_the_rate_check_compares_the_reply_with_its_wav(tmp_path, rate, claimed, passed):
    _client, report = run(tmp_path, FakeClient(rate=rate, claimed_rate=claimed))
    assert report["checks"]["sample rate matches the WAV"] is passed


@pytest.mark.parametrize("profile, rule", [
    pytest.param("jetson", "RTF <= 3.0 (the jetson rule)", id="jetson"),
    pytest.param("mac", "RTF <= 1.0 (the mac rule)", id="mac"),
    pytest.param("cloud", "RTF <= 1.0 (cloud has no rule of its own; the mac rule applies)",
                 id="cloud"),
])
def test_the_speed_rule_follows_the_profile(profile, rule):
    text = thresholds(profile)
    assert rule in text
    assert "likeness >= 4 and naturalness >= 4 in en and in ru" in text
    assert "<= 1 wrong word per sentence" in text


def test_pass_2_sends_the_pass_1_blob_and_reads_restored(tmp_path):
    client, report = run(tmp_path)
    speaks = client.speaks()
    for event in speaks[:CALLS]:
        assert event[6]["check"]["conditioning"] == []
    for event in speaks[CALLS:]:
        assert event[6]["check"]["conditioning"] == [
            {"model": OMNIVOICE, "revision": REVISION, "blob": b"blob-1"}]
    states = {(row["pass"], row["conditioning_state"]) for row in report["calls"]}
    assert states == {("fresh", "built"), ("restored", "restored")}
    assert report["checks"]["pass 2 restored"] is True


def test_pass_2_runs_after_the_voice_unit_is_unloaded(tmp_path):
    client, _report = run(tmp_path)
    voice_unload = client.events.index(("unload", "voice"), client.events.index(
        ("ensure", "voice")))
    assert client.kinds()[voice_unload + 1:].count("speak") == CALLS


def test_the_segments_call_sends_five_passages(tmp_path):
    client, report = run(tmp_path)
    segment_call = next(e for e in client.speaks() if e[4])
    assert len(segment_call[4]) == 5
    row = next(r for r in report["calls"] if r["id"] == "EN-5-segments")
    assert row["segments_monotonic"] is True


def test_rtf_and_chars_per_second_come_from_the_clock(tmp_path):
    ticks = iter(float(i) for i in range(1000))
    _client, report = run(tmp_path, clock=lambda: next(ticks))
    row = report["calls"][0]
    assert row["wall_s"] == 1.0
    assert row["rtf"] == pytest.approx(0.5)
    assert row["chars_per_s"] == pytest.approx(len(voice_check.SENTENCES["en"][0][1]) / 2.0,
                                               rel=1e-2)


def test_a_failed_call_is_reported_and_the_rest_run(tmp_path):
    class Flaky(FakeClient):
        def speak(self, text, *args, **kwargs):
            if text.startswith("Julia"):
                raise RuntimeError("503 voice copy is not available")
            return super().speak(text, *args, **kwargs)

    client, report = run(tmp_path, Flaky())
    errors = [row for row in report["calls"] if "error" in row]
    assert [row["id"] for row in errors] == ["EN-2", "EN-2"]
    assert errors[0]["file"] is None
    assert report["checks"]["every call answered"] is False
    assert len(report["calls"]) == 2 * CALLS
    assert len(client.speaks()) == 2 * CALLS - 2


def test_the_report_has_every_per_call_field(tmp_path):
    _client, report = run(tmp_path, cross=True)
    saved = json.loads((tmp_path / "runs" / report["run_id"] / "report.json").read_text())
    assert len(saved["calls"]) == 2 * len(plan_calls("en", True))
    row = saved["calls"][0]
    for name in ("duration_s", "sample_rate", "wav_sample_rate", "bytes", "rms", "nan",
                 "model", "revision", "conditioning_state", "wall_s", "rtf", "chars_per_s",
                 "segments_monotonic", "void"):
        assert name in row
    assert all(saved["checks"].values())


def test_a_run_path_holds_no_model_name(tmp_path):
    _client, report = run(tmp_path)
    run_dir = tmp_path / "runs" / report["run_id"]
    paths = [str(path.relative_to(tmp_path)) for path in run_dir.rglob("*")]
    assert paths and all(OMNIVOICE not in path and "omni" not in path for path in paths)
    assert OMNIVOICE not in report["run_id"]


def test_a_run_prints_only_its_id_and_the_check_count(tmp_path, capsys):
    path = tmp_path / "clip.wav"
    path.write_bytes(clip_bytes())
    code = voice_check.main(["--wav", str(path), "--language", "en", "--model", OMNIVOICE],
                            client=FakeClient(), settings=jetson_settings(tmp_path))
    printed = capsys.readouterr().out
    (run_id,) = [p.name for p in (tmp_path / "voice-check" / "runs").iterdir()]
    assert code == 0
    checks = len(json.loads((tmp_path / "voice-check" / "runs" / run_id / "report.json")
                            .read_text())["checks"])
    assert printed.strip() == f"run {run_id}: {checks}/{checks} automatic checks passed"


def two_runs(tmp_path) -> list[str]:
    _c, first = run(tmp_path, model=OMNIVOICE, seed=1, cross=True)
    _c, second = run(tmp_path, model=QWEN, seed=2, cross=True)
    return [first["run_id"], second["run_id"]]


def test_blind_mixes_the_pairs_of_all_runs(tmp_path):
    run_ids = two_runs(tmp_path)
    blind_dir = build_blind(tmp_path, run_ids, random.Random(0))
    key = json.loads((tmp_path / "keys" / f"{blind_dir.name}.json").read_text())["pairs"]
    order = [key[label]["run"] for label in sorted(key)]
    assert len(key) == 2 * len(plan_calls("en", True))
    assert set(order) == set(run_ids)
    assert sum(a != b for a, b in itertools.pairwise(order)) > 1
    assert len(list(blind_dir.glob("*.wav"))) == 2 * len(key)


def test_blind_names_and_scores_hold_no_model_key_or_run_id(tmp_path):
    run_ids = two_runs(tmp_path)
    blind_dir = build_blind(tmp_path, run_ids, random.Random(0))
    names = [path.name for path in blind_dir.iterdir()]
    sheet = (blind_dir / "scores.csv").read_text(encoding="utf-8")
    for secret in [OMNIVOICE, QWEN, *run_ids]:
        assert all(secret not in name for name in names)
        assert secret not in sheet
    assert sheet.splitlines()[0] == ("pair,text language,likeness,naturalness,wrong words,"
                                     "same voice")
    assert all(name.endswith(("-A.wav", "-B.wav")) or name == "scores.csv" for name in names)


def test_the_blind_key_is_written_outside_the_blind_folder(tmp_path):
    run_ids = two_runs(tmp_path)
    blind_dir = build_blind(tmp_path, run_ids, random.Random(0))
    key_path = tmp_path / "keys" / f"{blind_dir.name}.json"
    assert key_path.is_file()
    assert not list(blind_dir.glob("*.json"))
    for label, pair in json.loads(key_path.read_text())["pairs"].items():
        source = tmp_path / "runs" / pair["run"]
        assert (blind_dir / f"{label}-A.wav").read_bytes() == (
            source / f"{pair['call']}-{pair['A']}.wav").read_bytes()
        assert {pair["A"], pair["B"]} == {"fresh", "restored"}


def test_blind_refuses_an_unknown_run(tmp_path):
    with pytest.raises(BlindError, match="no run deadbeef"):
        build_blind(tmp_path, ["deadbeef"], random.Random(0))


def test_unblind_refuses_while_a_score_is_empty(tmp_path):
    blind_dir = build_blind(tmp_path, two_runs(tmp_path), random.Random(0))
    fill_scores(blind_dir, lambda pair, _lang: ("", "", "", "") if pair == "002"
                else ("5", "5", "0", "yes"))
    with pytest.raises(BlindError, match="empty: 002"):
        unblind(tmp_path, blind_dir.name)


def test_unblind_reports_per_candidate_and_language_from_same_language_rows(tmp_path):
    run_ids = two_runs(tmp_path)
    blind_dir = build_blind(tmp_path, run_ids, random.Random(0))
    fill_scores(blind_dir, lambda _pair, lang: ("5", "4", "0", "yes") if lang == "en"
                else ("1", "1", "4", "no"))
    text = unblind(tmp_path, blind_dir.name)
    same_line = (f"same-language ({CALLS} pairs): likeness 5.00, naturalness 4.00, "
                 f"most wrong words 0, same voice {CALLS}/{CALLS}")
    assert f"{OMNIVOICE} · en: PASS" in text and f"{QWEN} · en: PASS" in text
    assert text.count(same_line) == 2
    assert text.count("cross-language, reported only (5 pairs): likeness 1.00") == 2
    assert f"{OMNIVOICE}: FAIL (en PASS, ru no run)" in text
    assert "RTF <= 3.0 (the jetson rule)" in text
    assert f"asr: load cost {COSTS['asr']:.0f} MB" in text


def failed_run(tmp_path, model, seed) -> str:
    client = FakeClient()
    client.errors["transcribe"] = http_error(503, "hearing is not offered")
    _client, report = run(tmp_path, client, model=model, seed=seed)
    return report["run_id"]


def all_good(_pair, _lang):
    return ("5", "5", "0", "yes")


def test_unblind_fails_a_candidate_whose_every_run_failed(tmp_path):
    _c, good = run(tmp_path, model=OMNIVOICE, seed=1)
    failed = failed_run(tmp_path, QWEN, seed=2)
    blind_dir = build_blind(tmp_path, [good["run_id"], failed], random.Random(0))
    fill_scores(blind_dir, all_good)
    text = unblind(tmp_path, blind_dir.name)
    assert f"{OMNIVOICE} · en: PASS" in text
    assert f"{QWEN} · en: FAIL" in text
    assert f"run {failed}: 0 pairs" in text
    assert "failed: asr operation: 503 hearing is not offered" in text


def test_unblind_fails_a_candidate_whose_rerun_failed(tmp_path):
    _c, good = run(tmp_path, model=OMNIVOICE, seed=1)
    failed = failed_run(tmp_path, OMNIVOICE, seed=2)
    blind_dir = build_blind(tmp_path, [good["run_id"], failed], random.Random(0))
    fill_scores(blind_dir, all_good)
    text = unblind(tmp_path, blind_dir.name)
    assert f"{OMNIVOICE} · en: FAIL" in text
    assert f"runs: {good['run_id']}, {failed}" in text
    assert f"run {failed}: 0 pairs" in text
