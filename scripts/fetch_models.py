"""Download every model the app needs, before `make up` starts it (design §4.1).

`make up` already fetches the GGUF (`make llama-mac`) with a progress bar. This does
the same for everything else, so a first run downloads visibly and UP FRONT instead of
stalling inside the first request that needs a model — where a missing or gated repo
looks like a 503 rather than a download. That silent path is exactly how a
licence-gated music model turned into "the film just has no music".

A failed download FAILS the target, so `make up` stops instead of starting an app
that is missing a model. On the Jetson, `make run-jetson` runs it inside the `models`
container once the service answers and before the app and the worker start (§3.1): the
only container with the Hugging Face cache and the model volume llama-server reads. It
fetches every model the profile uses; there is no subset, so none is left to download
inside a loader child. It used to be swallowed: aimed at the container path `/data`,
the Silero download failed on every Mac and the app started with no Russian voice.
Every model is still tried first, so one run reports every failure at once.
"""

from __future__ import annotations

import argparse
import sys

from config import Settings
from models import catalog, slots
from models.catalog import GgufSource, HfSource, UrlSource


def wanted(settings: Settings, conn=None) -> list[tuple[str, str]]:
    """`(slot, what-to-fetch)` for every selected slot this script can pre-fetch.

    GGUF files are fetched only where the models service runs llama-server itself
    (`llm_managed`, the jetson), into the directory it reads. On the Mac `make
    llama-mac` owns them in another directory; the cloud reaches a remote server.
    """
    pairs: list[tuple[str, str]] = []
    for slot, key in slots.resolve_keys(conn, settings).items():
        if slot in catalog.AUTOMATIC_SLOTS:
            # An AUTOMATIC slot is chosen at RUNTIME, not from the stored selection —
            # `voice` follows the film's language (§11.1). Fetching only the currently
            # selected one guarantees a missing file the moment a Russian film asks
            # for Silero, so every entry the slot can route to is pre-fetched.
            entries = catalog.entries_for(slot, settings.profile)
        else:
            entries = [catalog.get(slot, key)]
        for entry in entries:
            if isinstance(entry.source, HfSource):
                # A pinned entry is listed as `repo@revision`; a Hub repo id has no `@`.
                repo, revision = entry.source.repo, entry.source.revision
                pairs.append((slot, f"{repo}@{revision}" if revision else repo))
            elif isinstance(entry.source, UrlSource):
                pairs.append((slot, entry.source.url))
            elif isinstance(entry.source, GgufSource) and settings.llm_managed:
                for url in _gguf_urls(entry.source):
                    # The planner and the caption entry of one model share the weights.
                    if all(url != target for _, target in pairs):
                        pairs.append((slot, url))
    # The speech recognition, the speaker-similarity meter and the face model are no
    # slots (§4.1): each is fetched on every profile that offers it, so none stalls on a
    # download. Make video runs on anemica, so it has nothing to fetch.
    for unit, entry in (("asr", catalog.transcriber_for(settings.profile)),
                        ("speaker_embed", catalog.speaker_embedder_for(settings.profile)),
                        ("faces", catalog.face_model_for(settings.profile))):
        if entry is not None:
            source = entry.source
            pairs.append((unit, f"{source.repo}@{source.revision}"))
    return pairs


def _gguf_urls(source: GgufSource) -> list[str]:
    """The download URLs of a GGUF and its projector, in the shape `modelsvc.downloads`
    uses; the file name at the end is the name llama-server is pointed at."""
    urls = [f"https://huggingface.co/{source.repo}/resolve/main/{source.file}"]
    if source.mmproj_file:
        repo = source.mmproj_repo or source.repo
        urls.append(f"https://huggingface.co/{repo}/resolve/main/{source.mmproj_file}")
    return urls


def _fetch(target: str, settings: Settings) -> None:
    if target.startswith(("http://", "https://")):
        _fetch_url(target, settings)
        return
    from huggingface_hub import snapshot_download

    repo, _, revision = target.partition("@")
    options: dict[str, object] = {"revision": revision} if revision else {}
    entry = catalog.face_model_for(settings.profile)
    if entry is not None and entry.source.repo == repo and entry.files:
        # The face model loads two ONNX files; the repo also holds ARM NN and RKNN builds.
        options["allow_patterns"] = list(entry.files)
    snapshot_download(repo, **options)


def _fetch_url(url: str, settings: Settings) -> None:
    """A plain file (Silero, a jetson GGUF). Written to the same
    `data_dir/models` directory the models service reads, via a `.part` rename so a
    killed download never leaves a truncated file that looks complete."""
    import httpx

    directory = settings.data_dir / "models"
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / url.rsplit("/", 1)[-1]
    if dest.exists():
        return
    part = dest.with_name(dest.name + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
        response.raise_for_status()
        with part.open("wb") as handle:
            for chunk in response.iter_bytes():
                handle.write(chunk)
    part.rename(dest)


def main(argv: list[str] | None = None, *, fetch=None) -> int:
    parser = argparse.ArgumentParser(description="Download every model the app needs.")
    parser.add_argument("--profile", default=None)
    args = parser.parse_args(argv)
    settings = Settings(profile=args.profile) if args.profile else Settings()
    fetch = fetch or (lambda target: _fetch(target, settings))

    pairs = wanted(settings)
    print(f"  pre-fetching {len(pairs)} model(s) for profile {settings.profile}…")
    skipped: list[tuple[str, str]] = []
    for slot, target in pairs:
        print(f"  · {slot}: {target}")
        try:
            fetch(target)
        except Exception as exc:  # noqa: BLE001 - never fail the target
            skipped.append((target, str(exc).strip().splitlines()[0]))
    for target, reason in skipped:
        print(f"  ! skipped {target} — {reason}")
    if skipped:
        print("  the target stops: every model above must download before the app uses it.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
