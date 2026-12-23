import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from config import Settings
from ingest.worker import drain, thumbnail_handler
from ivms777_sync.watch import Watcher
from tests.fixtures import jpeg_bytes, sha
from web.app import create_app

APP_URL = "http://photos.test"
COMMON_SUFFIXES = (
    "JpG",
    "JPEG",
    "jpe",
    "jfif",
    "png",
    "gif",
    "bmp",
    "webp",
    "tif",
    "tiff",
    "heic",
    "heif",
    "hif",
    "avif",
    "jxl",
)
RAW_SUFFIXES = (
    "dng",
    "cr2",
    "CR3",
    "nef",
    "nrw",
    "arw",
    "sr2",
    "srf",
    "raf",
    "orf",
    "rw2",
    "pef",
    "raw",
    "3fr",
    "erf",
    "kdc",
    "mos",
    "mrw",
    "x3f",
    "gpr",
)
IGNORED_NAMES = ("clip.MOV", "clip.mp4", "notes.txt", "photo.jpg.tmp", "no_suffix")


def source_snapshot(root: Path) -> dict[str, tuple[bytes | str, int, int]]:
    snapshot = {}
    for path in (root, *root.rglob("*")):
        stat = path.lstat()
        if path.is_symlink():
            content = str(path.readlink())
        elif path.is_dir():
            content = "directory"
        else:
            content = path.read_bytes()
        snapshot[path.relative_to(root).as_posix()] = (content, stat.st_size, stat.st_mtime_ns)
    return snapshot


def forward_upload(server: TestClient, request: httpx.Request) -> httpx.Response:
    headers = dict(request.headers)
    headers["cookie"] = request.headers.get("cookie", "")
    response = server.request(
        request.method,
        request.url.raw_path.decode(),
        headers=headers,
        content=request.read(),
        follow_redirects=False,
    )
    return httpx.Response(response.status_code, headers=response.headers, content=response.content)


@pytest.fixture
def server(settings: Settings) -> Iterator[TestClient]:
    settings.data_dir = settings.data_dir / "app-data"
    settings.data_dir.mkdir()
    settings.inline_drain = False
    with TestClient(create_app(settings), follow_redirects=False) as client:
        yield client


@pytest.fixture
def upload_transport(server: TestClient) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        request.read()
        requests.append(request)
        return forward_upload(server, request)

    return httpx.MockTransport(handle), requests


@pytest.mark.parametrize("root_count", [pytest.param(1, id="one"), pytest.param(2, id="multiple")])
def test_missing_nested_photos_upload_without_source_changes(
    tmp_path: Path,
    server: TestClient,
    upload_transport: tuple[httpx.MockTransport, list[httpx.Request]],
    root_count: int,
) -> None:
    roots = [tmp_path / name for name in ("Pictures", "Backup")[:root_count]]
    expected = set()
    for root, color in zip(roots, ("red", "blue"), strict=False):
        (root / "year" / "day").mkdir(parents=True)
        data = jpeg_bytes(color=color)
        (root / "year" / "day" / "photo.jpg").write_bytes(data)
        expected.add((sha(data), f"{root.name}/year/day/photo.jpg"))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.jpg").write_bytes(jpeg_bytes(color="green"))
    (roots[0] / "linked.jpg").symlink_to(outside / "private.jpg")
    (roots[0] / "linked-folder").symlink_to(outside, target_is_directory=True)
    before = [source_snapshot(root) for root in (*roots, outside)]
    transport, requests = upload_transport

    with httpx.Client(base_url=APP_URL, transport=transport) as client:
        watcher = Watcher([*roots, roots[0]], client)
        assert watcher.poll() == 0
        assert requests == []
        assert watcher.poll() == root_count
        assert watcher.poll() == 0

    ctx = server.app.state.context
    assert {
        tuple(row)
        for row in ctx.conn.execute(
            "SELECT p.content_hash, s.rel_path FROM photos p JOIN photo_sources s ON s.photo_id = p.id"
        )
    } == expected
    assert len([r for r in requests if r.url.path == "/api/upload/file"]) == root_count
    assert {row[0] for row in ctx.conn.execute("SELECT root_label FROM uploads")} == {
        root.name for root in roots
    }
    for row in ctx.conn.execute("SELECT content_hash, storage_key FROM photos"):
        stored = ctx.originals.local_path(row["storage_key"])
        assert stored is not None
        assert sha(stored.read_bytes()) == row["content_hash"]
    assert [source_snapshot(root) for root in (*roots, outside)] == before


@pytest.mark.parametrize(
    "same_bytes", [pytest.param(False, id="new-content"), pytest.param(True, id="later-alias")]
)
def test_later_photo_reaches_library_and_thumbnail_jobs(
    tmp_path: Path,
    server: TestClient,
    upload_transport: tuple[httpx.MockTransport, list[httpx.Request]],
    same_bytes: bool,
) -> None:
    root = tmp_path / "Pictures"
    root.mkdir()
    first = jpeg_bytes(color="red")
    later = first if same_bytes else jpeg_bytes(color="blue")
    (root / "first.jpg").write_bytes(first)
    transport, requests = upload_transport
    with httpx.Client(base_url=APP_URL, transport=transport) as client:
        watcher = Watcher([root], client)
        watcher.poll()
        assert watcher.poll() == 1
        (root / "new").mkdir()
        (root / "new" / "later.jpg").write_bytes(later)
        assert watcher.poll() == 0
        assert watcher.poll() == (0 if same_bytes else 1)

    ctx = server.app.state.context
    assert {row[0] for row in ctx.conn.execute("SELECT rel_path FROM photo_sources")} == {
        "Pictures/first.jpg",
        "Pictures/new/later.jpg",
    }
    row = ctx.conn.execute("SELECT id FROM photos WHERE content_hash = ?", (sha(later),)).fetchone()
    assert row is not None
    assert {
        tuple(job)
        for job in ctx.conn.execute(
            "SELECT stage, status FROM jobs WHERE photo_id = ?", (row["id"],)
        )
    } == {
        ("thumbnail", "pending"),
        ("embed", "pending"),
        ("taxonomy", "pending"),
        ("caption", "pending"),
        ("caption_embed", "pending"),
    }
    assert drain(
        ctx.conn,
        {"thumbnail": thumbnail_handler(ctx.originals, ctx.derived, 320, 1600)},
        stages=("thumbnail",),
    ) == {"thumbnail": 1 if same_bytes else 2}
    assert ctx.conn.execute("SELECT thumb_key FROM photos WHERE id = ?", (row["id"],)).fetchone()[
        "thumb_key"
    ]
    assert server.get(f"/thumb/{row['id']}").status_code == 200
    assert server.get("/library").status_code == 200
    assert len([r for r in requests if r.url.path == "/api/upload/file"]) == (
        1 if same_bytes else 2
    )


@pytest.mark.parametrize(
    "already_held", [pytest.param(True, id="known"), pytest.param(False, id="unknown-aliases")]
)
def test_probe_retains_duplicate_paths_without_duplicate_bodies(
    tmp_path: Path,
    server: TestClient,
    upload_transport: tuple[httpx.MockTransport, list[httpx.Request]],
    already_held: bool,
) -> None:
    data = jpeg_bytes()
    expected_paths = {"Pictures/first.jpg", "Pictures/copy.jpg"}
    if already_held:
        upload_id = server.post("/api/upload/start", json={"root_label": "Existing"}).json()[
            "upload_id"
        ]
        assert (
            server.post(
                "/api/upload/file",
                data={
                    "upload_id": upload_id,
                    "rel_path": "Existing/original.jpg",
                    "content_hash": sha(data),
                },
                files={"file": ("original.jpg", data, "image/jpeg")},
            ).status_code
            == 200
        )
        assert server.post("/api/upload/finish", json={"upload_id": upload_id}).status_code == 200
        expected_paths.add("Existing/original.jpg")
    root = tmp_path / "Pictures"
    root.mkdir()
    for name in ("first.jpg", "copy.jpg"):
        (root / name).write_bytes(data)
    transport, requests = upload_transport

    with httpx.Client(base_url=APP_URL, transport=transport) as client:
        watcher = Watcher([root], client)
        watcher.poll()
        assert watcher.poll() == (0 if already_held else 1)
        watcher.poll()

    conn = server.app.state.context.conn
    assert {row[0] for row in conn.execute("SELECT rel_path FROM photo_sources")} == expected_paths
    assert [row[0] for row in conn.execute("SELECT content_hash FROM photos")] == [sha(data)]
    assert len([r for r in requests if r.url.path == "/api/upload/file"]) == (
        0 if already_held else 1
    )


@pytest.mark.parametrize(
    "suffixes",
    [pytest.param(COMMON_SUFFIXES, id="common"), pytest.param(RAW_SUFFIXES, id="raw-and-noise")],
)
def test_filename_filter_probes_only_browser_image_formats(
    tmp_path: Path, suffixes: tuple[str, ...]
) -> None:
    root = tmp_path / "Pictures"
    root.mkdir()
    expected = {f"Pictures/photo.{suffix}" for suffix in suffixes}
    for name in (*[f"photo.{suffix}" for suffix in suffixes], *IGNORED_NAMES):
        (root / name).write_bytes(b"server-already-holds-these-bytes")
    offered = set()
    bodies = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/upload/start":
            return httpx.Response(200, json={"upload_id": 1})
        if request.url.path == "/api/upload/probe":
            offered.update(item["rel_path"] for item in json.loads(request.content)["files"])
            return httpx.Response(200, json={"needed": []})
        if request.url.path == "/api/upload/file":
            bodies.append(request.read())
            return httpx.Response(200, json={"status": "linked", "photo_id": 1})
        assert request.url.path == "/api/upload/finish"
        return httpx.Response(200, json={"offered": len(offered), "sent": 0, "failed": 0})

    with httpx.Client(base_url=APP_URL, transport=httpx.MockTransport(handle)) as client:
        watcher = Watcher([root], client)
        watcher.poll()
        watcher.poll()

    assert offered == expected
    assert bodies == []


@pytest.mark.parametrize(
    "accepted",
    [pytest.param(False, id="interrupted"), pytest.param(True, id="accepted-response-lost")],
)
def test_restart_reprobes_and_sends_only_missing_bodies(
    tmp_path: Path,
    server: TestClient,
    upload_transport: tuple[httpx.MockTransport, list[httpx.Request]],
    accepted: bool,
) -> None:
    root = tmp_path / "Pictures"
    root.mkdir()
    expected = {sha(jpeg_bytes(color=color)) for color in ("red", "blue")}
    for color in ("red", "blue"):
        (root / f"{color}.jpg").write_bytes(jpeg_bytes(color=color))
    before = source_snapshot(root)
    transport, requests = upload_transport
    body_count = 0

    def interrupt_second(request: httpx.Request) -> httpx.Response:
        nonlocal body_count
        if request.url.path == "/api/upload/file":
            body_count += 1
            if body_count == 2:
                if accepted:
                    transport.handle_request(request)
                raise httpx.ReadTimeout("synthetic lost response", request=request)
        return transport.handle_request(request)

    with httpx.Client(base_url=APP_URL, transport=httpx.MockTransport(interrupt_second)) as client:
        watcher = Watcher([root], client)
        watcher.poll()
        watcher.poll()
    conn = server.app.state.context.conn
    assert conn.execute("SELECT count(*) FROM photos").fetchone()[0] == (2 if accepted else 1)
    requests.clear()

    with httpx.Client(base_url=APP_URL, transport=transport) as client:
        restarted = Watcher([root], client)
        restarted.poll()
        restarted.poll()
        restarted.poll()

    assert {row[0] for row in conn.execute("SELECT content_hash FROM photos")} == expected
    assert len([r for r in requests if r.url.path == "/api/upload/file"]) == (0 if accepted else 1)
    assert source_snapshot(root) == before


@pytest.mark.parametrize("change", ["growing", "replaced", "disappeared", "unreadable"])
def test_unready_photo_remains_eligible_after_recovery(
    tmp_path: Path,
    server: TestClient,
    upload_transport: tuple[httpx.MockTransport, list[httpx.Request]],
    change: str,
) -> None:
    root = tmp_path / "Pictures"
    root.mkdir()
    photo = root / "photo.jpg"
    original = jpeg_bytes(color="red")
    recovered = original if change == "unreadable" else jpeg_bytes(color="blue")
    photo.write_bytes(recovered[:20] if change == "growing" else original)
    transport, requests = upload_transport
    with httpx.Client(base_url=APP_URL, transport=transport) as client:
        watcher = Watcher([root], client)
        watcher.poll()
        if change == "unreadable":
            with patch(
                "pathlib.Path.open", autospec=True, side_effect=PermissionError("not ready")
            ):
                watcher.poll()
        else:
            old_mtime = photo.stat().st_mtime_ns
            if change in ("replaced", "disappeared"):
                photo.unlink()
            if change != "disappeared":
                photo.write_bytes(recovered)
                os.utime(photo, ns=(old_mtime + 1_000_000_000, old_mtime + 1_000_000_000))
            watcher.poll()
        assert [r for r in requests if r.url.path == "/api/upload/file"] == []
        if change == "disappeared":
            photo.write_bytes(recovered)
        for _ in range(3):
            watcher.poll()

    assert [
        row[0] for row in server.app.state.context.conn.execute("SELECT content_hash FROM photos")
    ] == [sha(recovered)]
    assert len([r for r in requests if r.url.path == "/api/upload/file"]) == 1
    assert photo.read_bytes() == recovered


def test_photo_changed_after_probe_is_deferred_then_rehashed(
    tmp_path: Path,
    server: TestClient,
    upload_transport: tuple[httpx.MockTransport, list[httpx.Request]],
) -> None:
    root = tmp_path / "Pictures"
    root.mkdir()
    photo = root / "photo.jpg"
    photo.write_bytes(jpeg_bytes(color="red"))
    recovered = jpeg_bytes(color="blue")
    transport, requests = upload_transport
    changed = False

    def change_after_hash(request: httpx.Request) -> httpx.Response:
        nonlocal changed
        if request.url.path == "/api/upload/probe" and not changed:
            changed = True
            old_mtime = photo.stat().st_mtime_ns
            photo.write_bytes(recovered)
            os.utime(photo, ns=(old_mtime + 1_000_000_000, old_mtime + 1_000_000_000))
        return transport.handle_request(request)

    with httpx.Client(base_url=APP_URL, transport=httpx.MockTransport(change_after_hash)) as client:
        watcher = Watcher([root], client)
        watcher.poll()
        watcher.poll()
        assert [r for r in requests if r.url.path == "/api/upload/file"] == []
        for _ in range(3):
            watcher.poll()

    assert changed
    assert [
        row[0] for row in server.app.state.context.conn.execute("SELECT content_hash FROM photos")
    ] == [sha(recovered)]
    assert len([r for r in requests if r.url.path == "/api/upload/file"]) == 1


def test_invalid_image_does_not_block_valid_photos_and_retries_after_change(
    tmp_path: Path,
    server: TestClient,
    upload_transport: tuple[httpx.MockTransport, list[httpx.Request]],
) -> None:
    root = tmp_path / "Pictures"
    root.mkdir()
    invalid = root / "invalid.jpg"
    invalid.write_bytes(b"not an image")
    (root / "valid.jpg").write_bytes(jpeg_bytes(color="red"))
    before = source_snapshot(root)
    transport, requests = upload_transport

    with httpx.Client(base_url=APP_URL, transport=transport) as client:
        watcher = Watcher([root], client)
        watcher.poll()
        assert watcher.poll() == 1
        assert source_snapshot(root) == before
        assert len([r for r in requests if r.url.path == "/api/upload/file"]) == 2
        watcher.poll()
        assert len([r for r in requests if r.url.path == "/api/upload/file"]) == 2
        old_mtime = invalid.stat().st_mtime_ns
        invalid.write_bytes(jpeg_bytes(color="blue"))
        os.utime(invalid, ns=(old_mtime + 1_000_000_000, old_mtime + 1_000_000_000))
        watcher.poll()
        assert watcher.poll() == 1

    assert {
        row[0] for row in server.app.state.context.conn.execute("SELECT content_hash FROM photos")
    } == {sha(jpeg_bytes(color=color)) for color in ("red", "blue")}
    assert len([r for r in requests if r.url.path == "/api/upload/file"]) == 3


@pytest.mark.parametrize(
    "bad_name",
    [
        pytest.param("a-refused.jpg", id="probe-refused"),
        pytest.param(os.fsdecode(b"a-\xff.jpg"), id="undecodable-name"),
        pytest.param("a-too-large.jpg", id="upload-413"),
    ],
)
def test_one_unsendable_path_does_not_block_other_photos(
    tmp_path: Path,
    server: TestClient,
    upload_transport: tuple[httpx.MockTransport, list[httpx.Request]],
    bad_name: str,
) -> None:
    # Regression: a probe 422, an upload 413 or a non-UTF-8 name for one path ended every pass.
    roots = [tmp_path / "Pictures", tmp_path / "Backup"]
    for root in roots:
        root.mkdir()
    (roots[0] / bad_name).write_bytes(jpeg_bytes(color="green"))
    (roots[0] / "z-valid.jpg").write_bytes(jpeg_bytes(color="red"))
    (roots[1] / "valid.jpg").write_bytes(jpeg_bytes(color="blue"))
    before = [source_snapshot(root) for root in roots]
    transport, _ = upload_transport

    def refuse_one_path(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/upload/probe":
            files = json.loads(request.read())["files"]
            if [item["rel_path"] for item in files] == ["Pictures/a-refused.jpg"]:
                return httpx.Response(
                    422, json={"detail": [{"type": "string_too_long", "loc": ["rel_path"]}]}
                )
        if request.url.path == "/api/upload/file" and b"Pictures/a-too-large.jpg" in request.read():
            return httpx.Response(413, text="Request Entity Too Large")
        return transport.handle_request(request)

    with httpx.Client(base_url=APP_URL, transport=httpx.MockTransport(refuse_one_path)) as client:
        watcher = Watcher(roots, client)
        for _ in range(4):
            watcher.poll()

    conn = server.app.state.context.conn
    assert {sha(jpeg_bytes(color=color)) for color in ("red", "blue")} <= {
        row[0] for row in conn.execute("SELECT content_hash FROM photos")
    }
    assert [source_snapshot(root) for root in roots] == before


def test_aliased_roots_count_as_one_folder(
    tmp_path: Path,
    server: TestClient,
    upload_transport: tuple[httpx.MockTransport, list[httpx.Request]],
) -> None:
    # Regression: a root named through ".." or a symlink became a second root with a wrong label.
    root = tmp_path / "Pictures"
    (root / "year").mkdir(parents=True)
    data = jpeg_bytes(color="red")
    (root / "photo.jpg").write_bytes(data)
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)
    before = source_snapshot(root)
    transport, requests = upload_transport

    with httpx.Client(base_url=APP_URL, transport=transport) as client:
        watcher = Watcher([root, root / "year" / "..", link], client)
        for _ in range(3):
            watcher.poll()

    conn = server.app.state.context.conn
    assert {
        tuple(row)
        for row in conn.execute(
            "SELECT p.content_hash, s.rel_path FROM photos p JOIN photo_sources s ON s.photo_id = p.id"
        )
    } == {(sha(data), "Pictures/photo.jpg")}
    assert {row[0] for row in conn.execute("SELECT root_label FROM uploads")} == {"Pictures"}
    assert len([r for r in requests if r.url.path == "/api/upload/file"]) == 1
    assert source_snapshot(root) == before


def test_unreadable_folder_is_reported_and_uploads_once_readable(
    tmp_path: Path,
    server: TestClient,
    upload_transport: tuple[httpx.MockTransport, list[httpx.Request]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Regression: a subfolder the user could not read was skipped without any report.
    root = tmp_path / "Pictures"
    locked = root / "locked"
    locked.mkdir(parents=True)
    (locked / "hidden.jpg").write_bytes(jpeg_bytes(color="blue"))
    (root / "open.jpg").write_bytes(jpeg_bytes(color="red"))
    transport, _ = upload_transport

    locked.chmod(0)
    try:
        with (
            httpx.Client(base_url=APP_URL, transport=transport) as client,
            caplog.at_level(logging.WARNING, logger="ivms777_sync.watch"),
        ):
            watcher = Watcher([root], client)
            watcher.poll()
            watcher.poll()
            reports = [
                record
                for record in caplog.records
                if record.levelno >= logging.WARNING and str(locked) in record.getMessage()
            ]
            locked.chmod(0o755)
            watcher.poll()
            watcher.poll()
    finally:
        locked.chmod(0o755)

    assert reports
    conn = server.app.state.context.conn
    assert {row[0] for row in conn.execute("SELECT content_hash FROM photos")} == {
        sha(jpeg_bytes(color=color)) for color in ("red", "blue")
    }


@pytest.mark.parametrize("failure", ["timeout", "probe-503", "finish-503"])
def test_temporary_outage_recovers_pending_work_and_preserves_sources(
    tmp_path: Path,
    server: TestClient,
    upload_transport: tuple[httpx.MockTransport, list[httpx.Request]],
    failure: str,
) -> None:
    roots = [tmp_path / "Pictures", tmp_path / "Backup"]
    for root, color in zip(roots, ("red", "blue"), strict=True):
        root.mkdir()
        (root / "photo.jpg").write_bytes(jpeg_bytes(color=color))
    before = [source_snapshot(root) for root in roots]
    transport, requests = upload_transport
    failed = False
    failed_path = "/api/upload/finish" if failure == "finish-503" else "/api/upload/probe"

    def unavailable_once(request: httpx.Request) -> httpx.Response:
        nonlocal failed
        if request.url.path == failed_path and not failed:
            failed = True
            if failure == "timeout":
                raise httpx.ConnectTimeout("synthetic outage", request=request)
            return httpx.Response(503, json={"detail": "temporarily unavailable"})
        return transport.handle_request(request)

    with httpx.Client(base_url=APP_URL, transport=httpx.MockTransport(unavailable_once)) as client:
        watcher = Watcher(roots, client)
        for _ in range(6):
            watcher.poll()

    conn = server.app.state.context.conn
    assert {row[0] for row in conn.execute("SELECT content_hash FROM photos")} == {
        sha(jpeg_bytes(color=color)) for color in ("red", "blue")
    }
    assert failed
    assert len([r for r in requests if r.url.path == "/api/upload/file"]) == 2
    assert all(row[0] is not None for row in conn.execute("SELECT finished_at FROM uploads"))
    assert [source_snapshot(root) for root in roots] == before
