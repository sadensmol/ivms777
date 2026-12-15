import ast
import logging
import sqlite3
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from embedding.store import write_vector
from feed.video import VideoFailed, build_video
from feed.video_store import film_video, latest_attempt, list_ready_videos, read_video
from ingest.duplicates import DuplicateRule, regroup_duplicates
from tests.duplicates_qa.support import duplicate_of, library_photo, unit_vector
from tests.test_video_build_qa import (
    FakeVideoModels,
    insert_ready_video,
    make_ready_film,
    stores_at,
)

REPO = Path(__file__).resolve().parent.parent
OWNER = 1
OTHER_OWNER = 2
RULE = DuplicateRule(phash_max=10, image_min=0.9)
PHASH = "0000000000000000"
LANGUAGE = "en"
PLANNER = "fake-planner"
SHOT_SECONDS = 0.25


def test_the_built_wheel_ships_animation_and_the_models_entrypoint_dependencies(
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path / "wheel")],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = list((tmp_path / "wheel").glob("*.whl"))
    assert len(wheels) == 1
    required = {"modelsvc/app.py", "animation/__init__.py", "animation/ltx_video.py"}
    entrypoint = ast.parse((REPO / "modelsvc/app.py").read_text(encoding="utf-8"))
    for node in entrypoint.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            module_path = Path(*node.module.split("."))
            for local in (module_path.with_suffix(".py"), module_path / "__init__.py"):
                if (REPO / local).is_file():
                    required.add(local.as_posix())
    with ZipFile(wheels[0]) as wheel:
        missing = required - set(wheel.namelist())
    assert missing == set(), f"wheel omits models-service dependencies: {sorted(missing)}"


@pytest.fixture
def embedded_pairs(conn: sqlite3.Connection) -> tuple[int, int, int, int]:
    ids = []
    for owner in (OWNER, OTHER_OWNER):
        for index, pixels in enumerate(((4000, 3000), (3000, 2000))):
            photo_id = library_photo(
                conn,
                f"review-{owner}-{index}",
                owner_id=owner,
                pixels=pixels,
                phash=PHASH,
                embedding_model="fake",
            )
            write_vector(conn, photo_id, unit_vector(0))
            ids.append(photo_id)
    return ids[0], ids[1], ids[2], ids[3]


@pytest.mark.parametrize(
    ("initial_axis", "replacement_axis", "initially_joined", "finally_joined"),
    [
        pytest.param(1, 0, False, True, id="joining"),
        pytest.param(0, 1, True, False, id="separation"),
    ],
)
def test_replacing_an_existing_vector_recomputes_duplicate_membership(
    conn: sqlite3.Connection,
    embedded_pairs: tuple[int, int, int, int],
    initial_axis: int,
    replacement_axis: int,
    initially_joined: bool,
    finally_joined: bool,
) -> None:
    main, member, other_main, other_member = embedded_pairs
    write_vector(conn, member, unit_vector(initial_axis))
    assert regroup_duplicates(conn, OWNER, RULE)
    assert regroup_duplicates(conn, OTHER_OWNER, RULE)
    assert duplicate_of(conn, member) == (main if initially_joined else None)
    assert duplicate_of(conn, other_member) == other_main
    assert not regroup_duplicates(conn, OWNER, RULE)
    assert not regroup_duplicates(conn, OTHER_OWNER, RULE)

    write_vector(conn, member, unit_vector(replacement_axis))
    regroup_duplicates(conn, OWNER, RULE)

    assert duplicate_of(conn, member) == (main if finally_joined else None)
    assert duplicate_of(conn, main) is None
    assert duplicate_of(conn, other_member) == other_main
    assert not regroup_duplicates(conn, OTHER_OWNER, RULE)
    assert not regroup_duplicates(conn, OWNER, RULE)


def test_vector_replacement_preserves_the_other_owners_group_and_unchanged_fast_path(
    conn: sqlite3.Connection, embedded_pairs: tuple[int, int, int, int]
) -> None:
    main, member, other_main, other_member = embedded_pairs
    assert regroup_duplicates(conn, OWNER, RULE)
    assert regroup_duplicates(conn, OTHER_OWNER, RULE)
    assert duplicate_of(conn, member) == main
    assert duplicate_of(conn, other_member) == other_main
    assert not regroup_duplicates(conn, OWNER, RULE)
    assert not regroup_duplicates(conn, OTHER_OWNER, RULE)

    write_vector(conn, member, unit_vector(1))

    assert not regroup_duplicates(conn, OTHER_OWNER, RULE)
    assert duplicate_of(conn, other_member) == other_main
    assert duplicate_of(conn, other_main) is None


@pytest.mark.parametrize("operation", ["exists", "delete"])
def test_obsolete_file_cleanup_failure_keeps_the_committed_replacement_ready(
    conn: sqlite3.Connection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    operation: str,
) -> None:
    stores = stores_at(tmp_path / "data")
    film = make_ready_film(conn, stores, seconds=(SHOT_SECONDS,))
    previous = insert_ready_video(
        conn, stores.videos, owner_id=OWNER, group_id=film.group_id, title="Old video"
    )
    old = read_video(conn, OWNER, previous)
    assert old is not None and old.storage_key and old.poster_key
    obsolete = {old.storage_key, old.poster_key}
    original = getattr(stores.videos, operation)
    refused: list[str] = []

    def cleanup(key: str) -> bool | None:
        if key in obsolete and not refused:
            refused.append(key)
            raise OSError("obsolete file cleanup refused")
        return original(key)

    monkeypatch.setattr(stores.videos, operation, cleanup)
    caplog.set_level(logging.INFO)
    result = None
    failure = None
    try:
        result = build_video(
            conn,
            FakeVideoModels(),
            stores,
            OWNER,
            film.group_id,
            language=LANGUAGE,
            planner_model=PLANNER,
            workdir=tmp_path / "work",
        )
    except VideoFailed as error:
        failure = error

    assert len(refused) == 1 and refused[0] in obsolete
    current = latest_attempt(conn, OWNER, film.group_id, LANGUAGE)
    assert current is not None and current.status == "ready", (current, failure)
    assert failure is None and result == current.id
    assert current.error is None
    assert film_video(conn, OWNER, film.group_id, LANGUAGE) == current
    assert [video.id for video in list_ready_videos(conn, OWNER)] == [current.id]
    assert read_video(conn, OWNER, previous) is None
    assert current.storage_key and stores.videos.read(current.storage_key)[4:8] == b"ftyp"
    assert current.poster_key and stores.videos.read(current.poster_key)[:2] == b"\xff\xd8"
    assert all(not stores.videos.exists(key) for key in obsolete - set(refused))
    assert refused[0] in caplog.text
