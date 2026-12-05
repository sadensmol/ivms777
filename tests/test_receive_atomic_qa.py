"""A received photo is written in ONE transaction: the photo, its facets, its source and
its jobs land together or not at all, and the connection is left out of any transaction
(design §5: app writes are small and short). A half-written photo has no jobs for the
stages after the failure, so it is never captioned or embedded, and a re-upload of the
same bytes only links to it."""

import sqlite3

import pytest

from ingest.receive import receive
from storage.local import LocalStorage
from tests.factories import add_upload
from tests.fixtures import jpeg_bytes_with_exif, sha

REFUSAL = "jobs table refused the write"
STAGES = {"thumbnail", "embed", "taxonomy", "caption", "caption_embed"}


@pytest.fixture
def originals(tmp_path):
    return LocalStorage(tmp_path / "originals")


def _counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {table: conn.execute(f"SELECT count(*) AS c FROM {table}").fetchone()["c"]
            for table in ("photos", "photo_facets", "photo_sources", "jobs")}


def test_a_write_that_fails_midway_leaves_no_part_of_the_photo(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes_with_exif()
    conn.execute(
        "CREATE TEMP TRIGGER refuse_caption_job BEFORE INSERT ON jobs"
        f" WHEN NEW.stage = 'caption' BEGIN SELECT RAISE(ABORT, '{REFUSAL}'); END"
    )

    with pytest.raises(sqlite3.IntegrityError, match=REFUSAL):
        receive(conn, originals, owner_id=1, upload_id=upload_id,
                rel_path="a.jpg", declared_hash=sha(data), data=data)

    assert _counts(conn) == {"photos": 0, "photo_facets": 0, "photo_sources": 0, "jobs": 0}
    assert conn.in_transaction is False


def test_the_same_bytes_received_again_after_a_failed_write_become_a_whole_photo(
    conn, originals
):
    upload_id = add_upload(conn)
    data = jpeg_bytes_with_exif()
    conn.execute(
        "CREATE TEMP TRIGGER refuse_caption_job BEFORE INSERT ON jobs"
        f" WHEN NEW.stage = 'caption' BEGIN SELECT RAISE(ABORT, '{REFUSAL}'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match=REFUSAL):
        receive(conn, originals, owner_id=1, upload_id=upload_id,
                rel_path="a.jpg", declared_hash=sha(data), data=data)
    conn.execute("DROP TRIGGER refuse_caption_job")

    result = receive(conn, originals, owner_id=1, upload_id=upload_id,
                     rel_path="a.jpg", declared_hash=sha(data), data=data)

    assert result.created is True
    stages = {row["stage"] for row in conn.execute(
        "SELECT stage FROM jobs WHERE photo_id = ?", (result.photo_id,))}
    assert stages == STAGES
