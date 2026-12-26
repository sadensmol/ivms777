import sqlite3
import struct
import subprocess
import threading

import imageio_ffmpeg
import pytest

from db.connection import connect
from ingest.jobs import stage_counts
from ingest.receive import (
    HashMismatchError,
    ReceiveFileParams,
    UnreadableImageError,
    known_hashes,
    link_existing,
    receive,
    receive_file,
)
from storage.keys import content_key
from storage.local import LocalStorage
from tests.factories import add_upload, receive_clip
from tests.fixtures import (
    CLIP_CAMERA,
    jpeg_bytes,
    jpeg_bytes_with_exif,
    make_audio_only_clip,
    make_clip,
    sha,
)


@pytest.fixture
def originals(tmp_path):
    return LocalStorage(tmp_path / "originals")


def test_receive_stores_the_original_under_its_content_key(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes()
    result = receive(
        conn, originals, owner_id=1, upload_id=upload_id,
        rel_path="Pictures/one.JPG", declared_hash=sha(data), data=data,
    )
    assert result.created is True
    assert originals.read(content_key(sha(data), ".jpg")) == data


def test_receive_records_the_local_path_it_came_from(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes()
    result = receive(
        conn, originals, owner_id=1, upload_id=upload_id,
        rel_path="Pictures/holiday/one.jpg", declared_hash=sha(data), data=data,
    )
    row = conn.execute(
        "SELECT rel_path, filename FROM photo_sources WHERE photo_id = ?", (result.photo_id,)
    ).fetchone()
    assert row["rel_path"] == "Pictures/holiday/one.jpg"
    assert row["filename"] == "one.jpg"


def test_receive_extracts_exif_and_derives_facets(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes_with_exif()
    result = receive(
        conn, originals, owner_id=1, upload_id=upload_id,
        rel_path="a.jpg", declared_hash=sha(data), data=data,
    )
    row = conn.execute(
        "SELECT shot_at, camera, width, height, bytes FROM photos WHERE id = ?",
        (result.photo_id,),
    ).fetchone()
    assert row["shot_at"].startswith("2025-07-12")
    assert row["camera"] == "TestCam"
    assert row["width"] == 64
    assert row["bytes"] == len(data)
    keys = {
        r["key"]
        for r in conn.execute(
            "SELECT key FROM photo_facets WHERE photo_id = ?", (result.photo_id,)
        )
    }
    assert "year" in keys


def test_receive_queues_a_thumbnail(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes()
    receive(
        conn, originals, owner_id=1, upload_id=upload_id,
        rel_path="a.jpg", declared_hash=sha(data), data=data,
    )
    assert stage_counts(conn, "thumbnail")["pending"] == 1


def test_receive_queues_an_embed(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes()
    receive(
        conn, originals, owner_id=1, upload_id=upload_id,
        rel_path="a.jpg", declared_hash=sha(data), data=data,
    )
    assert stage_counts(conn, "embed")["pending"] == 1


def test_receive_queues_taxonomy(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes()
    receive(
        conn, originals, owner_id=1, upload_id=upload_id,
        rel_path="a.jpg", declared_hash=sha(data), data=data,
    )
    assert stage_counts(conn, "taxonomy")["pending"] == 1


def test_receive_queues_caption(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes()
    receive(
        conn, originals, owner_id=1, upload_id=upload_id,
        rel_path="a.jpg", declared_hash=sha(data), data=data,
    )
    assert stage_counts(conn, "caption")["pending"] == 1


def test_the_same_bytes_from_two_paths_make_one_photo_and_two_sources(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes()
    first = receive(
        conn, originals, owner_id=1, upload_id=upload_id,
        rel_path="Pictures/a.jpg", declared_hash=sha(data), data=data,
    )
    second = receive(
        conn, originals, owner_id=1, upload_id=upload_id,
        rel_path="Desktop/a copy.jpg", declared_hash=sha(data), data=data,
    )
    assert second.photo_id == first.photo_id
    assert second.created is False
    assert second.source_added is True
    assert conn.execute("SELECT count(*) FROM photos").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM photo_sources").fetchone()[0] == 2
    assert stage_counts(conn, "thumbnail")["pending"] == 1


def test_the_same_path_twice_is_not_recorded_twice(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes()
    result = None
    for _ in range(2):
        result = receive(
            conn, originals, owner_id=1, upload_id=upload_id,
            rel_path="Pictures/a.jpg", declared_hash=sha(data), data=data,
        )
    assert result.source_added is False
    assert conn.execute("SELECT count(*) FROM photo_sources").fetchone()[0] == 1


def test_bytes_that_do_not_match_the_declared_hash_are_rejected(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes()
    with pytest.raises(HashMismatchError):
        receive(
            conn, originals, owner_id=1, upload_id=upload_id,
            rel_path="a.jpg", declared_hash="00" * 32, data=data,
        )
    assert conn.execute("SELECT count(*) FROM photos").fetchone()[0] == 0
    assert list(originals.iter_keys()) == []


def test_a_file_that_is_not_an_image_is_rejected_and_stores_nothing(conn, originals):
    upload_id = add_upload(conn)
    data = b"this is not a jpeg"
    with pytest.raises(UnreadableImageError):
        receive(
            conn, originals, owner_id=1, upload_id=upload_id,
            rel_path="notes.jpg", declared_hash=sha(data), data=data,
        )
    assert conn.execute("SELECT count(*) FROM photos").fetchone()[0] == 0
    assert list(originals.iter_keys()) == []


def test_known_hashes_returns_only_what_this_owner_already_has(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes()
    receive(
        conn, originals, owner_id=1, upload_id=upload_id,
        rel_path="a.jpg", declared_hash=sha(data), data=data,
    )
    assert known_hashes(conn, 1, [sha(data), "ff" * 32]) == {sha(data)}
    assert known_hashes(conn, 2, [sha(data)]) == set()


def test_link_existing_records_a_path_without_any_bytes(conn, originals):
    upload_id = add_upload(conn)
    data = jpeg_bytes()
    first = receive(
        conn, originals, owner_id=1, upload_id=upload_id,
        rel_path="Pictures/a.jpg", declared_hash=sha(data), data=data,
    )
    photo_id = link_existing(
        conn, owner_id=1, upload_id=upload_id,
        rel_path="Backup/a.jpg", content_hash=sha(data),
    )
    assert photo_id == first.photo_id
    assert conn.execute("SELECT count(*) FROM photo_sources").fetchone()[0] == 2
    assert link_existing(
        conn, owner_id=1, upload_id=upload_id, rel_path="x.jpg", content_hash="ff" * 32
    ) is None


REFUSAL = "jobs table refused the write"
STAGES = {"thumbnail", "embed", "taxonomy", "caption", "caption_embed"}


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


def _stored_files(originals):
    return sorted(path for path in originals.root.rglob("*") if path.is_file())


def test_receive_file_stores_a_clip_once_under_its_content_key(conn, originals, tmp_path):
    clip = make_clip(tmp_path / "src" / "clip.MOV", ("red", "blue"), 2.0)
    data = clip.read_bytes()

    result = receive_clip(conn, originals, clip, rel_path="Trip/clip.MOV")

    assert result.created is True
    assert result.content_hash == sha(data)
    row = conn.execute(
        "SELECT storage_key, bytes FROM photos WHERE id = ?", (result.photo_id,)
    ).fetchone()
    assert row["storage_key"] == content_key(sha(data), ".mov")
    assert row["bytes"] == len(data)
    assert originals.read(row["storage_key"]) == data
    paths = [r["rel_path"] for r in conn.execute(
        "SELECT rel_path FROM photo_sources WHERE photo_id = ?", (result.photo_id,))]
    assert paths == ["Trip/clip.MOV"]


def test_one_clip_from_two_paths_and_two_accounts_keeps_one_original(
    conn, originals, tmp_path
):
    clip = make_clip(tmp_path / "src" / "clip.mov", ("green",), 2.0)

    first = receive_clip(conn, originals, clip, rel_path="Trip/clip.mov")
    alias = receive_clip(conn, originals, clip, rel_path="Backup/renamed.mp4")
    other = receive_clip(conn, originals, clip, rel_path="Trip/clip.mov", owner_id=2)

    assert first.created is True
    assert alias.photo_id == first.photo_id
    assert alias.created is False
    assert alias.source_added is True
    assert other.created is True
    assert other.photo_id != first.photo_id
    owners = [r["owner_id"] for r in conn.execute("SELECT owner_id FROM photos ORDER BY owner_id")]
    assert owners == [1, 2]
    sources = {
        (r["owner_id"], r["rel_path"]) for r in conn.execute(
            "SELECT p.owner_id, s.rel_path FROM photo_sources s JOIN photos p ON p.id = s.photo_id"
        )
    }
    assert sources == {(1, "Trip/clip.mov"), (1, "Backup/renamed.mp4"), (2, "Trip/clip.mov")}
    assert len(_stored_files(originals)) == 1


def test_two_simultaneous_receipts_of_one_clip_make_one_item_with_both_paths(
    conn, originals, settings, tmp_path
):
    clip = make_clip(tmp_path / "src" / "clip.mp4", ("blue",), 2.0)
    upload_id = add_upload(conn, root_label="Trip")
    start = threading.Barrier(2)
    results, errors = [], []

    def arrive(rel_path):
        own = connect(settings.db_path)
        spooled = tmp_path / "spool" / rel_path
        spooled.parent.mkdir(parents=True, exist_ok=True)
        spooled.write_bytes(clip.read_bytes())
        try:
            start.wait(timeout=30)
            results.append(receive_file(own, originals, ReceiveFileParams(
                owner_id=1, upload_id=upload_id, rel_path=rel_path,
                declared_hash=sha(spooled.read_bytes()), source=spooled,
            )))
        except Exception as error:  # noqa: BLE001 - the test asserts there is none
            errors.append(error)
        finally:
            own.close()

    threads = [threading.Thread(target=arrive, args=(path,))
               for path in ("Trip/a.mp4", "Trip/b.mp4")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert errors == []
    assert sorted(result.created for result in results) == [False, True]
    assert len({result.photo_id for result in results}) == 1
    assert conn.execute("SELECT count(*) FROM photos").fetchone()[0] == 1
    paths = {r["rel_path"] for r in conn.execute("SELECT rel_path FROM photo_sources")}
    assert paths == {"Trip/a.mp4", "Trip/b.mp4"}
    assert len(_stored_files(originals)) == 1


def test_receive_file_rejects_a_clip_whose_bytes_do_not_match_the_declared_hash(
    conn, originals, tmp_path
):
    clip = make_clip(tmp_path / "src" / "clip.mp4", ("red",), 2.0)
    upload_id = add_upload(conn)

    with pytest.raises(HashMismatchError):
        receive_file(conn, originals, ReceiveFileParams(
            owner_id=1, upload_id=upload_id, rel_path="Trip/clip.mp4",
            declared_hash="00" * 32, source=clip,
        ))

    assert conn.execute("SELECT count(*) FROM photos").fetchone()[0] == 0
    assert _stored_files(originals) == []


def _truncated(tmp_path):
    whole = make_clip(tmp_path / "whole.mp4", ("red", "blue"), 3.0).read_bytes()
    path = tmp_path / "src" / "clip.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(whole[: len(whole) // 2])
    return path


def _not_a_video(tmp_path):
    path = tmp_path / "src" / "clip.mov"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00\x00\x00\x18ftypqt  " + b"not a movie" * 100)
    return path


def _audio_only(tmp_path):
    return make_audio_only_clip(tmp_path / "src" / "clip.m4v")


@pytest.mark.parametrize(
    "make_bad_clip",
    [
        pytest.param(_truncated, id="truncated"),
        pytest.param(_not_a_video, id="unreadable"),
        pytest.param(_audio_only, id="audio-only"),
    ],
)
def test_receive_file_rejects_a_clip_without_a_decodable_video_stream(
    conn, originals, tmp_path, make_bad_clip
):
    clip = make_bad_clip(tmp_path)
    upload_id = add_upload(conn)

    with pytest.raises(ValueError) as refused:
        receive_file(conn, originals, ReceiveFileParams(
            owner_id=1, upload_id=upload_id, rel_path=f"Trip/{clip.name}",
            declared_hash=sha(clip.read_bytes()), source=clip,
        ))

    assert not isinstance(refused.value, HashMismatchError)
    assert conn.execute("SELECT count(*) FROM photos").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0
    assert _stored_files(originals) == []


def test_receive_file_records_the_clip_capture_date_and_camera(conn, originals, tmp_path):
    clip = make_clip(tmp_path / "src" / "clip.mov", ("red",), 2.0, tagged=True)

    result = receive_clip(conn, originals, clip, rel_path="Trip/clip.mov")

    assert result.created is True
    row = conn.execute(
        "SELECT shot_at, camera FROM photos WHERE id = ?", (result.photo_id,)
    ).fetchone()
    assert row["shot_at"].startswith("2025-07-12")
    assert row["camera"] == CLIP_CAMERA


def test_receive_file_leaves_absent_clip_facts_unknown(conn, originals, tmp_path):
    clip = make_clip(tmp_path / "src" / "clip.mp4", ("red",), 2.0)

    result = receive_clip(conn, originals, clip, rel_path="Trip/clip.mp4")

    assert result.created is True
    row = conn.execute(
        "SELECT shot_at, camera FROM photos WHERE id = ?", (result.photo_id,)
    ).fetchone()
    assert row["shot_at"] is None
    assert row["camera"] is None


def test_receive_file_refuses_a_concat_script_named_like_a_clip(conn, originals, tmp_path):
    # S1: a concat script passed as a .mov made ffmpeg read the file next to it.
    make_clip(tmp_path / "src" / "neighbour.mp4", ("blue",), 2.0)
    script = tmp_path / "src" / "clip.mov"
    script.write_text("ffconcat version 1.0\nfile neighbour.mp4\nduration 2.0\n")
    upload_id = add_upload(conn)

    with pytest.raises(ValueError) as refused:
        receive_file(conn, originals, ReceiveFileParams(
            owner_id=1, upload_id=upload_id, rel_path="Trip/clip.mov",
            declared_hash=sha(script.read_bytes()), source=script,
        ))

    assert not isinstance(refused.value, HashMismatchError)
    assert conn.execute("SELECT count(*) FROM photos").fetchone()[0] == 0
    assert _stored_files(originals) == []


DECLARED_SECONDS_PER_FRAME = 200_000


def _clip_declaring_weeks_of_video(path):
    data = bytearray(make_clip(path, ("red", "blue"), 2.0).read_bytes())
    frames = struct.unpack_from(">I", data, data.find(b"stts") + 12)[0]
    total = frames * DECLARED_SECONDS_PER_FRAME
    struct.pack_into(">II", data, data.find(b"mvhd") + 16, 1, total)
    struct.pack_into(">I", data, data.find(b"tkhd") + 24, total)
    struct.pack_into(">II", data, data.find(b"mdhd") + 16, 1, total)
    struct.pack_into(">I", data, data.find(b"stts") + 16, DECLARED_SECONDS_PER_FRAME)
    struct.pack_into(">I", data, data.find(b"elst") + 12, total)
    path.write_bytes(bytes(data))
    return path


def test_receive_file_refuses_a_clip_that_declares_weeks_of_video(conn, originals, tmp_path):
    # S3: a declared duration had no absolute cap, so its transcode deadline had none.
    clip = _clip_declaring_weeks_of_video(tmp_path / "src" / "clip.mp4")
    upload_id = add_upload(conn)

    with pytest.raises(ValueError) as refused:
        receive_file(conn, originals, ReceiveFileParams(
            owner_id=1, upload_id=upload_id, rel_path="Trip/clip.mp4",
            declared_hash=sha(clip.read_bytes()), source=clip,
        ))

    assert not isinstance(refused.value, HashMismatchError)
    assert conn.execute("SELECT count(*) FROM photos").fetchone()[0] == 0
    assert _stored_files(originals) == []


OVERSIZED_FRAME = "8192x4352"  # 35.7 M pixels, above the 8K UHD frame of 33.2 M


def _clip_with_an_oversized_frame(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi",
         "-i", f"color=c=red:s={OVERSIZED_FRAME}:r=1:d=2", "-c:v", "libx264",
         "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)],
        check=True, capture_output=True,
    )
    return path


def test_receive_file_refuses_a_clip_whose_frame_is_larger_than_8k(conn, originals, tmp_path):
    # rv1-b4: a small file that declares a huge frame took gigabytes to decode.
    clip = _clip_with_an_oversized_frame(tmp_path / "src" / "clip.mp4")
    upload_id = add_upload(conn)

    with pytest.raises(ValueError) as refused:
        receive_file(conn, originals, ReceiveFileParams(
            owner_id=1, upload_id=upload_id, rel_path="Trip/clip.mp4",
            declared_hash=sha(clip.read_bytes()), source=clip,
        ))

    assert not isinstance(refused.value, HashMismatchError)
    assert conn.execute("SELECT count(*) FROM photos").fetchone()[0] == 0
    assert _stored_files(originals) == []
