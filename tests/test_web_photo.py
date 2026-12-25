import pytest
from fastapi.testclient import TestClient

from embedding.fakes import FakeEmbedder
from embedding.store import write_vector
from ingest.receive import receive
from ingest.worker import drain, thumbnail_handler
from tests.factories import add_photo, add_upload, receive_clip
from tests.fixtures import jpeg_bytes_with_exif, make_clip, process_library, sha
from tests.pages import Page, visible_text
from web.app import create_app


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    ctx = app.state.context
    upload_id = add_upload(ctx.conn)
    data = jpeg_bytes_with_exif(model="X-T5")
    receive(
        ctx.conn, ctx.originals, owner_id=1, upload_id=upload_id,
        rel_path="Pictures/holiday/a.jpg", declared_hash=sha(data), data=data,
    )
    drain(ctx.conn, {"thumbnail": thumbnail_handler(ctx.originals, ctx.derived, 320, 1600)})
    with TestClient(app) as test_client:
        yield test_client


def _nav(body: str, title: str) -> str | None:
    found = Page(body).titled_links(title)
    return found[0] if found else None


def _thumbs(page: Page) -> set[str]:
    return {src.split("?", 1)[0] for src in page.images()}


def _first_id(client):
    return client.app.state.context.conn.execute("SELECT id FROM photos LIMIT 1").fetchone()["id"]


def test_photo_page_shows_exif_and_source_path(client):
    text = visible_text(client.get(f"/photo/{_first_id(client)}").text)
    assert "X-T5" in text
    assert "Pictures/holiday/a.jpg" in text


def test_photo_page_shows_every_duplicate_path_and_wasted_space(client):
    ctx = client.app.state.context
    base = _first_id(client)
    upload_id = add_upload(ctx.conn)
    ctx.conn.execute("UPDATE photos SET bytes = 1000 WHERE id = ?", (base,))
    ctx.conn.execute(
        "INSERT INTO photo_sources(photo_id, upload_id, rel_path, filename)"
        " VALUES (?, ?, 'Backup/a.jpg', 'a.jpg')",
        (base, upload_id),
    )
    text = visible_text(client.get(f"/photo/{base}").text)
    assert "Pictures/holiday/a.jpg" in text
    assert "Backup/a.jpg" in text


def test_photo_page_serves_the_detail_image(client):
    photo_id = _first_id(client)
    assert client.get(f"/photo/{photo_id}").status_code == 200
    detail = client.get(f"/thumb/{photo_id}?size=detail")
    assert detail.status_code == 200
    assert detail.headers["content-type"] == "image/jpeg"


def test_unknown_photo_is_404(client):
    assert client.get("/photo/99999").status_code == 404


def _dated(conn, pid, shot_at):
    add_photo(conn, photo_id=pid, content_hash=f"n{pid}", thumb_key=f"{pid}.jpg", shot_at=shot_at)


def test_photo_page_links_to_newer_and_older_neighbors(client):
    conn = client.app.state.context.conn
    # Dates in 2030 keep these three contiguous, clear of the fixture photo.
    _dated(conn, 101, "2030-01-01T00:00:00")  # older
    _dated(conn, 102, "2030-06-01T00:00:00")  # this one
    _dated(conn, 103, "2030-12-01T00:00:00")  # newer
    body = client.get("/photo/102").text
    assert _nav(body, "Previous (←)") == "/photo/103"
    assert _nav(body, "Next (→)") == "/photo/101"


def test_photo_page_omits_the_newer_arrow_at_the_newest(client):
    conn = client.app.state.context.conn
    _dated(conn, 301, "2099-01-01T00:00:00")  # newest in the whole library
    body = client.get("/photo/301").text
    assert _nav(body, "Previous (←)") is None
    assert _nav(body, "Next (→)") is not None


def test_photo_page_shows_ai_title_description_and_caption(client):
    conn = client.app.state.context.conn
    base = _first_id(client)
    conn.execute(
        "UPDATE photos SET caption = ?, caption_model = ?, ai_title = ?, ai_description = ?"
        " WHERE id = ?",
        ("a dog on a beach", "fake-vlm", "Beach day", "A dog runs on the sand.", base),
    )
    text = visible_text(client.get(f"/photo/{base}").text)
    for shown in ("Beach day", "A dog runs on the sand.", "a dog on a beach", "fake-vlm"):
        assert shown in text, shown


def test_photo_page_shows_model_tags_grouped_by_dimension(client):
    conn = client.app.state.context.conn
    base = _first_id(client)
    # tags are seeded at app startup; attach one to this photo
    tag_id = conn.execute(
        "SELECT id FROM tags WHERE dimension = 'setting' AND label = 'beach'"
    ).fetchone()["id"]
    conn.execute(
        "INSERT INTO photo_tags(photo_id, tag_id, score, source) VALUES (?, ?, 0.87, 'siglip')",
        (base, tag_id),
    )
    text = visible_text(client.get(f"/photo/{base}").text)
    assert "beach" in text
    assert "setting" in text
    assert "siglip" in text


def test_photo_page_defers_the_similar_strip(client):
    # The similar-photos scan is expensive; the page must render immediately and
    # hand the strip to an async HTMX fetch instead of blocking on it.
    photo_id = _first_id(client)
    page = Page(client.get(f"/photo/{photo_id}").text)
    assert not [link for link in page.links() if "ctx=similar:" in link]
    assert page.find_all(hx_get=f"/photo/{photo_id}/similar", hx_trigger="load")


def test_similar_strip_lists_other_photos_with_reasons_and_ctx(client):
    # This strip now loads via the async fragment route, not the /photo body.
    ctx = client.app.state.context
    fake = FakeEmbedder()
    base = _first_id(client)
    write_vector(ctx.conn, base, fake.embed_texts(["a"])[0])
    other = add_photo(ctx.conn, content_hash="bb" * 32, thumb_key="bb.jpg")
    write_vector(ctx.conn, other, fake.embed_texts(["a"])[0])  # identical → nearest
    page = Page(client.get(f"/photo/{base}/similar").text)
    [item] = page.find_all("a", href=f"/photo/{other}?ctx=similar:{base}")
    assert f"/thumb/{other}" in {e.attrs.get("src", "").split("?")[0] for e in item.descendants}
    assert item.text


def test_similar_photo_closes_up_to_its_origin_photo_then_to_the_grid(client):
    ctx = client.app.state.context
    fake = FakeEmbedder()
    base = _first_id(client)
    write_vector(ctx.conn, base, fake.embed_texts(["a"])[0])
    other = add_photo(ctx.conn, content_hash="cc" * 32, thumb_key="cc.jpg", caption="x")
    write_vector(ctx.conn, other, fake.embed_texts(["a"])[0])

    body = client.get(f"/photo/{other}?ctx=similar:{base}").text

    assert "Similar to" in visible_text(body)
    assert _nav(body, "Back") == f"/photo/{base}?ctx=library"
    assert _nav(client.get(f"/photo/{base}?ctx=library").text, "Back") == "/library"


def test_similar_layer_shows_both_photos_own_words_before_the_table(client):
    # What is being compared is read BEFORE how it scored: the base photo's and this
    # photo's own title/description/caption, in the table's Base|This order (§13).
    ctx = client.app.state.context
    fake = FakeEmbedder()
    base = _first_id(client)
    write_vector(ctx.conn, base, fake.embed_texts(["a"])[0])
    other = add_photo(ctx.conn, content_hash="dd" * 32, thumb_key="dd.jpg")
    write_vector(ctx.conn, other, fake.embed_texts(["a"])[0])
    for pid, title, desc, cap in (
        (base, "Beach day", "A dog runs on the sand.", "a dog on a beach"),
        (other, "Park day", "A dog runs on the grass.", "a dog in a park"),
    ):
        ctx.conn.execute(
            "UPDATE photos SET ai_title=?, ai_description=?, caption=? WHERE id=?",
            (title, desc, cap, pid),
        )

    body = client.get(f"/photo/{other}?ctx=similar:{base}").text

    shown = visible_text(body)
    head = shown[: shown.index("Why similar")]
    for text in ("Beach day", "A dog runs on the sand.", "a dog on a beach",
                 "Park day", "A dog runs on the grass.", "a dog in a park"):
        assert text in head
    assert head.index("Beach day") < head.index("Park day")
    assert shown.count("Park day") == 1


# --- "Show more" — the loose tail (§9) --------------------------------------


def _moment_photo(ctx, content_hash, *, shot_at, caption):
    """A photo that shares only a MOMENT with the base — no vector, no tags. Its
    only route into the strip is the loose pass."""
    return add_photo(
        ctx.conn, content_hash=content_hash, thumb_key=f"{content_hash[:4]}.jpg",
        caption=caption, shot_at=shot_at, gps_lat=42.0, gps_lon=42.0,
    )


def test_show_more_is_offered_only_when_the_strict_strip_is_short(client):
    ctx = client.app.state.context
    base = _first_id(client)
    write_vector(ctx.conn, base, FakeEmbedder().embed_texts(["a"])[0])
    assert "Show more" in visible_text(client.get(f"/photo/{base}/similar").text)


def test_show_more_reveals_looser_matches_the_strict_pass_refused(client):
    ctx = client.app.state.context
    base = _first_id(client)
    ctx.conn.execute(
        "UPDATE photos SET shot_at = ?, gps_lat = 42.0, gps_lon = 42.0 WHERE id = ?",
        ("2023-12-01T14:00:00", base),
    )
    write_vector(ctx.conn, base, FakeEmbedder().embed_texts(["a"])[0])
    # Same minute, same spot, but nothing else in common — a moment-only pair.
    nearby = _moment_photo(ctx, "dd" * 32, shot_at="2023-12-01T14:02:00", caption="something else")

    strict = Page(client.get(f"/photo/{base}/similar").text)
    assert f"/thumb/{nearby}" not in _thumbs(strict)

    loose = Page(client.get(f"/photo/{base}/similar?loose=1").text)
    assert f"/thumb/{nearby}" in _thumbs(loose)
    assert "same time & place" in loose.text


def test_the_loose_pass_never_repeats_a_strict_result(client):
    ctx = client.app.state.context
    fake = FakeEmbedder()
    base = _first_id(client)
    write_vector(ctx.conn, base, fake.embed_texts(["a"])[0])
    twin = add_photo(ctx.conn, content_hash="ee" * 32, thumb_key="ee.jpg")
    write_vector(ctx.conn, twin, fake.embed_texts(["a"])[0])   # identical → strict hit

    assert f"/thumb/{twin}" in _thumbs(Page(client.get(f"/photo/{base}/similar").text))
    assert f"/thumb/{twin}" not in _thumbs(Page(client.get(f"/photo/{base}/similar?loose=1").text))


def test_a_loose_thumbnail_pages_within_the_expanded_set(client):
    """§13.1 rule 6: prev/next moves within the layer the user can SEE. A loose
    thumbnail carries `:more`, so its layer is strict + loose, not strict alone."""
    ctx = client.app.state.context
    base = _first_id(client)
    ctx.conn.execute(
        "UPDATE photos SET shot_at = ?, gps_lat = 42.0, gps_lon = 42.0 WHERE id = ?",
        ("2023-12-01T14:00:00", base),
    )
    write_vector(ctx.conn, base, FakeEmbedder().embed_texts(["a"])[0])
    nearby = _moment_photo(ctx, "ff" * 32, shot_at="2023-12-01T14:02:00", caption="something else")

    loose = client.get(f"/photo/{base}/similar?loose=1").text
    assert f"/photo/{nearby}?ctx=similar:{base}:more" in Page(loose).links()

    # Regression: `+more` decoded to a space, so the layer fell back to the whole library.
    body = client.get(f"/photo/{nearby}?ctx=similar:{base}:more").text
    assert "Similar to" in visible_text(body)
    assert _nav(body, "Back") == f"/photo/{base}?ctx=library"



def _named_faces(client, photo, names_per_face):
    from tests.factories import add_face, add_face_group, add_person

    conn = client.app.state.context.conn
    people = {}
    for name in names_per_face:
        if name not in people:
            people[name] = add_person(conn, name=name)
        group = add_face_group(conn, person_id=people[name])
        add_face(conn, photo_id=photo, group_id=group, vector=(1.0, 0.0))
    return people


def test_photo_page_names_the_recognised_people_as_plain_text(client):
    photo = _first_id(client)
    people = _named_faces(client, photo, ["Zebediah", "Quillon"])

    body = client.get(f"/photo/{photo}").text

    page = Page(body)
    assert "Zebediah" in page.text and "Quillon" in page.text
    assert all(f"/people/{person}" not in page.links() and f"/voices/{person}" not in page.links()
               for person in people.values())


def test_photo_page_names_a_person_found_in_two_groups_once(client):
    photo = _first_id(client)
    _named_faces(client, photo, ["Zebediah", "Zebediah"])

    assert visible_text(client.get(f"/photo/{photo}").text).count("Zebediah") == 1


def test_photo_page_names_the_person_not_their_voice_and_follows_a_rename(client):
    from feed.saved_voices import create_voice

    photo = _first_id(client)
    person = _named_faces(client, photo, ["Zebediah"])["Zebediah"]
    create_voice(client.app.state.context.conn, 1, "Quillon", person_id=person)

    before = visible_text(client.get(f"/photo/{photo}").text)
    renamed = client.post(f"/people/{person}/rename", data={"name": "Ozymandias"})
    after = visible_text(client.get(f"/photo/{photo}").text)

    assert "Zebediah" in before and "Quillon" not in before
    assert renamed.status_code == 200
    assert "Ozymandias" in after and "Zebediah" not in after and "Quillon" not in after


def _played_clip(client, tmp_path):
    ctx = client.app.state.context
    clip = make_clip(tmp_path / "src" / "clip.mov", ("red", "blue"), 3.0, tagged=True)
    result = receive_clip(ctx.conn, ctx.originals, clip, rel_path="Trip/clip.mov")
    assert result.created is True
    process_library(ctx)
    return result.photo_id, clip.read_bytes()


def test_the_clip_file_serves_its_prepared_playback_copy_with_byte_ranges(
    client, color_models, tmp_path
):
    photo_id, original = _played_clip(client, tmp_path)

    whole = client.get(f"/photo/{photo_id}/file")
    part = client.get(f"/photo/{photo_id}/file", headers={"Range": "bytes=0-1023"})

    assert whole.status_code == 200
    assert whole.headers["content-type"] == "video/mp4"
    assert whole.content[4:8] == b"ftyp"
    assert whole.content != original
    assert part.status_code == 206
    assert part.headers["content-range"] == f"bytes 0-1023/{len(whole.content)}"
    assert part.content == whole.content[:1024]


def test_the_clip_file_refuses_an_unsatisfiable_range_and_a_photo_without_a_clip(
    client, color_models, tmp_path
):
    image_id = _first_id(client)
    photo_id, _ = _played_clip(client, tmp_path)
    size = len(client.get(f"/photo/{photo_id}/file").content)

    beyond = client.get(f"/photo/{photo_id}/file", headers={"Range": f"bytes={size + 10}-"})

    assert beyond.status_code == 416
    assert client.get(f"/photo/{image_id}/file").status_code == 404
    assert client.get("/photo/99999/file").status_code == 404
