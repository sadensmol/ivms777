"""AC8: with Russian chosen, Organize shows its principle names, grains, date album
titles and album descriptions in Russian."""

from tests.factories import add_photo
from tests.i18n_qa.support import has_cyrillic, store_language


def _two_photos_on_5_march_2024(client) -> None:
    conn = client.app.state.context.conn
    add_photo(conn, photo_id=1, content_hash="h1", thumb_key="1.jpg",
              shot_at="2024-03-05T09:00:00", camera="X-T5")
    add_photo(conn, photo_id=2, content_hash="h2", thumb_key="2.jpg",
              shot_at="2024-03-05T09:10:00", camera="X-T5")


def test_a_month_album_has_a_russian_title_and_description(client):
    _two_photos_on_5_march_2024(client)
    store_language(client, "ru")

    body = client.get("/organize?by=date&grain=month").text

    assert "Март 2024" in body
    assert "March 2024" not in body
    assert "2 фотографии" in body
    assert "2 photos" not in body


def test_a_day_album_has_a_russian_short_month(client):
    _two_photos_on_5_march_2024(client)
    store_language(client, "ru")

    body = client.get("/organize?by=date&grain=day").text

    assert "5 мар. 2024" in body
    assert "5 Mar 2024" not in body


def test_the_principle_and_grain_names_are_russian(client):
    _two_photos_on_5_march_2024(client)
    store_language(client, "ru")

    body = client.get("/organize?by=date").text

    for english in ("By date", "By camera", "By place", ">Month<", ">Day<", ">Year<"):
        assert english not in body, english
    assert has_cyrillic(body)
