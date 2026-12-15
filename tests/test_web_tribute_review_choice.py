"""TECH-89 review fix B1: the review form posts its photos as a choice, so no box checked is
refused with 422 on Suggest and on Create, never read as the default 24 photos — design
§11, §13."""

from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient

from tests.test_tribute_qa import ANNA, TributeModel, add_person_photos, stored_tributes
from tests.test_tribute_review_qa import StoryModel, stories
from web.app import create_app

CREATE_URL = "/organize/tributes"
REVIEW_URL = "/organize/tributes/new"
SUGGEST_URL = "/organize/tributes/suggest"
STORY_TEXTS = ("One.", "Two.", "Three.")


class HiddenFields(HTMLParser):
    """Each hidden input of the page as name -> value."""

    def __init__(self) -> None:
        super().__init__()
        self.fields: dict[str, str] = {}

    def handle_starttag(self, tag, attrs):
        attributes = {name: value or "" for name, value in attrs}
        if tag == "input" and attributes.get("type") == "hidden":
            self.fields[attributes.get("name", "")] = attributes.get("value", "")


@pytest.fixture
def client(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client
        test_client.app.state.await_tribute_suggestions()
        test_client.app.state.await_tribute()


@pytest.fixture
def anna(client) -> int:
    return add_person_photos(client.app.state.context.conn, ANNA, {pid: pid for pid in range(1, 6)})


def test_the_review_form_posts_its_photos_as_a_choice(client, anna):
    parsed = HiddenFields()
    parsed.feed(client.get(f"{REVIEW_URL}?person_id={anna}").text)

    assert parsed.fields.get("choice")
    assert parsed.fields.get("person_id") == str(anna)


def test_suggest_with_no_photo_checked_is_refused_and_asks_no_model(client, anna):
    model = StoryModel(stories(*STORY_TEXTS))
    client.app.state.inference_override = model

    response = client.post(SUGGEST_URL, data={"person_id": str(anna), "choice": "photos"})
    client.app.state.await_tribute_suggestions()

    assert response.status_code == 422
    assert response.text.strip()
    assert model.prompts == []
    assert client.app.state.tribute_suggestions == {}


def test_create_with_no_photo_checked_is_refused_and_writes_nothing(client, anna):
    model = TributeModel({})
    client.app.state.inference_override = model

    response = client.post(CREATE_URL, data={"person_id": str(anna), "choice": "photos",
                                              "prompt": "A story."},
                           follow_redirects=False)
    client.app.state.await_tribute()

    assert response.status_code == 422
    assert client.app.state.tribute_job is None
    assert model.writing_prompts == []
    assert stored_tributes(client.app.state.context.conn) == {}
