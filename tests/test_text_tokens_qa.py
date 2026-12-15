"""TECH-80 — the token count reaches the app (design §5.1, §11.1): llama-server's
`/tokenize` → the inference client → the text backend → `POST /text/tokens` → the
app's models client."""

import json
import math

import httpx
from fastapi.testclient import TestClient

from inference.client import OpenAICompatClient
from inference.models_client import ModelsClient
from modelsvc.app import create_models_app
from modelsvc.backends.composite import CompositeBackend
from modelsvc.backends.fake import FakeBackend
from modelsvc.backends.text_backend import TextBackend

LLM_BASE_URL = "http://llm:8080/v1"
TEXT = "Бабушке восемьдесят лет"
MIXED_TEXT = "С днём рождения, бабушка Нина! 🎂🎉 Happy birthday"
SERVER_TOKENS = [2, 17, 4005, 9, 311]
COUNTED = 7


def tokenize_handler(seen: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": SERVER_TOKENS})
        return httpx.Response(404)

    return handler


class CountingClient:
    def count_tokens(self, text: str, *, timeout: float = 5.0) -> int | None:
        return COUNTED


class SilentBackend(FakeBackend):
    def text_tokens(self, text: str) -> int | None:
        return None


def models_client(backend) -> ModelsClient:
    transport = TestClient(create_models_app(backend))._transport
    return ModelsClient("http://modelsvc", transport=transport)


# --- the inference client asks llama-server ----------------------------------------------


def test_count_tokens_returns_the_number_of_tokens_from_tokenize():
    seen: list[httpx.Request] = []
    client = OpenAICompatClient(LLM_BASE_URL, transport=httpx.MockTransport(
        tokenize_handler(seen)))

    count = client.count_tokens(TEXT)

    assert count == len(SERVER_TOKENS)
    tokenize = [request for request in seen if request.url.path == "/tokenize"]
    assert len(tokenize) == 1
    assert tokenize[0].method == "POST"
    assert json.loads(tokenize[0].content)["content"] == TEXT


def test_count_tokens_is_none_once_the_server_cannot_answer():
    answering = {"up": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if not answering["up"]:
            raise httpx.ConnectError("llama-server stopped")
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": SERVER_TOKENS})
        return httpx.Response(404)

    counting = OpenAICompatClient(LLM_BASE_URL, transport=httpx.MockTransport(handler))
    no_tokenize = OpenAICompatClient(LLM_BASE_URL, transport=httpx.MockTransport(
        lambda request: httpx.Response(404, text="not found")))

    assert counting.count_tokens(TEXT) == len(SERVER_TOKENS)
    answering["up"] = False
    assert counting.count_tokens(TEXT) is None
    assert no_tokenize.count_tokens(TEXT) is None


# --- the models service -------------------------------------------------------------------


def test_text_backend_counts_with_a_client_that_can_and_none_without():
    assert TextBackend(CountingClient()).text_tokens(TEXT) == COUNTED
    assert TextBackend(object()).text_tokens(TEXT) is None


def test_composite_backend_counts_through_its_text_backend():
    backend = CompositeBackend(embed=None, text=TextBackend(CountingClient()))

    assert backend.text_tokens(TEXT) == COUNTED


def test_text_tokens_endpoint_answers_the_backend_count():
    with TestClient(create_models_app(FakeBackend())) as tc:
        resp = tc.post("/text/tokens", json={"text": MIXED_TEXT})

    assert resp.status_code == 200
    assert resp.json() == {"tokens": math.ceil(len(MIXED_TEXT) / 3)}


def test_text_tokens_endpoint_answers_null_when_the_backend_cannot_count():
    with TestClient(create_models_app(FakeBackend())) as tc:
        counted = tc.post("/text/tokens", json={"text": TEXT})
    with TestClient(create_models_app(SilentBackend())) as tc:
        silent = tc.post("/text/tokens", json={"text": TEXT})

    assert counted.json() == {"tokens": math.ceil(len(TEXT) / 3)}
    assert silent.status_code == 200
    assert silent.json() == {"tokens": None}


# --- the app's models client ----------------------------------------------------------------


def test_models_client_returns_the_served_count():
    assert models_client(FakeBackend()).text_tokens(MIXED_TEXT) == math.ceil(
        len(MIXED_TEXT) / 3)


def test_models_client_returns_none_when_the_service_cannot_count():
    assert models_client(FakeBackend()).text_tokens(TEXT) == math.ceil(len(TEXT) / 3)
    assert models_client(SilentBackend()).text_tokens(TEXT) is None
