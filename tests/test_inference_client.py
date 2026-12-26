import json
import logging

import httpx
import pytest

from inference.client import OpenAICompatClient, encode_image
from inference.fakes import FakeInferenceClient


def test_encode_image_produces_a_data_uri():
    assert encode_image(b"abc").startswith("data:image/jpeg;base64,")


def test_fake_client_returns_queued_responses_and_records_calls():
    client = FakeInferenceClient(["first", "second"])
    messages = [{"role": "user", "content": "hi"}]

    assert client.complete("m", messages) == "first"
    assert client.complete("m", messages) == "second"
    assert len(client.calls) == 2
    assert client.calls[0][0] == "m"


def test_fake_client_raises_when_exhausted():
    client = FakeInferenceClient([])
    with pytest.raises(AssertionError):
        client.complete("m", [{"role": "user", "content": "hi"}])


def test_client_posts_to_chat_completions_and_returns_content():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["content-type"].startswith("application/json")
        return httpx.Response(200, json={"choices": [{"message": {"content": "a caption"}}]})

    transport = httpx.MockTransport(handler)
    client = OpenAICompatClient("http://inference/v1", transport=transport)

    result = client.complete("gemma4:e4b", [{"role": "user", "content": "describe"}])
    assert result == "a caption"


def test_client_passes_json_schema_as_response_format():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    client = OpenAICompatClient("http://inference/v1", transport=httpx.MockTransport(handler))
    schema = {"type": "object", "properties": {"caption": {"type": "string"}}}
    client.complete("m", [{"role": "user", "content": "x"}], json_schema=schema)

    assert captured["response_format"]["type"] == "json_schema"
    assert captured["response_format"]["json_schema"]["schema"] == schema


def test_client_raises_on_http_error():
    client = OpenAICompatClient(
        "http://inference/v1",
        transport=httpx.MockTransport(lambda request: httpx.Response(500, text="boom")),
    )
    with pytest.raises(httpx.HTTPStatusError):
        client.complete("m", [{"role": "user", "content": "x"}])


MODEL = "gemma4-E2B"
PROMPT_TOKENS = 1774
ANSWER_TOKENS = 273
CUT_TEXT = '{"story": "Жили-были бабушка и дедушка, и однажды'
WHOLE_TEXT = '{"story": "Жили-были бабушка и дедушка."}'
SCHEMA = {"type": "object", "properties": {"story": {"type": "string"}}}
CUT_WORDS = ("cut", "truncat", "limit")


def completion(content: str, finish_reason: str) -> dict:
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": ANSWER_TOKENS,
                  "total_tokens": PROMPT_TOKENS + ANSWER_TOKENS},
    }


def client_answering(*bodies: dict) -> OpenAICompatClient:
    answers = iter(bodies)
    return OpenAICompatClient("http://llm:8080/v1", transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=json.dumps(next(answers)),
                                       headers={"content-type": "application/json"})))


def warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.levelno == logging.WARNING]


def assert_names_the_cut(record: logging.LogRecord) -> None:
    message = record.getMessage()
    assert MODEL in message, message
    assert str(PROMPT_TOKENS) in message, message
    assert str(ANSWER_TOKENS) in message, message
    assert any(word in message.lower() for word in CUT_WORDS), message


def test_a_cut_completion_returns_its_text_and_warns_once(caplog):
    client = client_answering(completion(CUT_TEXT, "length"))

    with caplog.at_level(logging.WARNING):
        text = client.complete(MODEL, [{"role": "user", "content": "tell"}],
                               max_tokens=ANSWER_TOKENS)

    assert text == CUT_TEXT
    found = warnings(caplog)
    assert len(found) == 1, [record.getMessage() for record in found]
    assert_names_the_cut(found[0])


def test_a_cut_json_schema_completion_warns_and_a_whole_one_does_not(caplog):
    client = client_answering(completion(WHOLE_TEXT, "stop"), completion(CUT_TEXT, "length"))
    messages = [{"role": "user", "content": "tell"}]

    with caplog.at_level(logging.WARNING):
        whole = client.complete(MODEL, messages, json_schema=SCHEMA)
        after_whole = len(warnings(caplog))
        cut = client.complete(MODEL, messages, json_schema=SCHEMA)

    assert whole == WHOLE_TEXT
    assert after_whole == 0
    assert cut == CUT_TEXT
    found = warnings(caplog)
    assert len(found) == 1, [record.getMessage() for record in found]
    assert_names_the_cut(found[0])


LLM_BASE_URL = "http://llm:8080/v1"
TOKEN_TEXT = "Бабушке восемьдесят лет"
SERVER_TOKENS = [2, 17, 4005, 9, 311]


def tokenize_handler(seen: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": SERVER_TOKENS})
        return httpx.Response(404)

    return handler


def test_count_tokens_returns_the_number_of_tokens_from_tokenize():
    seen: list[httpx.Request] = []
    client = OpenAICompatClient(LLM_BASE_URL, transport=httpx.MockTransport(
        tokenize_handler(seen)))

    count = client.count_tokens(TOKEN_TEXT)

    assert count == len(SERVER_TOKENS)
    tokenize = [request for request in seen if request.url.path == "/tokenize"]
    assert len(tokenize) == 1
    assert tokenize[0].method == "POST"
    assert json.loads(tokenize[0].content)["content"] == TOKEN_TEXT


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

    assert counting.count_tokens(TOKEN_TEXT) == len(SERVER_TOKENS)
    answering["up"] = False
    assert counting.count_tokens(TOKEN_TEXT) is None
    assert no_tokenize.count_tokens(TOKEN_TEXT) is None
