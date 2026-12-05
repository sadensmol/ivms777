"""TECH-80 — a completion cut at the token limit is named in the models service
(design §11.1): the text still comes back, and one warning says it was cut."""

import json
import logging

import httpx
import pytest

from inference.client import OpenAICompatClient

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
