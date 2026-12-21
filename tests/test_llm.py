import json
import os

import httpx
import pytest
from pydantic import BaseModel

from verified_rag.llm import (
    Endpoint,
    LlmClient,
    LlmError,
    client_from_env,
    strip_fences,
)

MESSAGES = [{"role": "user", "content": "hello"}]


class Answer(BaseModel):
    value: int


class Server:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, request):
        self.seen.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": "x"})
        if isinstance(reply, dict):
            return httpx.Response(200, json=reply)
        return httpx.Response(200, json=chat_body(reply))


def chat_body(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def make_client(tmp_path, replies, fallback_replies=None):
    primary_server = Server(replies)
    primary = Endpoint("https://primary.test/v1", "secret-one", "model-a")
    fallback = None
    fallback_server = None
    if fallback_replies is not None:
        fallback_server = Server(fallback_replies)
        fallback = Endpoint("https://fallback.test/v1", "secret-two", "model-b")

    def route(request):
        if request.url.host == "fallback.test":
            return fallback_server(request)
        return primary_server(request)

    http = httpx.Client(transport=httpx.MockTransport(route))
    client = LlmClient(primary, fallback, str(tmp_path / "cache"), http)
    return client, primary_server, fallback_server


def test_complete_sends_an_openai_style_request(tmp_path):
    client, server, _ = make_client(tmp_path, ["hi there"])
    result = client.complete(MESSAGES)
    assert result.text == "hi there"
    assert result.model == "model-a"
    assert result.cached is False
    request = server.seen[0]
    assert str(request.url) == "https://primary.test/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret-one"
    body = json.loads(request.content)
    assert body["model"] == "model-a"
    assert body["messages"] == MESSAGES
    assert body["temperature"] == 0.0


def test_second_identical_call_comes_from_the_cache(tmp_path):
    client, server, _ = make_client(tmp_path, ["first"])
    client.complete(MESSAGES)
    again = client.complete(MESSAGES)
    assert again.text == "first"
    assert again.cached is True
    assert len(server.seen) == 1
    assert client.cache_hits == 1


def test_cache_survives_a_new_client(tmp_path):
    client, _, _ = make_client(tmp_path, ["first"])
    client.complete(MESSAGES)
    other, server, _ = make_client(tmp_path, [])
    assert other.complete(MESSAGES).text == "first"
    assert len(server.seen) == 0


def test_different_messages_do_not_share_a_cache_entry(tmp_path):
    client, server, _ = make_client(tmp_path, ["one", "two"])
    client.complete(MESSAGES)
    other = [{"role": "user", "content": "different"}]
    assert client.complete(other).text == "two"
    assert len(server.seen) == 2


def test_nonzero_temperature_is_never_cached(tmp_path):
    client, server, _ = make_client(tmp_path, ["a", "b"])
    client.complete(MESSAGES, temperature=0.7)
    assert client.complete(MESSAGES, temperature=0.7).text == "b"
    assert len(server.seen) == 2
    assert os.path.exists(tmp_path / "cache") is False


def test_api_key_is_never_written_to_the_cache(tmp_path):
    client, _, _ = make_client(tmp_path, ["hello"])
    client.complete(MESSAGES)
    for name in os.listdir(tmp_path / "cache"):
        text = (tmp_path / "cache" / name).read_text()
        assert "secret-one" not in text


def test_a_broken_cache_file_is_ignored(tmp_path):
    client, _, _ = make_client(tmp_path, ["fresh"])
    key = client.cache_key(MESSAGES, 0.0, 1024)
    os.makedirs(tmp_path / "cache")
    (tmp_path / "cache" / (key + ".json")).write_text("{not json")
    assert client.complete(MESSAGES).text == "fresh"


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retryable_status_uses_the_fallback(tmp_path, status):
    client, _, fallback = make_client(tmp_path, [status], ["from fallback"])
    result = client.complete(MESSAGES)
    assert result.text == "from fallback"
    assert result.fallback_used is True
    assert result.model == "model-b"
    assert fallback.seen[0].headers["authorization"] == "Bearer secret-two"
    assert client.fallbacks == 1


def test_timeout_uses_the_fallback(tmp_path):
    slow = httpx.ConnectTimeout("slow")
    client, _, _ = make_client(tmp_path, [slow], ["ok"])
    assert client.complete(MESSAGES).fallback_used is True


def test_bad_request_does_not_use_the_fallback(tmp_path):
    client, _, fallback = make_client(tmp_path, [400], ["unused"])
    with pytest.raises(LlmError, match="HTTP 400"):
        client.complete(MESSAGES)
    assert fallback.seen == []


def test_missing_fallback_raises_the_primary_error(tmp_path):
    client, _, _ = make_client(tmp_path, [503])
    with pytest.raises(LlmError, match="HTTP 503"):
        client.complete(MESSAGES)


def test_both_providers_failing_names_both(tmp_path):
    client, _, _ = make_client(tmp_path, [503], [429])
    with pytest.raises(LlmError) as info:
        client.complete(MESSAGES)
    assert "HTTP 503" in str(info.value)
    assert "HTTP 429" in str(info.value)
    assert "secret" not in str(info.value)


def test_reply_without_choices_counts_as_a_provider_failure(tmp_path):
    client, _, _ = make_client(tmp_path, [{"oops": 1}], ["ok"])
    result = client.complete(MESSAGES)
    assert result.text == "ok"
    assert result.fallback_used is True


def test_failed_calls_are_not_cached(tmp_path):
    client, _, _ = make_client(tmp_path, [503, "later"])
    with pytest.raises(LlmError):
        client.complete(MESSAGES)
    assert client.complete(MESSAGES).text == "later"


def test_complete_json_returns_the_model(tmp_path):
    client, _, _ = make_client(tmp_path, ['{"value": 7}'])
    assert client.complete_json(MESSAGES, Answer).value == 7


def test_complete_json_accepts_fenced_json(tmp_path):
    reply = '```json\n{"value": 3}\n```'
    client, _, _ = make_client(tmp_path, [reply])
    assert client.complete_json(MESSAGES, Answer).value == 3


def test_complete_json_retries_once_with_the_error(tmp_path):
    client, server, _ = make_client(tmp_path, ["nonsense", '{"value": 5}'])
    assert client.complete_json(MESSAGES, Answer).value == 5
    assert len(server.seen) == 2
    second = json.loads(server.seen[1].content)["messages"]
    assert second[-2] == {"role": "assistant", "content": "nonsense"}
    assert "not valid" in second[-1]["content"]


def test_complete_json_retries_a_schema_error(tmp_path):
    client, _, _ = make_client(tmp_path, ['{"value": "x"}', '{"value": 2}'])
    assert client.complete_json(MESSAGES, Answer).value == 2


def test_complete_json_gives_up_after_the_retry(tmp_path):
    client, server, _ = make_client(tmp_path, ["bad", "worse"])
    with pytest.raises(LlmError, match="no valid JSON"):
        client.complete_json(MESSAGES, Answer)
    assert len(server.seen) == 2


def test_complete_json_with_no_retries_makes_one_call(tmp_path):
    client, server, _ = make_client(tmp_path, ["bad"])
    with pytest.raises(LlmError):
        client.complete_json(MESSAGES, Answer, retries=0)
    assert len(server.seen) == 1


def test_invalid_json_is_not_cached(tmp_path):
    client, server, _ = make_client(tmp_path, ["bad", "worse", '{"value": 9}'])
    with pytest.raises(LlmError):
        client.complete_json(MESSAGES, Answer)
    assert client.complete_json(MESSAGES, Answer).value == 9
    assert len(server.seen) == 3


def test_a_valid_retry_is_cached_under_the_original_question(tmp_path):
    client, server, _ = make_client(tmp_path, ["bad", '{"value": 4}'])
    client.complete_json(MESSAGES, Answer)
    again = client.complete_json(MESSAGES, Answer)
    assert again.value == 4
    assert len(server.seen) == 2


def test_strip_fences_leaves_plain_text_alone():
    assert strip_fences('  {"a": 1}  ') == '{"a": 1}'
    assert strip_fences("```\nx\n```") == "x"
    assert strip_fences("```json\nx") == "x"


def test_client_from_env_reads_both_endpoints():
    environ = {
        "LLM_BASE_URL": "https://a.test/v1",
        "LLM_API_KEY": "k1",
        "LLM_MODEL": "m1",
        "LLM_FALLBACK_BASE_URL": "https://b.test/v1",
        "LLM_FALLBACK_API_KEY": "k2",
        "LLM_FALLBACK_MODEL": "m2",
    }
    client = client_from_env(environ)
    assert client.primary == Endpoint("https://a.test/v1", "k1", "m1")
    assert client.fallback == Endpoint("https://b.test/v1", "k2", "m2")


def test_client_from_env_allows_no_fallback():
    environ = {
        "LLM_BASE_URL": "https://a.test/v1",
        "LLM_API_KEY": "k1",
        "LLM_MODEL": "m1",
        "LLM_FALLBACK_API_KEY": "",
    }
    assert client_from_env(environ).fallback is None


def test_client_from_env_needs_a_key():
    with pytest.raises(LlmError, match="LLM_API_KEY"):
        client_from_env({"LLM_BASE_URL": "https://a.test", "LLM_MODEL": "m"})
