import hashlib
import json
import os
from dataclasses import dataclass

import httpx

DEFAULT_TIMEOUT = 30.0
DEFAULT_CACHE_DIR = ".llm_cache"
DEFAULT_MAX_TOKENS = 1024
RETRY_STATUSES = (408, 429, 500, 502, 503, 504)
FENCE = "```"


class LlmError(RuntimeError):
    pass


class ProviderError(LlmError):
    def __init__(self, message, retryable):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class Endpoint:
    base_url: str
    api_key: str
    model: str


@dataclass
class LlmResult:
    text: str
    model: str
    cached: bool = False
    fallback_used: bool = False


class LlmClient:
    def __init__(
        self,
        primary,
        fallback=None,
        cache_dir=DEFAULT_CACHE_DIR,
        http=None,
        timeout=DEFAULT_TIMEOUT,
    ):
        self.primary = primary
        self.fallback = fallback
        self.cache_dir = cache_dir
        self.http = http
        self.timeout = timeout
        self.requests = 0
        self.cache_hits = 0
        self.fallbacks = 0

    def complete(
        self,
        messages,
        temperature=0.0,
        max_tokens=DEFAULT_MAX_TOKENS,
    ):
        key = self.cache_key(messages, temperature, max_tokens)
        result = self.fetch(messages, temperature, max_tokens, key)
        self.save(key, temperature, result)
        return result

    def complete_json(
        self,
        messages,
        model_class,
        retries=1,
        max_tokens=DEFAULT_MAX_TOKENS,
    ):
        first_key = self.cache_key(messages, 0.0, max_tokens)
        history = list(messages)
        last_error = ""
        for _ in range(retries + 1):
            key = self.cache_key(history, 0.0, max_tokens)
            result = self.fetch(history, 0.0, max_tokens, key)
            try:
                parsed = parse_json(result.text, model_class)
            except ValueError as error:
                last_error = str(error)
                history = list(messages)
                history.append({"role": "assistant", "content": result.text})
                history.append({"role": "user", "content": retry_text(last_error)})
                continue
            self.save(first_key, 0.0, result)
            return parsed
        raise LlmError("no valid JSON after retry: " + short(last_error))

    def fetch(self, messages, temperature, max_tokens, key):
        cached = self.load(key, temperature)
        if cached is not None:
            self.cache_hits += 1
            return cached
        try:
            text = self.send(self.primary, messages, temperature, max_tokens)
            return LlmResult(text, self.primary.model)
        except ProviderError as error:
            if error.retryable is False or self.fallback is None:
                raise
            first_error = error
        self.fallbacks += 1
        try:
            text = self.send(self.fallback, messages, temperature, max_tokens)
        except ProviderError as error:
            raise LlmError(
                "primary failed ("
                + str(first_error)
                + ") and fallback failed ("
                + str(error)
                + ")"
            ) from error
        return LlmResult(text, self.fallback.model, False, True)

    def send(self, endpoint, messages, temperature, max_tokens):
        self.requests += 1
        url = endpoint.base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": "Bearer " + endpoint.api_key}
        body = {
            "model": endpoint.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            response = self.get_http().post(
                url, json=body, headers=headers, timeout=self.timeout
            )
        except httpx.TransportError as error:
            raise ProviderError(
                endpoint.model + ": " + type(error).__name__, True
            ) from error
        if response.status_code != 200:
            retryable = response.status_code in RETRY_STATUSES
            raise ProviderError(
                endpoint.model + ": HTTP " + str(response.status_code),
                retryable,
            )
        return read_text(endpoint, response)

    def get_http(self):
        if self.http is None:
            self.http = httpx.Client()
        return self.http

    def cache_key(self, messages, temperature, max_tokens):
        payload = {
            "model": self.primary.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        text = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def load(self, key, temperature):
        if temperature != 0 or self.cache_dir is None:
            return None
        path = os.path.join(self.cache_dir, key + ".json")
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            return LlmResult(data["text"], data["model"], True, False)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def save(self, key, temperature, result):
        if temperature != 0 or self.cache_dir is None or result.cached:
            return
        os.makedirs(self.cache_dir, exist_ok=True)
        path = os.path.join(self.cache_dir, key + ".json")
        temp_path = path + ".tmp"
        data = {"text": result.text, "model": result.model}
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        os.replace(temp_path, path)


def read_text(endpoint, response):
    try:
        text = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ProviderError(endpoint.model + ": bad response body", True) from error
    if not isinstance(text, str):
        raise ProviderError(endpoint.model + ": empty reply", True)
    return text


def parse_json(text, model_class):
    cleaned = strip_fences(text)
    try:
        data = json.loads(cleaned)
    except ValueError as error:
        raise ValueError("not JSON: " + str(error)) from error
    return model_class.model_validate(data)


def strip_fences(text):
    cleaned = text.strip()
    if not cleaned.startswith(FENCE):
        return cleaned
    lines = cleaned.split("\n")
    lines = lines[1:]
    if len(lines) > 0 and lines[-1].strip() == FENCE:
        lines = lines[:-1]
    return "\n".join(lines).strip()


def retry_text(error):
    return (
        "Your reply was not valid: " + short(error) + " Reply again with only the JSON."
    )


def short(text, limit=300):
    one_line = " ".join(text.split())
    if len(one_line) > limit:
        return one_line[:limit] + "..."
    return one_line


def client_from_env(environ=None, cache_dir=DEFAULT_CACHE_DIR):
    if environ is None:
        environ = os.environ
    primary = read_endpoint(environ, "LLM_")
    if primary is None:
        raise LlmError("LLM_API_KEY is not set")
    fallback = read_endpoint(environ, "LLM_FALLBACK_")
    return LlmClient(primary, fallback, cache_dir)


def read_endpoint(environ, prefix):
    key = environ.get(prefix + "API_KEY", "")
    url = environ.get(prefix + "BASE_URL", "")
    model = environ.get(prefix + "MODEL", "")
    if key == "" or url == "" or model == "":
        return None
    return Endpoint(url, key, model)
