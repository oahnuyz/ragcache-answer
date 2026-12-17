"""Small HTTP clients with one visible retry policy and no SDK dependencies."""
from __future__ import annotations

from dataclasses import dataclass
import json
import http.client
import math
import time
from typing import Any, Callable, Protocol, TypeVar
import urllib.error
import urllib.request

from .trace import Trace


class InvalidOutput(ValueError):
    """The model response cannot be committed to the current conversation."""


class RetryExhausted(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    base_url: str = "http://127.0.0.1:18081"
    chat_model: str = "gpt-6-sol"
    embedding_model: str = "doubao-embedding-vision-251215"
    chat_path: str = "/v1/responses"
    embedding_path: str = "/v1/embeddings"
    embedding_format: str = "multimodal"
    expected_chat_response_model: str | None = None
    expected_embedding_response_model: str | None = None
    dimensions: int | None = 2048
    reasoning_effort: str | None = "xhigh"
    temperature: float = 0.0
    max_tokens: int = 32000
    timeout_seconds: float = 900.0
    retries: int = 3
    retry_delay_seconds: float = 1.0


class Transport(Protocol):
    def post(self, path: str, payload: dict) -> dict: ...


class HTTPTransport:
    def __init__(self, base_url: str, api_key: str, timeout: float = 900.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        # Loopback gateways must not be routed through a system HTTP proxy.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(self, path: str, payload: dict) -> dict:
        request = urllib.request.Request(
            self.base_url + path, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"},
        )
        with self.opener.open(request, timeout=self.timeout) as response:
            if response.headers.get_content_type() == "text/event-stream":
                from .responses import read_completed
                return read_completed(response)
            return json.load(response)


T = TypeVar("T")


class ModelClient:
    def __init__(self, config: ModelConfig, transport: Transport):
        self.config = config
        self.transport = transport

    def _request(self, path: str, payload: dict, validate: Callable[[dict], T],
                 trace: Trace, stage: str, *, retries: int | None = None) -> T:
        """Retry the identical request; no history or tool state has changed yet."""
        retries = self.config.retries if retries is None else retries
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            call_id = trace.start_request(stage, payload, self.config.base_url.rstrip("/") + path)
            start = time.perf_counter()
            try:
                response = self.transport.post(path, payload)
                trace.emit("api_response", call_id=call_id, stage=stage, response=response,
                           seconds=time.perf_counter() - start)
                result = validate(response)
            except (InvalidOutput, json.JSONDecodeError, urllib.error.URLError,
                    TimeoutError, ConnectionError, http.client.HTTPException) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    trace.emit("http_error", call_id=call_id, status=exc.code,
                               reason="HTTP request failed")
                trace.emit("api_decision", call_id=call_id, accepted=False,
                           error=type(exc).__name__ + ": " + str(exc), seconds=time.perf_counter() - start)
                if isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                    raise
                last_error = exc
                if attempt < retries:
                    # Invalid outputs replay immediately. Transport failures back off.
                    delay = 0.0 if isinstance(exc, (InvalidOutput, json.JSONDecodeError)) else self.config.retry_delay_seconds * 2 ** attempt
                    trace.emit("retry", call_id=call_id, stage=stage, retry=attempt + 1, delay_seconds=delay)
                    if delay:
                        time.sleep(delay)
                continue
            trace.emit("api_decision", call_id=call_id, accepted=True)
            return result
        raise RetryExhausted(f"{stage}: initial request and {retries} retries failed") from last_error

    def chat(self, messages: list[dict], tools: list[dict], validate: Callable[[dict], T],
             *, trace: Trace, stage: str, retries: int | None = None) -> tuple[dict, T]:
        payload = self.chat_payload(messages, tools, stage)
        return self._request(self.config.chat_path, payload,
                             lambda r: self.parse_chat(r, tools, validate), trace, stage, retries=retries)

    def chat_payload(self, messages: list[dict], tools: list[dict], stage: str) -> dict:
        if self.config.chat_path.rstrip("/").endswith("/responses"):
            from .responses import payload as build_response
            return build_response(self.config, messages, tools, stage)
        payload: dict[str, Any] = {
            "model": self.config.chat_model, "messages": messages,
            "temperature": self.config.temperature, "max_tokens": self.config.max_tokens,
        }
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort
        if tools:
            payload.update(tools=tools, tool_choice="auto")
            if stage == "cache_llm":
                payload.update(tool_choice="required", parallel_tool_calls=False)

        return payload

    def parse_chat(self, response: dict, tools: list[dict], validate: Callable[[dict], T]) -> tuple[dict, T]:
        if self.config.chat_path.rstrip("/").endswith("/responses"):
            from .responses import message as parse_response
            output = parse_response(self.config, response, tools)
            return output, validate(output)
        if not isinstance(response, dict):
            raise InvalidOutput("Completion response must be an object")
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict) or not isinstance(choices[0].get("message"), dict):
            raise InvalidOutput("Missing completion message")
        expected = self.config.expected_chat_response_model
        if expected is not None and response.get("model") != expected:
            raise ValueError("Unexpected chat response model: " + str(response.get("model")))
        choice = choices[0]
        message = choice["message"]
        if not tools and message.get("tool_calls"):
            raise InvalidOutput("No tools were supplied for this request")
        if choice.get("finish_reason") not in ("stop", "tool_calls"):
            raise InvalidOutput("Incomplete completion: " + str(choice.get("finish_reason")))
        # Preserve reasoning history; do not send response-only metadata back.
        message = {k: v for k, v in message.items()
                   if k in ("role", "content", "reasoning_content", "tool_calls") and v is not None}
        message["role"] = "assistant"
        return message, validate(message)

    def embed(self, text: str, *, trace: Trace, stage: str) -> tuple[list[float], str]:
        """Exactly one independent question per request, including multimodal APIs."""
        if self.config.embedding_format == "multimodal":
            data: Any = [{"type": "text", "text": text}]
        elif self.config.embedding_format == "openai":
            data = [text]
        else:
            raise ValueError("Unknown embedding_format")
        payload = {"model": self.config.embedding_model, "input": data}
        if self.config.dimensions is not None:
            payload["dimensions"] = self.config.dimensions

        def parse(response: dict) -> tuple[list[float], str]:
            if not isinstance(response, dict):
                raise InvalidOutput("Embedding response must be an object")
            expected = self.config.expected_embedding_response_model
            if expected is not None and response.get("model") != expected:
                raise ValueError("Unexpected embedding response model: " + str(response.get("model")))
            data = response.get("data")
            if isinstance(data, list) and len(data) == 1:
                data = data[0]
            if not isinstance(data, dict) or not isinstance(data.get("embedding"), list):
                raise InvalidOutput("Expected one embedding vector")
            values = data["embedding"]
            if not values or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
                raise InvalidOutput("Embedding must contain finite numbers")
            if self.config.dimensions is not None and len(values) != self.config.dimensions:
                raise InvalidOutput("Embedding dimension differs from configuration")
            if not any(values):
                raise InvalidOutput("Zero embedding vector")
            return normalize(values), response.get("model", self.config.embedding_model)

        return self._request(self.config.embedding_path, payload, parse, trace, stage)


def normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(math.fsum(v * v for v in values))
    if not norm or not math.isfinite(norm):
        raise ValueError("Vector norm must be finite and nonzero")
    return [v / norm for v in values]


def json_content(message: dict) -> Any:
    content = message.get("content")
    if not isinstance(content, str):
        raise InvalidOutput("Expected JSON content")
    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        raise InvalidOutput("Expected valid JSON without markdown fences") from exc


def unique_ids(value: Any, allowed: set[str], *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
        raise InvalidOutput("Expected an array of IDs")
    if (not value and not allow_empty) or len(set(value)) != len(value) or not set(value) <= allowed:
        raise InvalidOutput("IDs must be unique, available, and nonempty")
    return value
