import base64
import json
import logging
import threading
from collections.abc import Callable, Iterator
from typing import Protocol, TypedDict

import httpx

logger = logging.getLogger(__name__)

# How often the cancellable-completion watcher polls should_stop while the read
# blocks (§8.1). Small so a preempt aborts an in-flight caption within a tick.
_CANCEL_POLL_S = 0.25


class ChatMessage(TypedDict):
    role: str
    content: object


class InferenceCancelled(RuntimeError):
    """A streamed completion was stopped early because its `should_stop` callback
    fired — the caption force-preempt (§8.1). Closing the stream disconnects the
    backend, which stops generating; the caller turns this into a `Preempted`."""


def encode_image(data: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


class InferenceClient(Protocol):
    def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        json_schema: dict | None = None,
        timeout: float = 120.0,
        max_tokens: int | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> str: ...

    def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        timeout: float = 120.0,
    ) -> Iterator[str]: ...

    def embed(
        self, model: str, texts: list[str], *, timeout: float = 60.0
    ) -> list[list[float]]: ...

    def warm(self, model: str, *, timeout: float = 120.0) -> None: ...

    def evict(self, model: str, *, timeout: float = 30.0) -> None: ...


class OpenAICompatClient:
    """Talks to anything speaking the OpenAI chat-completions API.

    That covers llama.cpp `llama-server` (mac, jetson) and vLLM (cloud), so
    swapping the inference backend is a base_url change, not a code change.
    `warm`/`evict`/`loaded_models` use Ollama-native endpoints and are no-ops
    against llama-server (nothing calls them on the llama-server path).
    """

    def __init__(
        self,
        base_url: str,
        api_key: str = "unused",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        json_schema: dict | None = None,
        timeout: float = 120.0,
        temperature: float | None = None,
        max_tokens: int | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> str:
        payload: dict = {"model": model, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        # A hard decode cap. A grammar-constrained call that never closes its JSON
        # object runs to the context limit and comes back EMPTY (measured on the
        # jetson: 1606 tokens, `truncated = 1`, 56 s, no output) — the cap turns that
        # runaway into a cheap miss the caller can degrade from.
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": json_schema, "strict": True},
            }
        if should_stop is None:
            payload["stream"] = False
            response = self._client.post("/chat/completions", json=payload, timeout=timeout)
            response.raise_for_status()
            body = response.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                # The text still goes back — some callers can use a cut answer — but a cut
                # JSON answer otherwise surfaces only as a parse error far from here.
                usage = body.get("usage") or {}
                logger.warning(
                    "the answer of %s was cut at the token limit: %s prompt tokens, %s "
                    "answer tokens (max_tokens %s)",
                    model, usage.get("prompt_tokens"), usage.get("completion_tokens"),
                    max_tokens,
                )
            return choice["message"]["content"]
        # Cancellable path (§8.1): stream so the call can be abandoned. `iter_lines()`
        # BLOCKS while the backend prefills — a 7B VLM captioning a full image can
        # take tens of seconds before its first token — so polling `should_stop`
        # only between lines would miss a preempt for that whole wait. A watcher
        # thread polls `should_stop` and CLOSES the response the moment preempt
        # fires; closing unblocks the read (disconnecting the backend, which stops
        # generating), and we raise InferenceCancelled.
        payload["stream"] = True
        parts: list[str] = []
        cancelled = threading.Event()
        watcher_done = threading.Event()
        with self._client.stream(
            "POST", "/chat/completions", json=payload, timeout=timeout
        ) as response:
            response.raise_for_status()

            def _watch() -> None:
                while not watcher_done.wait(_CANCEL_POLL_S):
                    if should_stop():
                        cancelled.set()
                        response.close()  # unblock a read stuck in prefill
                        return

            watcher = threading.Thread(target=_watch, daemon=True)
            watcher.start()
            try:
                for line in response.iter_lines():
                    if should_stop():
                        cancelled.set()
                        break
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                    if delta:
                        parts.append(delta)
            except (httpx.StreamClosed, httpx.ReadError, httpx.RemoteProtocolError):
                # The watcher closed the stream out from under the read — expected on
                # preempt; any other read error (real network fault) is re-raised.
                if not cancelled.is_set():
                    raise
            finally:
                watcher_done.set()
                watcher.join(timeout=1.0)
        if cancelled.is_set():
            raise InferenceCancelled(model)
        return "".join(parts)

    def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        timeout: float = 120.0,
        temperature: float | None = None,
    ) -> Iterator[str]:
        payload: dict = {"model": model, "messages": messages, "stream": True}
        if temperature is not None:
            payload["temperature"] = temperature
        with self._client.stream(
            "POST", "/chat/completions", json=payload, timeout=timeout
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta

    def embed(
        self, model: str, texts: list[str], *, timeout: float = 60.0
    ) -> list[list[float]]:
        """Text embeddings via the OpenAI-compatible `/embeddings` endpoint.

        Ollama and vLLM both expose it, so any loaded model can embed — we reuse
        the planner model that already stays resident, no extra model to pull.
        """
        response = self._client.post(
            "/embeddings", json={"model": model, "input": texts}, timeout=timeout
        )
        response.raise_for_status()
        return [item["embedding"] for item in response.json()["data"]]

    def _native_url(self, path: str) -> str:
        """Ollama's native endpoints (e.g. /api/generate) live one level above
        the OpenAI-compat /v1 base — strip it to get the host root.

        httpx normalizes a base_url that has a path to a trailing slash
        ("http://host:11434/v1/"), so strip it before checking the /v1 suffix.
        """
        base = str(self._client.base_url).rstrip("/")
        root = base.removesuffix("/v1")
        return root + path

    def warm(self, model: str, *, timeout: float = 120.0) -> None:
        # An empty prompt loads the model without generating tokens.
        self._client.post(
            self._native_url("/api/generate"),
            json={"model": model, "prompt": "", "stream": False},
            timeout=timeout,
        ).raise_for_status()

    def evict(self, model: str, *, timeout: float = 30.0) -> None:
        # keep_alive: 0 unloads the model immediately (Ollama-native semantics).
        self._client.post(
            self._native_url("/api/generate"),
            json={"model": model, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=timeout,
        ).raise_for_status()

    def context_window(self, *, timeout: float = 2.0) -> int | None:
        """How many tokens the SERVER will actually accept, from llama.cpp's `/props`.

        A prompt over this is not truncated — llama-server rejects the whole call
        ("request (6306 tokens) exceeds the available context size (4096 tokens)"),
        which reaches the caller as a failed generation with no hint of why. Callers
        that build big prompts (the story pass, §11.1) budget against this number, so
        it has to come from the RUNNING server rather than from config: the two
        disagree exactly when it matters, which is when the server was started before
        the setting changed.

        None when the backend does not speak `/props` (vLLM) or is unreachable — the
        caller falls back to its configured context.
        """
        try:
            resp = self._client.get(self._native_url("/props"), timeout=timeout)
            resp.raise_for_status()
            value = resp.json().get("default_generation_settings", {}).get("n_ctx")
            return int(value) if value else None
        except Exception:  # noqa: BLE001 - best-effort probe; the caller has a fallback
            return None

    def count_tokens(self, text: str, *, timeout: float = 5.0) -> int | None:
        """How many tokens `text` is, from llama.cpp's `/tokenize` — the server's own
        tokenizer, which a character estimate cannot match for emoji or capitals (§5.1).

        None when the backend does not speak `/tokenize` (vLLM) or is unreachable — the
        caller falls back to its estimate.
        """
        try:
            resp = self._client.post(
                self._native_url("/tokenize"), json={"content": text}, timeout=timeout
            )
            resp.raise_for_status()
            return len(resp.json()["tokens"])
        except Exception:  # noqa: BLE001 - best-effort count; the caller has a fallback
            return None

    def loaded_models(self, *, timeout: float = 2.0) -> list[str]:
        """The text models Ollama currently holds resident (native `/api/ps`).

        On mac/cloud the planner/chat model runs IN Ollama, not in-process, so the
        service's residency manager can't see it — this is how the resource bar
        (§13) shows it alongside SigLIP. Best-effort: `[]` if the backend doesn't
        speak `/api/ps` (e.g. vLLM) or is unreachable, so the bar never breaks.
        """
        try:
            resp = self._client.get(self._native_url("/api/ps"), timeout=timeout)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]
        except Exception:  # noqa: BLE001 - the bar is best-effort; omit Ollama models if unreadable
            return []
