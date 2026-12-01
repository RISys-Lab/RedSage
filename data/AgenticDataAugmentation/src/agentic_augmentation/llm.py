"""Async OpenAI-compatible teacher LLM client with deterministic error classification."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_CONTEXT_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "reduce the length",
    "too many tokens",
)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by AsyncLLMClient.complete()."""

    content: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class LLMError(Exception):
    """Base error for LLM client failures."""

    def __init__(self, message: str, http_status: int | None = None) -> None:
        super().__init__(message)
        self.http_status = http_status


class RetryableTransportError(LLMError):
    """Exhausted transient HTTP/network failure (408/429/5xx/timeout/connection)."""


class ContextOverflowError(LLMError):
    """HTTP 400 context-window overflow reported by the teacher endpoint."""


class NonRetryableLLMError(LLMError):
    """Non-retryable client or policy error (401/403/404/policy 400)."""


class EmptyResponseError(LLMError):
    """Response had empty choices or None message content (treated as semantic retry)."""


def resolve_api_key(base_url: str, api_key: str | None = None) -> str:
    """Resolve OpenAI API key, allowing 'EMPTY' only for loopback local endpoints."""
    if api_key is not None and api_key.strip():
        return api_key.strip()

    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key

    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if host in _LOCAL_HOSTS:
        return "EMPTY"

    raise ValueError(
        f"API key is required for non-local endpoint '{base_url}'. "
        "Pass --api-key or set OPENAI_API_KEY."
    )


def _is_context_overflow_error(exc: APIStatusError) -> bool:
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if body is not None:
        parts.append(str(body))
    combined = " ".join(parts).lower()
    return any(marker in combined for marker in _CONTEXT_OVERFLOW_MARKERS)


class AsyncLLMClient:
    """Async context-managed wrapper around openai.AsyncOpenAI."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 240.0,
        transport_retries: int = 3,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.resolved_api_key = resolve_api_key(base_url, api_key) if client is None else (api_key or "EMPTY")
        self._client = (
            client
            if client is not None
            else AsyncOpenAI(
                base_url=base_url,
                api_key=self.resolved_api_key,
                timeout=timeout,
                max_retries=transport_retries,
            )
        )

    async def __aenter__(self) -> AsyncLLMClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def close(self) -> None:
        await self._client.close()

    async def preflight_check(self) -> None:
        """Verify endpoint connectivity and advertised model availability via GET /models."""
        try:
            models_page = await self._client.models.list()
        except (APITimeoutError, APIConnectionError) as exc:
            raise RetryableTransportError(f"Preflight connection failed: {exc}") from exc
        except APIStatusError as exc:
            if exc.status_code in {401, 403, 404}:
                raise NonRetryableLLMError(
                    f"Preflight failed with HTTP {exc.status_code}: {exc}",
                    http_status=exc.status_code,
                ) from exc
            if exc.status_code in {408, 429} or exc.status_code >= 500:
                raise RetryableTransportError(
                    f"Preflight transient HTTP {exc.status_code}: {exc}",
                    http_status=exc.status_code,
                ) from exc
            raise NonRetryableLLMError(
                f"Preflight failed with HTTP {exc.status_code}: {exc}",
                http_status=exc.status_code,
            ) from exc

        data = getattr(models_page, "data", None) or []
        available_ids = [getattr(item, "id", "") for item in data if getattr(item, "id", None)]
        if available_ids and self.model not in available_ids:
            logger.warning(
                "Configured model '%s' was not found in /models list (%s). "
                "Proceeding because some OpenAI-compatible gateways alias model names.",
                self.model,
                ", ".join(available_ids[:10]),
            )

    async def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        temperature: float,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        """Execute a chat completion request and classify errors deterministically."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if extra_body is not None:
            kwargs["extra_body"] = dict(extra_body)

        started = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(**kwargs)
        except (APITimeoutError, APIConnectionError) as exc:
            raise RetryableTransportError(f"Transport error: {exc}") from exc
        except APIStatusError as exc:
            status = exc.status_code
            if status == 400:
                if _is_context_overflow_error(exc):
                    raise ContextOverflowError(
                        f"Context window exceeded (HTTP 400): {exc}. "
                        "Pass --tokenizer <hf-model-id> or lower --max-chunk-tokens.",
                        http_status=400,
                    ) from exc
                raise NonRetryableLLMError(
                    f"HTTP 400 client/policy error: {exc}",
                    http_status=400,
                ) from exc
            if status in {401, 403, 404}:
                raise NonRetryableLLMError(
                    f"HTTP {status} client error: {exc}",
                    http_status=status,
                ) from exc
            if status in {408, 409, 429} or status >= 500:
                raise RetryableTransportError(
                    f"HTTP {status} transient error: {exc}",
                    http_status=status,
                ) from exc
            raise NonRetryableLLMError(
                f"HTTP {status} client error: {exc}",
                http_status=status,
            ) from exc

        latency_ms = (time.perf_counter() - started) * 1000.0
        choices = getattr(response, "choices", None)
        if not choices:
            raise EmptyResponseError("LLM response contained no choices.")

        finish_reason = getattr(choices[0], "finish_reason", None)
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None) if message is not None else None
        if content is None:
            if finish_reason in {"content_filter", "length"}:
                content = ""
            else:
                raise EmptyResponseError("LLM response message content is None.")

        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
        completion_tokens = (
            int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
        )

        return LLMResponse(
            content=content,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )
