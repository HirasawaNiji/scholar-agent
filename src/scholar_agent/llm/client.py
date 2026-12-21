"""Async LLM client over any OpenAI-compatible endpoint.

Design notes (interview-worthy bits):
- Empty-response interception: some providers return 200 with empty choices,
  a ``None`` content, or an empty string under rate limiting / safety
  filtering (and reasoning models may spend the whole token budget on
  reasoning). We treat those as retryable failures instead of silently
  propagating garbage downstream.
- Exponential-ish backoff with a fixed base delay.
- ``asyncio.Semaphore`` bounds concurrent requests so Map-style fan-outs do
  not hammer the provider (and trip 429s).
- ``chat_message`` returns the raw assistant message so ReAct loops can read
  ``tool_calls``; ``chat`` is the plain-text convenience used by pipelines.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from openai import AsyncOpenAI

from ..config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMNotConfiguredError(RuntimeError):
    """Raised when LLM_API_KEY is missing or blank."""


class LLMClient:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        if not self.settings.llm_api_key.strip():
            raise LLMNotConfiguredError(
                "LLM_API_KEY is not configured. Copy .env.example to .env and set LLM_API_KEY."
            )
        self._client = AsyncOpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
        )
        self._semaphore = asyncio.Semaphore(self.settings.llm_max_concurrency)
        self.calls_made = 0

    # ------------------------------------------------------------------
    def _exceeded_budget(self) -> bool:
        return self.calls_made >= self.settings.agent_budget_max_calls

    def reset_budget(self) -> None:
        """Restart the per-task call counter.

        The budget guards one logical task (an agent session or pipeline
        run) against infinite loops; batch jobs that reuse a single
        client across many tasks must reset it between tasks.
        """
        self.calls_made = 0

    async def chat_message(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
    ):
        """Call the LLM and return the assistant message (may carry tool_calls)."""
        s = self.settings
        last_error: Exception | None = None

        for attempt in range(1, s.llm_max_retries + 1):
            if self._exceeded_budget():
                raise RuntimeError(
                    f"LLM budget exhausted ({self.calls_made}/{s.agent_budget_max_calls} calls). "
                    "Raise AGENT_BUDGET_MAX_CALLS if this task legitimately needs more."
                )
            try:
                async with self._semaphore:
                    response = await self._client.chat.completions.create(
                        model=s.llm_model,
                        messages=messages,
                        temperature=s.llm_temperature if temperature is None else temperature,
                        max_tokens=s.llm_max_tokens if max_tokens is None else max_tokens,
                        tools=tools,
                        **self._extra_body(),
                    )
                self.calls_made += 1

                if not getattr(response, "choices", None):
                    logger.warning("attempt %d: empty choices (rate limit?)", attempt)
                else:
                    message = response.choices[0].message
                    has_tool_calls = bool(getattr(message, "tool_calls", None))
                    if not message.content and not has_tool_calls:
                        logger.warning("attempt %d: empty content without tool calls", attempt)
                    else:
                        return message
            except Exception as exc:  # noqa: BLE001 - network/API layer errors
                last_error = exc
                logger.warning("attempt %d failed: %s", attempt, exc)

            await asyncio.sleep(s.llm_retry_delay * attempt)

        raise RuntimeError(
            f"LLM request failed after {s.llm_max_retries} attempts: {last_error}"
        )

    def _extra_body(self) -> dict[str, Any]:
        """Provider-specific extras.

        Reasoning models (e.g. deepseek-v4) otherwise burn the whole token
        budget on reasoning and return empty content for drafting prompts.
        Ignored by endpoints that do not know the field.
        """
        if self.settings.llm_disable_thinking:
            return {"extra_body": {"thinking": {"type": "disabled"}}}
        return {}

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Plain-text completion used by the drafting pipelines."""
        message = await self.chat_message(messages, temperature=temperature, max_tokens=max_tokens)
        return message.content or ""


_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


def reset_llm_client() -> None:
    """Mostly for tests."""
    global _client
    _client = None


__all__ = ["LLMClient", "LLMNotConfiguredError", "get_llm_client", "reset_llm_client"]
