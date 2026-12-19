"""Groq backend with a small retry loop for temporary API problems."""

from __future__ import annotations

import logging
import os
import random
import time

from satyameter.llm.base import LLMClient

logger = logging.getLogger(__name__)


class GroqClient(LLMClient):
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        reasoning_effort: str | None = "low",
        max_retries: int = 4,
        timeout_s: float = 60.0,
    ):
        import groq

        api_key = api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to .env or Streamlit secrets.")
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1.")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be greater than zero.")

        self._groq = groq
        # The retry loop below is the one place that handles retries, so SDK
        # retries are turned off to avoid waiting twice for the same failure.
        self._client = groq.Groq(api_key=api_key, timeout=timeout_s, max_retries=0)
        self.model = model
        self.name = f"groq:{model}"
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries

    def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
        }
        if self.reasoning_effort and self.model.startswith("openai/gpt-oss"):
            kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}

        retryable_errors = (
            self._groq.RateLimitError,
            self._groq.APIConnectionError,
        )
        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = self._client.chat.completions.create(**kwargs)
                choice = response.choices[0]
                if choice.finish_reason == "length":
                    logger.warning("Groq reply reached the token limit; some text may be missing.")
                return (choice.message.content or "").strip()
            except retryable_errors as exc:
                last_error = exc
                if attempt + 1 >= self.max_retries:
                    break
                wait = min(2 ** attempt, 24) + random.uniform(0.0, 1.0)
                logger.warning(
                    "Groq request failed with %s. Retrying in %.1f seconds (%s/%s).",
                    type(exc).__name__, wait, attempt + 1, self.max_retries - 1,
                )
                time.sleep(wait)

        raise RuntimeError(
            "Groq could not complete the request after several attempts. "
            "Check the connection and your Groq rate limits or account usage."
        ) from last_error
