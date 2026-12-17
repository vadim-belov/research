from __future__ import annotations

import json
import logging
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from mumbo.config import REASONING_EFFORT, REQUEST_TIMEOUT_S, SEED, openrouter_headers

logger = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterError(RuntimeError):
    """Transient transport/provider error worth HTTP-level retry."""


class EmptyContentError(RuntimeError):
    """Model returned no visible content (often reasoning ate max_tokens)."""


class OpenRouterClient:
    def __init__(self) -> None:
        self._headers = openrouter_headers()

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, OpenRouterError)),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int = 4096,
        seed: int | None = SEED,
        json_object: bool = False,
        reasoning_effort: str | None = REASONING_EFFORT,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if json_object:
            payload["response_format"] = {"type": "json_object"}
        if reasoning_effort is not None:
            # Caps thinking so reasoning models don't spend the whole max_tokens budget
            # before emitting visible content (empty content + finish_reason=length).
            payload["reasoning"] = {"effort": reasoning_effort}

        logger.info(
            "OpenRouter request model=%s temp=%s max_tokens=%s reasoning=%s",
            model,
            temperature,
            max_tokens,
            reasoning_effort,
        )
        with httpx.Client(timeout=REQUEST_TIMEOUT_S) as client:
            response = client.post(OPENROUTER_URL, headers=self._headers, json=payload)

        if response.status_code >= 500:
            raise OpenRouterError(f"Server error {response.status_code}: {response.text[:500]}")
        if response.status_code >= 400:
            if response.status_code == 429:
                raise OpenRouterError(f"Rate limited: {response.text[:500]}")
            raise RuntimeError(f"OpenRouter HTTP {response.status_code}: {response.text[:1000]}")

        data = response.json()
        try:
            choice = data["choices"][0]
            message = choice["message"]
            content = message.get("content")
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            raise OpenRouterError(f"Unexpected response shape keys") from exc

        if isinstance(content, str) and content.strip():
            return content

        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        raise EmptyContentError(
            "Empty content from {model} "
            "(finish_reason={finish_reason}, completion_tokens={completion_tokens}, "
            "reasoning_tokens={reasoning_tokens})".format(
                model=model,
                finish_reason=finish_reason,
                completion_tokens=usage.get("completion_tokens"),
                reasoning_tokens=details.get("reasoning_tokens"),
            )
        )

    def chat_json(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int = 4096,
        seed: int | None = SEED,
        reasoning_effort: str | None = REASONING_EFFORT,
    ) -> dict[str, Any]:
        raw = self.chat(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            json_object=True,
            reasoning_effort=reasoning_effort,
        )
        return parse_json_content(raw)


def parse_json_content(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object, got {type(value).__name__}")
    return value
