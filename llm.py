"""Minimal typed adapter for Gemini and OpenAI."""
import json
import os
import time
from typing import TypeVar

import httpx
from pydantic import BaseModel

from config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_OPENAI_MODEL,
    GEMINI_API_ROOT,
    LLM_MAX_TOKENS,
    LLM_RETRIES,
    LLM_TEMPERATURE,
    LLM_TIMEOUT,
    OPENAI_URL,
)

ModelT = TypeVar("ModelT", bound=BaseModel)
RETRYABLE = {429, 500, 502, 503, 504}


class ProviderError(RuntimeError):
    pass


def _post(url: str, **kwargs) -> httpx.Response:
    for attempt in range(LLM_RETRIES):
        try:
            response = httpx.post(url, **kwargs)
        except (httpx.ConnectError, httpx.ReadTimeout) as exc:
            if attempt == LLM_RETRIES - 1:
                raise ProviderError("The model provider could not be reached.") from exc
            time.sleep(2 ** attempt)
            continue
        if response.status_code not in RETRYABLE or attempt == LLM_RETRIES - 1:
            return response
        time.sleep(2 ** attempt)
    raise ProviderError("The model provider did not respond.")


def complete(system: str, payload: dict, schema: type[ModelT]) -> ModelT:
    """Request JSON from the selected provider and validate it before use."""
    provider = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).casefold()
    json_schema = schema.model_json_schema()
    user = json.dumps(payload, ensure_ascii=False)
    system = f"{system}\nReturn only JSON matching this schema:\n{json.dumps(json_schema)}"

    try:
        if provider == "gemini":
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                raise ProviderError("Set GEMINI_API_KEY in .env.")
            model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
            response = _post(
                f"{GEMINI_API_ROOT}/{model}:generateContent",
                headers={"x-goog-api-key": key},
                timeout=LLM_TIMEOUT,
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": {
                        "temperature": LLM_TEMPERATURE,
                        "maxOutputTokens": LLM_MAX_TOKENS,
                        "responseMimeType": "application/json",
                        "responseJsonSchema": json_schema,
                    },
                },
            )
            response.raise_for_status()
            parts = response.json()["candidates"][0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts)
        elif provider == "openai":
            key = os.getenv("OPENAI_API_KEY")
            if not key:
                raise ProviderError("Set OPENAI_API_KEY in .env.")
            response = _post(
                OPENAI_URL,
                headers={"Authorization": f"Bearer {key}"},
                timeout=LLM_TIMEOUT,
                json={
                    "model": os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
                    "temperature": LLM_TEMPERATURE,
                    "max_tokens": LLM_MAX_TOKENS,
                    "response_format": {"type": "json_schema", "json_schema": {
                        "name": schema.__name__.lower(), "strict": True, "schema": json_schema,
                    }},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
            )
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"]
        else:
            raise ProviderError("LLM_PROVIDER must be gemini or openai.")
        return schema.model_validate_json(text.strip().removeprefix("```json").removesuffix("```").strip())
    except ProviderError:
        raise
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (401, 403):
            message = "Check the API key and model access."
        elif status == 429:
            message = "The quota or rate limit was reached."
        elif status == 503:
            message = "The selected model is temporarily unavailable after retries."
        else:
            message = "Check the provider configuration and service status."
        raise ProviderError(f"The {provider} request failed with HTTP {status}. {message}") from None
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ProviderError("The model returned an invalid structured response.") from exc
