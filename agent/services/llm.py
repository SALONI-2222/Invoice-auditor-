"""Single entry point for every LLM call (LiteLLM in-process -> AWS Bedrock or a local Ollama).

Responses are cached in Redis under llm:{sha256(prompt)} so the same prompt
(same translation chunk, same question with the same context) never hits
the model twice. The model id is part of the key, so switching provider never
serves the other provider's cached answers.

Bedrock: AWS credentials are read by LiteLLM/boto3 from the environment
(AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION_NAME) at run time.
Ollama: requests go to OLLAMA_BASE_URL with a larger context window (num_ctx),
and JSON calls use Ollama's JSON mode so small local models return valid JSON.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

import litellm

from config.settings import get_settings
from services.cache import cache_get, cache_set

log = logging.getLogger(__name__)
litellm.drop_params = True  # ignore params a given model does not support
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    pass


def cache_key(model: str, messages: list[dict], temperature: float) -> str:
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature}, sort_keys=True, ensure_ascii=False
    )
    return "llm:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def provider_kwargs(model: str, *, json_mode: bool = False) -> dict[str, Any]:
    """Extra LiteLLM arguments for the provider behind `model` (nothing extra for Bedrock)."""
    if not model.startswith(("ollama_chat/", "ollama/")):
        return {}
    settings = get_settings()
    kwargs: dict[str, Any] = {
        "api_base": settings.ollama_base_url,
        "num_ctx": settings.ollama_num_ctx,          # sent as options.num_ctx
        "keep_alive": settings.ollama_keep_alive,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}  # Ollama format="json"
    return kwargs


def complete(
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 2000,
    use_cache: bool = True,
    json_mode: bool = False,
) -> str:
    settings = get_settings()
    key = cache_key(model, messages, temperature)
    if use_cache:
        cached = cache_get(key)
        if cached is not None:
            log.debug("LLM cache hit %s", key[:16])
            return cached
    try:
        response = litellm.completion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=settings.llm_timeout_seconds,
            num_retries=2,
            **provider_kwargs(model, json_mode=json_mode),
        )
    except Exception as exc:  # LiteLLM raises many provider-specific types
        raise LLMError(f"{model} call failed: {exc}") from exc
    # Reasoning models (e.g. qwen3, deepseek-r1) may put <think>...</think> before the answer.
    text = THINK_BLOCK.sub("", response.choices[0].message.content or "").strip()
    if use_cache and text:
        cache_set(key, text, settings.llm_cache_ttl_seconds)
    return text


def complete_json(model: str, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
    """Call the model and parse a JSON object out of its reply (tolerates ```json fences and chatter)."""
    text = complete(model, messages, json_mode=True, **kwargs)
    parsed = extract_json(text)
    if parsed is None:
        raise LLMError(f"{model} did not return valid JSON: {text[:200]!r}")
    return parsed


def extract_json(text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        value = json.loads(cleaned, strict=False)  # strict=False: allow raw newlines inside strings
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(cleaned[start : end + 1], strict=False)
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None
    return None
