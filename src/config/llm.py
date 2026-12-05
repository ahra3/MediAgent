"""Unified LLM factory and structured-output helper across providers.

Supports:
- Google Gemini (`llm_provider="google"`) via ChatGoogleGenerativeAI
- Any OpenAI-compatible server (`llm_provider="openai_compat"`), such as vLLM
  on Kaggle (`http://localhost:8000/v1`), Ollama, or Modal.
"""

from __future__ import annotations

import json
import re
from typing import TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from src.config.settings import settings

T = TypeVar("T", bound=BaseModel)


def build_chat_llm(temperature: float) -> BaseChatModel:
    """Instantiate the configured chat LLM (Google Gemini or OpenAI-compatible)."""
    provider = settings.llm_provider.lower().strip()
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            temperature=temperature,
            google_api_key=settings.google_api_key,
        )
    if provider == "openai_compat":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key or "not-needed",
            temperature=temperature,
            max_tokens=settings.llm_max_tokens,
        )
    raise ValueError(f"Unsupported llm_provider: {settings.llm_provider!r}")


def _resolve_structured_method() -> str:
    method = settings.structured_output_method.lower().strip()
    if method == "auto":
        return "json_schema" if settings.llm_provider.lower().strip() == "google" else "prompt_json"
    return method


def extract_json_object(raw_text: str) -> dict:
    """Extract and parse a JSON object from raw LLM text (handling code fences & prose)."""
    text = raw_text.strip()

    # Strip <think>...</think> reasoning blocks if a reasoning model emits them
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Try fenced ```json ... ``` or ``` ... ``` block first
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        return json.loads(fence_match.group(1))

    # Direct JSON parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Outermost {...} slice fallback
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise ValueError("No valid JSON object found in model response.")


def _invoke_once(
    llm: BaseChatModel,
    schema_cls: type[T],
    messages: list[BaseMessage],
    method: str,
) -> T:
    if method == "json_schema":
        structured_llm = llm.with_structured_output(schema_cls, method="json_schema")
        return structured_llm.invoke(messages)

    # prompt_json mode: append strict JSON schema instruction without constrained decoding
    # so Attempt-1 JSON validity and Pydantic retry recovery are genuinely measured.
    schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
    augmented = list(messages)
    if augmented and isinstance(augmented[0], SystemMessage):
        augmented[0] = SystemMessage(
            content=(
                f"{augmented[0].content}\n\n"
                f"STRICT JSON SCHEMA (return ONLY a single valid JSON object matching this schema, no markdown or commentary):\n"
                f"{schema_json}"
            )
        )
    else:
        augmented.append(
            HumanMessage(
                content=(
                    f"Return ONLY a single valid JSON object matching this schema:\n{schema_json}"
                )
            )
        )

    response = llm.invoke(augmented)
    content = response.content if isinstance(response.content, str) else str(response.content)
    parsed = extract_json_object(content)
    return schema_cls.model_validate(parsed)


def invoke_structured_with_retry(
    llm: BaseChatModel,
    schema_cls: type[T],
    messages: list[BaseMessage],
    retry_instruction: str,
) -> tuple[T | None, int, bool, str | None, str | None]:
    """Run structured extraction with 1 error-feedback retry.

    Returns:
        (result, attempts_used, attempt1_valid, first_error, final_error)
    """
    method = _resolve_structured_method()
    try:
        result = _invoke_once(llm, schema_cls, messages, method)
        return result, 1, True, None, None
    except Exception as exc1:
        first_error = str(exc1)

    retry_messages = list(messages) + [
        HumanMessage(
            content=(
                f"Your previous response could not be parsed. Error: {first_error}\n"
                f"{retry_instruction}"
            )
        )
    ]
    try:
        result = _invoke_once(llm, schema_cls, retry_messages, method)
        return result, 2, False, first_error, None
    except Exception as exc2:
        return None, 2, False, first_error, str(exc2)
