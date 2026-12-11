"""Configurable LLM factory with structured output retry/correction."""

from __future__ import annotations

from typing import Any, TypeVar
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from scout.config import Settings, get_settings
from scout.logging_utils import get_logger

T = TypeVar("T", bound=BaseModel)
logger = get_logger(__name__)


class LLMConfigError(RuntimeError):
    """Raised when no valid LLM provider credentials are configured."""


def get_llm(settings: Settings | None = None, temperature: float = 0.1) -> BaseChatModel:
    """Instantiate the configured LangChain chat model (Gemini preferred, OpenAI fallback)."""
    cfg = settings or get_settings()

    if cfg.llm_provider == "gemini" and cfg.google_api_key and "your_google" not in cfg.google_api_key.lower():
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=cfg.gemini_model,
            google_api_key=cfg.google_api_key,
            temperature=temperature,
        )

    if cfg.openai_api_key:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=cfg.openai_model,
            api_key=cfg.openai_api_key,
            temperature=temperature,
        )

    if cfg.google_api_key and "your_google" not in cfg.google_api_key.lower():
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=cfg.gemini_model,
            google_api_key=cfg.google_api_key,
            temperature=temperature,
        )

    raise LLMConfigError(
        "No valid LLM credentials found. Set GOOGLE_API_KEY (for Gemini) or OPENAI_API_KEY in .env."
    )


def invoke_structured_with_retry(
    llm: BaseChatModel,
    schema_cls: type[T],
    messages: list[BaseMessage],
    max_retries: int = 2,
) -> T:
    """Invoke LLM with Pydantic structured output and limited correction retries on malformed output."""
    structured_llm = llm.with_structured_output(schema_cls)
    last_error: Exception | None = None
    attempt_messages = list(messages)

    for attempt in range(max_retries + 1):
        try:
            result = structured_llm.invoke(attempt_messages)
            if isinstance(result, schema_cls):
                return result
            if isinstance(result, dict):
                return schema_cls.model_validate(result)
            raise ValueError(f"Unexpected structured output type: {type(result)}")
        except (ValidationError, ValueError, TypeError) as exc:
            last_error = exc
            logger.warning(
                "Structured output validation failed; retrying",
                extra={"extra_fields": {"attempt": attempt + 1, "error": str(exc)}},
            )
            attempt_messages.append(
                HumanMessage(
                    content=(
                        f"Your previous output failed Pydantic validation with error: {exc}. "
                        f"Please return a valid object matching {schema_cls.__name__} strictly."
                    )
                )
            )
        except Exception as exc:
            last_error = exc
            logger.warning(
                "LLM invocation error",
                extra={"extra_fields": {"attempt": attempt + 1, "error": str(exc)}},
            )
            if attempt >= max_retries:
                break

    raise RuntimeError(f"Structured output failed after {max_retries + 1} attempts: {last_error}")

