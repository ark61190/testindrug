"""Factory for configured LLM providers."""

from __future__ import annotations

from functools import lru_cache

from app.config import get_settings
from app.llm.base import LLMProvider
from app.llm.bedrock import create_bedrock_provider


@lru_cache(maxsize=8)
def get_llm_provider(provider_name: str | None = None) -> LLMProvider:
    settings = get_settings()
    provider = (provider_name or settings.llm_provider).lower()
    if provider == "bedrock":
        return create_bedrock_provider()
    raise ValueError(f"Unsupported LLM provider: {provider}")

