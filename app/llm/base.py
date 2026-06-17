"""Common LLM provider contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMRequest:
    prompt: str
    model_id: str | None = None
    max_tokens: int = 4096
    temperature: float = 0.0
    system: str | None = None
    stream: bool = False


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model_id: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None


class LLMProvider(Protocol):
    name: str

    def invoke(self, request: LLMRequest) -> LLMResponse:
        ...

