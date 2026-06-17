"""AWS Bedrock LLM provider implementation."""

from __future__ import annotations

import logging
import time

from app.bedrock_client import invoke_model
from app.config import get_settings
from app.llm.base import LLMProvider, LLMRequest, LLMResponse

logger = logging.getLogger(__name__)


class BedrockProvider:
    """Provider wrapper that centralizes Bedrock model invocation metrics."""

    name = "bedrock"

    def invoke(self, request: LLMRequest) -> LLMResponse:
        settings = get_settings()
        model_id = request.model_id or settings.bedrock_model_id
        started = time.monotonic()
        text = invoke_model(
            request.prompt,
            model_id=model_id,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            system=request.system,
        )
        latency_ms = round((time.monotonic() - started) * 1000)
        input_tokens = _estimate_tokens(request.prompt)
        output_tokens = _estimate_tokens(text)
        logger.info(
            "[llm] provider=bedrock model=%s latency_ms=%d input_tokens_est=%s output_tokens_est=%s",
            model_id,
            latency_ms,
            input_tokens,
            output_tokens,
        )
        return LLMResponse(
            text=text,
            model_id=model_id,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=None,
        )


def _estimate_tokens(text: str) -> int:
    """Low-cost approximation until provider token accounting is wired in."""

    return max(1, round(len(text) / 4))


def create_bedrock_provider() -> LLMProvider:
    return BedrockProvider()

