"""
DSPy Bedrock adapter.

DSPy's built-in LM registry does not yet ship a first-class boto3 adapter,
so we create a minimal LM subclass that routes every DSPy call to our
`invoke_model` helper.  This keeps DSPy's Predict / ChainOfThought
machinery fully intact while talking to Bedrock exclusively via boto3.
"""

from __future__ import annotations

import logging
from typing import Any

import dspy

from app.config import get_settings
from app.llm.base import LLMRequest
from app.llm.factory import get_llm_provider

logger = logging.getLogger(__name__)

DSPyMessages = list[dict[str, Any]]


class BedrockLM(dspy.LM):
    """
    DSPy LM implementation backed by AWS Bedrock via boto3.

    Compatible with DSPy 2.x which calls forward() with a messages list.

    Usage:
        lm = BedrockLM()
        dspy.configure(lm=lm)
    """

    def __init__(
        self,
        model_id: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> None:
        settings = get_settings()
        self.model_id = model_id or settings.bedrock_model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        # DSPy LM base requires a model string
        super().__init__(model=f"bedrock/{self.model_id}")

    # DSPy 2.x calls forward(); older versions call __call__() — support both
    def forward(  # type: ignore[override]
        self,
        prompt: str | None = None,
        messages: DSPyMessages | None = None,
        **kwargs: Any,
    ) -> list[dict[str, str]]:
        """
        DSPy 2.x entry point.  Receives either:
          - messages: list of {"role": ..., "content": ...} dicts  (chat format)
          - prompt:   plain string                                   (legacy)

        Returns a list of completion dicts: [{"text": "...", "finish_reason": "stop"}]
        """
        system_text, user_text = self._extract_system_and_user(messages, prompt)

        logger.debug(
            "BedrockLM.forward: model=%s user_len=%d",
            self.model_id,
            len(user_text),
        )

        try:
            response = get_llm_provider("bedrock").invoke(
                LLMRequest(
                    prompt=user_text,
                    model_id=self.model_id,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system_text or None,
                )
            )
            text = response.text
        except Exception:
            logger.exception("BedrockLM.forward failed")
            raise

        # DSPy 2.x expects a list of completion objects
        return [{"text": text, "finish_reason": "stop"}]

    def __call__(  # type: ignore[override]
        self,
        prompt: str | None = None,
        messages: DSPyMessages | None = None,
        **kwargs: Any,
    ) -> list[dict[str, str]]:
        """Fallback for DSPy versions that call __call__ directly."""
        return self.forward(prompt=prompt, messages=messages, **kwargs)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_system_and_user(
        messages: DSPyMessages | None,
        prompt: str | None,
    ) -> tuple[str, str]:
        """
        Split a messages list into (system_text, user_text).
        Falls back to prompt string if no messages provided.
        """
        if not messages:
            return "", prompt or ""

        system_parts: list[str] = []
        user_parts: list[str] = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            text = _message_content_text(content)

            if role == "system":
                system_parts.append(text)
            else:
                user_parts.append(f"{role.upper()}: {text}")

        return "\n".join(system_parts), "\n\n".join(user_parts)


def _message_content_text(content: Any) -> str:
    """Return text from DSPy/OpenAI-style message content."""
    if not isinstance(content, list):
        return str(content)

    return " ".join(
        part.get("text", "") if isinstance(part, dict) else str(part)
        for part in content
    )


def configure_dspy() -> BedrockLM:
    """Instantiate and globally configure DSPy to use Bedrock."""
    lm = BedrockLM()
    dspy.configure(lm=lm)
    logger.info("DSPy configured with BedrockLM (model=%s)", lm.model_id)
    return lm
