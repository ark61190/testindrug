"""AWS Bedrock provider and DSPy adapter."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import boto3
import dspy
from botocore.config import Config

from app.config import get_settings
from app.llm.base import LLMProvider, LLMRequest, LLMResponse

logger = logging.getLogger(__name__)

DSPyMessages = list[dict[str, Any]]

_CORP_CERT = os.getenv(
    "AWS_CA_BUNDLE",
    str(os.path.join(os.path.dirname(__file__), "..", "..", "bedrock.pem")),
)
if os.path.exists(_CORP_CERT):
    os.environ.setdefault("AWS_CA_BUNDLE", _CORP_CERT)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _CORP_CERT)
    os.environ.setdefault("SSL_CERT_FILE", _CORP_CERT)
    logger.debug("Corporate CA bundle loaded: %s", _CORP_CERT)


class BedrockProvider:
    """Provider wrapper that centralizes Bedrock model invocation metrics."""

    name = "bedrock"

    def invoke(self, request: LLMRequest) -> LLMResponse:
        settings = get_settings()
        started = time.monotonic()
        invocation = _invoke_with_failover(request)
        latency_ms = round((time.monotonic() - started) * 1000)
        input_tokens = invocation.input_tokens or _estimate_tokens(request.prompt)
        output_tokens = invocation.output_tokens or _estimate_tokens(invocation.text)
        logger.info(
            "[llm] provider=bedrock model=%s latency_ms=%d input_tokens_est=%s output_tokens_est=%s",
            invocation.model_id,
            latency_ms,
            input_tokens,
            output_tokens,
        )
        return LLMResponse(
            text=invocation.text,
            model_id=invocation.model_id,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=None,
        )


@dataclass(frozen=True)
class BedrockInvocation:
    text: str
    model_id: str
    input_tokens: int | None = None
    output_tokens: int | None = None


def _estimate_tokens(text: str) -> int:
    """Low-cost approximation until provider token accounting is wired in."""

    return max(1, round(len(text) / 4))


def _invoke_with_failover(request: LLMRequest) -> BedrockInvocation:
    settings = get_settings()
    last_error: Exception | None = None
    for model_id in _candidate_model_ids(request.model_id):
        try:
            return invoke_bedrock_model_with_metrics(
                request.prompt,
                model_id=model_id,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                system=request.system,
            )
        except Exception as exc:
            last_error = exc
            logger.warning("Bedrock model invocation failed model=%s error=%s", model_id, exc)
    raise RuntimeError(
        f"All Bedrock model candidates failed: {[settings.bedrock_model_id, *settings.bedrock_failover_model_ids]}"
    ) from last_error


def _candidate_model_ids(requested_model_id: str | None = None) -> list[str]:
    settings = get_settings()
    candidates = [requested_model_id or settings.bedrock_model_id, *settings.bedrock_failover_model_ids]
    ordered: list[str] = []
    for model_id in candidates:
        if model_id and model_id not in ordered:
            ordered.append(model_id)
    return ordered


class BedrockLM(dspy.LM):
    """DSPy LM implementation backed by the Bedrock provider."""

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
        super().__init__(model=f"bedrock/{self.model_id}")

    def forward(  # type: ignore[override]
        self,
        prompt: str | None = None,
        messages: DSPyMessages | None = None,
        **kwargs: Any,
    ) -> list[dict[str, str]]:
        system_text, user_text = _extract_system_and_user(messages, prompt)
        response = BedrockProvider().invoke(
            LLMRequest(
                prompt=user_text,
                model_id=self.model_id,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system_text or None,
            )
        )
        return [{"text": response.text, "finish_reason": "stop"}]

    def __call__(  # type: ignore[override]
        self,
        prompt: str | None = None,
        messages: DSPyMessages | None = None,
        **kwargs: Any,
    ) -> list[dict[str, str]]:
        return self.forward(prompt=prompt, messages=messages, **kwargs)


def create_bedrock_provider() -> LLMProvider:
    return BedrockProvider()


def configure_dspy() -> BedrockLM:
    """Configure DSPy with the Bedrock LM adapter."""

    lm = BedrockLM()
    dspy.configure(lm=lm)
    logger.info("DSPy configured with BedrockLM (model=%s)", lm.model_id)
    return lm


@lru_cache(maxsize=1)
def get_bedrock_runtime():
    """Return a cached boto3 Bedrock runtime client."""

    settings = get_settings()
    session = boto3.Session(**_aws_session_kwargs(include_session_token=True))
    client = session.client(
        "bedrock-runtime",
        verify=_CORP_CERT if os.path.exists(_CORP_CERT) else True,
        config=Config(
            retries={"max_attempts": 3, "mode": "adaptive"},
            connect_timeout=10,
            read_timeout=60,
        ),
    )
    logger.info("Bedrock runtime client initialised (region=%s)", settings.aws_region)
    return client


def invoke_bedrock_model(
    prompt: str,
    *,
    model_id: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    system: str | None = None,
) -> str:
    """Call Bedrock Converse API and return assistant text."""

    return invoke_bedrock_model_with_metrics(
        prompt,
        model_id=model_id,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
    ).text


def invoke_bedrock_model_with_metrics(
    prompt: str,
    *,
    model_id: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    system: str | None = None,
) -> BedrockInvocation:
    """Call Bedrock Converse API and return text plus provider usage metrics."""

    settings = get_settings()
    model_id = model_id or settings.bedrock_model_id
    client = get_bedrock_runtime()
    kwargs: dict[str, Any] = {
        "modelId": model_id,
        "messages": [{"role": "user", "content": [{"text": prompt}]}],
        "inferenceConfig": {
            "maxTokens": max_tokens,
            "temperature": temperature,
        },
    }
    if system:
        kwargs["system"] = [{"text": system}]

    logger.debug("Bedrock invoke: model=%s prompt_len=%d", model_id, len(prompt))
    response = client.converse(**kwargs)
    text = response["output"]["message"]["content"][0]["text"]
    usage = response.get("usage") if isinstance(response, dict) else {}
    logger.debug("Bedrock response len=%d", len(text))
    return BedrockInvocation(
        text=text,
        model_id=model_id,
        input_tokens=usage.get("inputTokens") if isinstance(usage, dict) else None,
        output_tokens=usage.get("outputTokens") if isinstance(usage, dict) else None,
    )


def check_bedrock_health() -> dict[str, str]:
    """Quick Bedrock connectivity check."""

    try:
        settings = get_settings()
        session = boto3.Session(**_aws_session_kwargs(include_session_token=False))
        bedrock = session.client("bedrock", region_name=settings.aws_region)
        bedrock.list_foundation_models(byOutputModality="TEXT")
        return {"status": "ok", "region": settings.aws_region}
    except Exception as exc:
        logger.warning("Bedrock health check failed: %s", exc)
        return {"status": "error", "detail": str(exc)}


def _aws_session_kwargs(*, include_session_token: bool) -> dict[str, Any]:
    settings = get_settings()
    kwargs: dict[str, Any] = {"region_name": settings.aws_region}
    if settings.aws_access_key_id:
        kwargs["aws_access_key_id"] = settings.aws_access_key_id
    if settings.aws_secret_access_key:
        kwargs["aws_secret_access_key"] = settings.aws_secret_access_key
    if include_session_token and settings.aws_session_token:
        kwargs["aws_session_token"] = settings.aws_session_token
    return kwargs


def _extract_system_and_user(
    messages: DSPyMessages | None,
    prompt: str | None,
) -> tuple[str, str]:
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
    if not isinstance(content, list):
        return str(content)
    return " ".join(
        part.get("text", "") if isinstance(part, dict) else str(part)
        for part in content
    )
