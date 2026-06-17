"""
AWS Bedrock client — thin wrapper around boto3.
All Bedrock calls go through this module.
"""

import json
import logging
from functools import lru_cache
from typing import Any

import boto3
from botocore.config import Config

from app.config import get_settings

logger = logging.getLogger(__name__)

# ── Corporate proxy SSL fix ──────────────────────────────────────────────────
# The BCBS Alabama network intercepts TLS and re-signs with a corporate CA.
# boto3 respects AWS_CA_BUNDLE automatically, but we also set REQUESTS_CA_BUNDLE
# so that any httpx/requests calls (DSPy, LangChain) trust the same cert chain.
import os as _os
_CORP_CERT = _os.getenv(
    "AWS_CA_BUNDLE",
    str(_os.path.join(_os.path.dirname(__file__), "..", "bedrock.pem")),
)
if _os.path.exists(_CORP_CERT):
    _os.environ.setdefault("AWS_CA_BUNDLE", _CORP_CERT)
    _os.environ.setdefault("REQUESTS_CA_BUNDLE", _CORP_CERT)
    _os.environ.setdefault("SSL_CERT_FILE", _CORP_CERT)
    logger.debug("Corporate CA bundle loaded: %s", _CORP_CERT)
# ─────────────────────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_bedrock_runtime():
    """Return a cached boto3 Bedrock runtime client."""
    settings = get_settings()

    session_kwargs: dict[str, Any] = {"region_name": settings.aws_region}
    if settings.aws_access_key_id:
        session_kwargs["aws_access_key_id"] = settings.aws_access_key_id
    if settings.aws_secret_access_key:
        session_kwargs["aws_secret_access_key"] = settings.aws_secret_access_key
    if settings.aws_session_token:
        session_kwargs["aws_session_token"] = settings.aws_session_token

    session = boto3.Session(**session_kwargs)
    client = session.client(
        "bedrock-runtime",
        verify=_CORP_CERT if _os.path.exists(_CORP_CERT) else True,
        config=Config(
            retries={"max_attempts": 3, "mode": "adaptive"},
            connect_timeout=10,
            read_timeout=60,
        ),
    )
    logger.info("Bedrock runtime client initialised (region=%s)", settings.aws_region)
    return client


def invoke_model(
        prompt: str,
        *,
        model_id: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        system: str | None = None,
) -> str:
    """
    Call Bedrock Converse API and return the assistant text response.

    Supports:
      • anthropic.claude-* (Converse API – messages format)
      • amazon.titan-*     (Converse API)
      • meta.llama*        (Converse API)
    """
    settings = get_settings()
    model_id = model_id or settings.bedrock_model_id
    client = get_bedrock_runtime()

    messages = [{"role": "user", "content": [{"text": prompt}]}]

    kwargs: dict[str, Any] = {
        "modelId": model_id,
        "messages": messages,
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

    logger.debug("Bedrock response len=%d", len(text))
    return text


def check_bedrock_health() -> dict[str, str]:
    """Quick connectivity check — list a couple of models."""
    try:
        settings = get_settings()
        session_kwargs: dict[str, Any] = {"region_name": settings.aws_region}
        if settings.aws_access_key_id:
            session_kwargs["aws_access_key_id"] = settings.aws_access_key_id
        if settings.aws_secret_access_key:
            session_kwargs["aws_secret_access_key"] = settings.aws_secret_access_key
        session = boto3.Session(**session_kwargs)
        br = session.client("bedrock", region_name=settings.aws_region)
        br.list_foundation_models(byOutputModality="TEXT")
        return {"status": "ok", "region": settings.aws_region}
    except Exception as exc:
        logger.warning("Bedrock health check failed: %s", exc)
        return {"status": "error", "detail": str(exc)}