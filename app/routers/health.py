"""GET /health — liveness check including Bedrock connectivity and MCP/Kong routing."""

from typing import Any

from fastapi import APIRouter

from app.bedrock_client import check_bedrock_health
from app.config import get_settings

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Liveness check")
def health() -> dict[str, Any]:
    """Return service liveness status, Bedrock health, and active routing config."""
    settings       = get_settings()
    bedrock_status = check_bedrock_health()

    return {
        "status":  "UP",
        "service": "Prime Drug Formulary AI Agent",
        "bedrock": bedrock_status,
        # Active tool routing — reflects USE_KONG toggle
        "routing": {
            "use_kong":         settings.use_kong,
            "active_base_url":  settings.tool_base_url,
            "mcp_tool_path":    settings.mcp_tool_path,
            "timeout_seconds":  settings.mcp_request_timeout,
            "max_retries":      settings.mcp_max_retries,
        },
    }