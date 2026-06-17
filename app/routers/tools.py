"""MCP tool metadata and controlled direct invocation endpoints."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.schemas import ToolInvokeRequest
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Tools"])


@router.get("/tools/list", summary="List all discovered MCP capabilities")
def list_tools() -> dict[str, Any]:
    registry = ToolRegistry()
    defs = registry.list_definitions()
    return {"tools": defs, "total": len(defs)}


@router.get("/tools/health", summary="MCP capability registry health")
def tools_health() -> dict[str, Any]:
    health = ToolRegistry().health_check()
    return {
        "status": health.status,
        "tool_count": health.tool_count,
        "degraded": health.degraded,
        "latency_ms": health.latency_ms,
        "error": health.error,
    }


@router.post("/tools/call", summary="Invoke a tool directly")
def call_tool(body: ToolInvokeRequest) -> dict[str, Any]:
    """
    Direct tool invocation is intended for local development and admin testing.
    Production deployments should set ENABLE_DIRECT_TOOL_ENDPOINT=false.
    """
    if not get_settings().enable_direct_tool_endpoint:
        raise HTTPException(status_code=404, detail="Direct tool invocation is disabled.")

    registry = ToolRegistry()
    try:
        result = registry.invoke(body.name, body.arguments)
        return {"tool": body.name, "success": True, "result": result}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("Tool execution error: %s", exc)
        return {"tool": body.name, "success": False, "error": str(exc)}

