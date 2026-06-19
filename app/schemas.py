"""
Pydantic v2 request / response schemas for all FastAPI endpoints.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    service: str
    bedrock: dict[str, str]
    mcp_base_url: str


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

class ToolDefinition(BaseModel):
    name: str
    description: str
    inputSchema: dict[str, Any]


class ToolsListResponse(BaseModel):
    tools: list[ToolDefinition]
    total: int


class ToolInvokeRequest(BaseModel):
    name: str = Field(..., description="Tool name (must exist in registry)")
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolInvokeResponse(BaseModel):
    tool: str
    success: bool
    result: dict[str, Any] | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

class SessionContext(BaseModel):
    """Caller-supplied session state — grows with each turn."""
    serviceType: str | None = None
    drugId: str | None = None
    drugName: str | None = None
    planCode: str | None = None
    planDescription: str | None = None
    year: str | None = None
    pharmacyNpi: str | None = None
    lastResponseOptions: list[dict[str, Any]] = Field(default_factory=list)
    lastToolNames: list[str] = Field(default_factory=list)
    optionHistory: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User's question or message.")
    session_context: SessionContext = Field(default_factory=SessionContext)


class ToolCallRecord(BaseModel):
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]
    success: bool
    error: str | None = None


class ChatResponse(BaseModel):
    question: str
    intent: str
    intent_reasoning: str
    tools_called: list[ToolCallRecord]
    answer: str
    suggested_next_steps: list[str]
    updated_session_context: dict[str, Any]
    steps_executed: list[str]
    errors: list[str]
