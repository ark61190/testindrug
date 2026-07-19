"""
Pydantic v2 request / response schemas for all FastAPI endpoints.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class ToolInvokeRequest(BaseModel):
    name: str = Field(..., description="Tool name (must exist in registry)")
    arguments: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

class SessionContext(BaseModel):
    """Caller-supplied session state — grows with each turn."""
    model_config = ConfigDict(extra="allow")

    serviceType: str | None = None
    drugId: str | None = None
    drugName: str | None = None
    planCode: str | None = None
    planName: str | None = None
    plan_name: str | None = None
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
