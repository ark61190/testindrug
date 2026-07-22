"""Pydantic models for the main-orchestrator subagent contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DrugAgentRequest(BaseModel):
    session_id: str
    user_id: str | None = None
    user_message: str = Field(..., min_length=1)
    plan_name: str | None = None
    benefit_year: int | None = None
    session_context: dict[str, Any] = Field(default_factory=dict)
    mcp_server_url: str | None = None


class DrugAgentResponse(BaseModel):
    status: Literal["ok", "needs_input", "unsupported", "error"]
    answer: str
    request_type: str
    intent: str | None = None
    service_type: str | None = None
    requires_user_input: bool = False
    clarification_field: str | None = None
    clarification_question: str | None = None
    results: list[dict[str, Any]] = Field(default_factory=list)
    error_code: str | None = None
    trace_id: str
