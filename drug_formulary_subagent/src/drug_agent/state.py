from __future__ import annotations
from typing import Any, TypedDict

class AgentState(TypedDict, total=False):
    session_id: str
    user_id: str
    trace_id: str
    latest_message: str
    plan_name: str | None
    year: str
    parsed: dict[str, Any]
    plan: dict[str, Any]
    drugs: list[dict[str, Any]]
    pharmacies: list[dict[str, Any]]
    pending_selection: dict[str, Any] | None
    option_history: dict[str, Any]
    coverage_results: list[dict[str, Any]]
    response_hints: list[str]
    answer: str
    status: str
    error_code: str | None
    error_message: str | None
