"""Typed LangGraph state for the drug coverage subagent."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


RequestType = Literal[
    "new_request",
    "modify_existing_request",
    "extend_existing_request",
    "correction",
    "clarification_answer",
    "related_general_question",
    "unrelated_request",
]

DrugIntent = Literal[
    "coverage",
    "pricing",
    "coverage_and_pricing",
    "tier",
    "prior_authorization",
    "step_therapy",
    "quantity_limit",
    "restrictions",
    "formulary_status",
    "drug_lookup",
    "explain_term",
    "general",
]


class DrugAgentState(TypedDict, total=False):
    session_id: str
    user_id: str
    messages: list[dict[str, Any]]

    current_request: str
    request_type: str
    intent: str

    plan_name: str
    plan_code: str
    service_type: str
    benefit_year: int

    drug_names: list[str]
    requested_strength: str | None
    requested_dosage_form: str | None
    requested_quantity: int | None
    requested_days_supply: int | None
    selected_drugs: list[dict[str, Any]]

    zipcode: str | None
    pharmacy_name: str | None
    pharmacy_radius: int | None
    pharmacy_npi: str | None
    selected_pharmacy: dict[str, Any] | None

    coverage_results: list[dict[str, Any]]

    pending_clarification: dict[str, Any] | None
    changed_fields: dict[str, Any]
    inherited_fields: dict[str, Any]
    cleared_fields: list[str]
    resolved_references: dict[str, Any]

    error_code: str | None
    error_message: str | None

    initial_state: dict[str, Any]
    session_context: dict[str, Any]
    memory: dict[str, Any]
    retrieved_context: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    selected_tool_calls: list[dict[str, Any]]
    response_options: list[dict[str, Any]]
    final_state: dict[str, Any]
    answer: str
    requires_user_input: bool
    clarification_field: str | None
    clarification_question: str | None
    graph_steps: list[str]
    resume_node: str | None
    trace_id: str

