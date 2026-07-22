"""LangGraph route helpers for the drug coverage workflow."""

from __future__ import annotations

from app.drug_agent.graph.state import DrugAgentState


def route_after_policy(state: DrugAgentState) -> str:
    if state.get("error_code"):
        return "error"
    if state.get("answer") or state.get("requires_user_input"):
        return "respond"
    return "continue"


def route_after_validation(state: DrugAgentState) -> str:
    if state.get("error_code"):
        return "error"
    return "respond"

