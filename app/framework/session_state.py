"""Reusable session-state helpers for agent API shells."""

from __future__ import annotations

from typing import Any

DEFAULT_AGENT_STATE = "AGENTIC"


def build_initial_state(
    message: str,
    session: dict[str, Any],
    *,
    agent_state: str = DEFAULT_AGENT_STATE,
) -> dict[str, Any]:
    """Build the stable state object consumed by agent workflows."""

    ctx = {key: value for key, value in session.items() if key != "ui_state"}
    return {
        "messages": [],
        "question": message,
        "session_context": ctx,
        "ui_state": session.get("ui_state", agent_state),
        "selected_tool_calls": [],
        "tool_results": [],
        "tool_errors": [],
        "answer": "",
        "suggested_next_steps": "",
        "response_options": [],
        "steps_executed": [],
        "error": None,
    }


def persist_final_state(session: dict[str, Any], final_state: dict[str, Any]) -> None:
    """Persist framework state back into a caller/session dictionary."""

    ctx = final_state.get("session_context", {})
    if isinstance(ctx, dict):
        for key, value in ctx.items():
            if value not in (None, ""):
                session[key] = value

    response_options = final_state.get("response_options")
    if isinstance(response_options, list) and response_options:
        session["lastResponseOptions"] = response_options
    elif final_state.get("ui_state") != "SELECTION_REQUIRED":
        session.pop("lastResponseOptions", None)

    selected_calls = final_state.get("selected_tool_calls")
    if isinstance(selected_calls, list) and selected_calls:
        session["lastToolNames"] = [
            call.get("tool")
            for call in selected_calls
            if isinstance(call, dict) and call.get("tool")
        ][-8:]

    if final_state.get("ui_state"):
        session["ui_state"] = final_state["ui_state"]


def ui_step(final_state: dict[str, Any]) -> str:
    return str(
        final_state.get("ui_state")
        or final_state.get("conversation_step")
        or DEFAULT_AGENT_STATE
    )


def session_context_for_client(session: dict[str, Any]) -> dict[str, Any]:
    return dict(session)


def tool_summary(final_state: dict[str, Any]) -> list[dict[str, Any]]:
    tool_results = final_state.get("tool_results", [])
    if not isinstance(tool_results, list):
        return []
    return [
        {"tool": result.get("tool"), "success": result.get("success"), "error": result.get("error")}
        for result in tool_results
        if isinstance(result, dict)
    ]

