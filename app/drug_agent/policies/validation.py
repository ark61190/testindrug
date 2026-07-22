"""Validation helpers for graph-approved state and tool results."""

from __future__ import annotations

from typing import Any


def coverage_result_matches_context(
    result: dict[str, Any],
    session_context: dict[str, Any],
) -> bool:
    """Ensure a coverage result belongs to the active plan/year/service context."""

    for result_key, context_key in (
        ("planCode", "planCode"),
        ("serviceType", "serviceType"),
    ):
        result_value = str(result.get(result_key) or "")
        context_value = str(session_context.get(context_key) or "")
        if result_value and context_value and result_value != context_value:
            return False

    result_year = str(result.get("planYear") or result.get("year") or "")
    context_year = str(session_context.get("year") or "")
    return not (result_year and context_year and result_year != context_year)

