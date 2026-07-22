"""Deterministic dependency invalidation rules."""

from __future__ import annotations

from typing import Any

_DRUG_DEPENDENCIES = {
    "drugId",
    "drugName",
    "drugDescription",
    "selected_drugs",
    "coverage_results",
    "lastCoverageDisplay",
    "genericEquivalent",
    "brandEquivalent",
}
_PHARMACY_DEPENDENCIES = {
    "pharmacyNpi",
    "pharmacyName",
    "selected_pharmacy",
    "coverage_results",
    "lastCoverageDisplay",
}
_PLAN_DEPENDENCIES = {
    "planCode",
    "serviceType",
    "selected_drugs",
    "pharmacyNpi",
    "selected_pharmacy",
    "coverage_results",
    "lastCoverageDisplay",
}


def apply_dependency_invalidation(
    session_context: dict[str, Any],
    changed_fields: dict[str, Any],
) -> list[str]:
    """Clear stale downstream fields after validated state changes."""

    cleared: list[str] = []

    if any(key in changed_fields for key in ("drug_names", "requested_strength", "requested_dosage_form")):
        cleared.extend(_clear_keys(session_context, _DRUG_DEPENDENCIES))

    if any(key in changed_fields for key in ("pharmacy_name", "zipcode", "pharmacy_radius")):
        cleared.extend(_clear_keys(session_context, _PHARMACY_DEPENDENCIES))

    if any(key in changed_fields for key in ("plan_name", "benefit_year")):
        cleared.extend(_clear_keys(session_context, _PLAN_DEPENDENCIES))

    return list(dict.fromkeys(cleared))


def _clear_keys(target: dict[str, Any], keys: set[str]) -> list[str]:
    cleared = []
    for key in keys:
        if key in target:
            target.pop(key, None)
            cleared.append(key)
    return cleared

