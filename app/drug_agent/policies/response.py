"""Intent-specific public response shaping for coverage results."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

_DETAIL_OPTIONS = {
    "coverage": "coverage status",
    "tier": "tier",
    "prior_authorization": "prior authorization",
    "step_therapy": "step therapy",
    "quantity_limit": "quantity limits",
    "pricing": "U65 pharmacy pricing",
}
_PUBLIC_RESULT_KEYS = (
    "found",
    "covered",
    "drugName",
    "drugDescription",
    "planDescription",
    "planYear",
    "serviceType",
    "coverageDisplay",
    "tierCode",
    "tierDescription",
    "utilizationManagement",
    "planPricing",
    "pricingNote",
    "isBrandedDrug",
    "genericEquivalent",
    "brandEquivalent",
    "coverageSummary",
)


def answer_for_final_state(final_state: dict[str, Any]) -> str:
    """Return a user-facing answer that matches the user's coverage intent."""

    results = _coverage_results(final_state)
    if not results:
        return str(final_state.get("answer") or "")

    context = final_state.get("session_context") if isinstance(final_state.get("session_context"), dict) else {}
    intent = str(final_state.get("intent") or context.get("requestIntent") or "coverage")

    if intent == "prior_authorization":
        return _detail_answer(results, "prior authorization", "priorAuthorizationRequired", intent)
    if intent == "step_therapy":
        return _detail_answer(results, "step therapy", "stepTherapyRequired", intent)
    if intent == "quantity_limit":
        return _quantity_limit_answer(results)
    if intent == "tier":
        return _tier_answer(results)
    if intent in {"pricing", "coverage_and_pricing"}:
        return _pricing_answer(results)
    if intent == "coverage":
        return _coverage_answer(results, context)

    return str(final_state.get("answer") or "") or _coverage_answer(results, context)


def public_coverage_results(final_state: dict[str, Any]) -> list[dict[str, Any]]:
    """Return Java coverage facts without internal IDs used only for planning."""

    context = final_state.get("session_context") if isinstance(final_state.get("session_context"), dict) else {}
    intent = str(final_state.get("intent") or context.get("requestIntent") or "")
    public_results = []
    for result in _coverage_results(final_state):
        public = {key: deepcopy(result[key]) for key in _PUBLIC_RESULT_KEYS if key in result}
        if intent not in {"pricing", "coverage_and_pricing"} or context.get("coverageDefaultPharmacyNpi"):
            public.pop("planPricing", None)
            if context.get("coverageDefaultPharmacyNpi"):
                public.pop("pricingNote", None)
        _sanitize_nested_public_fields(public, include_pricing="planPricing" in public)
        public_results.append(public)
    return public_results


def _sanitize_nested_public_fields(result: dict[str, Any], *, include_pricing: bool) -> None:
    for key in ("genericEquivalent", "brandEquivalent"):
        value = result.get(key)
        if isinstance(value, dict):
            value.pop("drugId", None)

    summary = result.get("coverageSummary")
    if not isinstance(summary, dict):
        return
    for key in ("genericEquivalent", "brandEquivalent"):
        value = summary.get(key)
        if isinstance(value, dict):
            value.pop("drugId", None)
    if not include_pricing:
        summary.pop("pricing", None)


def _coverage_results(final_state: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item
        for item in final_state.get("coverage_results") or []
        if isinstance(item, dict)
    ]


def _detail_answer(results: list[dict[str, Any]], label: str, field: str, intent: str) -> str:
    lines = []
    for result in results:
        value = _utilization(result).get(field)
        if value is True:
            detail = f"{label} is required"
        elif value is False:
            detail = f"{label} is not required"
        else:
            detail = f"{label} information was not returned"
        lines.append(f"{_drug(result)}: {detail}{_plan_suffix(result)}.")
    return f"{' '.join(lines)} {_next_step(intent)}"


def _next_step(current_intent: str) -> str:
    options = [
        label
        for intent, label in _DETAIL_OPTIONS.items()
        if intent != current_intent
    ]
    return f"I can also provide {', '.join(options[:-1])}, or {options[-1]}."


def _quantity_limit_answer(results: list[dict[str, Any]]) -> str:
    lines = []
    for result in results:
        utilization = _utilization(result)
        applies = utilization.get("quantityLimitsApply")
        detail = str(utilization.get("quantityLimitDetail") or "").strip()
        if applies is True:
            statement = detail or "quantity limits apply"
        elif applies is False:
            statement = "quantity limits do not apply"
        else:
            statement = "quantity limit information was not returned"
        lines.append(f"{_drug(result)}: {statement}{_plan_suffix(result)}.")
    return f"{' '.join(lines)} {_next_step('quantity_limit')}"


def _tier_answer(results: list[dict[str, Any]]) -> str:
    lines = []
    for result in results:
        tier = str(result.get("tierDescription") or result.get("tierCode") or "").strip()
        statement = f"is {tier}" if tier else "tier information was not returned"
        lines.append(f"{_drug(result)}: {statement}{_plan_suffix(result)}.")
    return f"{' '.join(lines)} {_next_step('tier')}"


def _coverage_answer(results: list[dict[str, Any]], context: dict[str, Any]) -> str:
    lines = []
    for result in results:
        coverage = str(result.get("coverageDisplay") or "").strip()
        if not coverage:
            covered = result.get("covered")
            coverage = "covered" if covered is True else "not covered" if covered is False else "coverage information was returned"
        parts = [f"{_drug(result)} is {coverage}{_plan_suffix(result)}"]
        tier = str(result.get("tierDescription") or "").strip()
        if tier:
            parts.append(f"Tier: {tier}.")
        parts.extend(_restriction_sentences(result))
        parts.extend(_equivalent_sentences(result))
        pricing = _pricing_sentence(result, include_unselected_hint=True, context=context)
        if pricing:
            parts.append(pricing)
        lines.append(" ".join(parts))
    return "\n".join(lines)


def _pricing_answer(results: list[dict[str, Any]]) -> str:
    lines = []
    for result in results:
        pricing = _pricing_sentence(result, include_unselected_hint=False, context={})
        if not pricing:
            pricing = str(result.get("pricingNote") or "Pricing was not returned for this coverage result.")
        lines.append(f"{_drug(result)}: {pricing}")
    return "\n".join(lines)


def _restriction_sentences(result: dict[str, Any]) -> list[str]:
    utilization = _utilization(result)
    return [
        f"Prior authorization: {_yes_no(utilization.get('priorAuthorizationRequired'))}.",
        f"Step therapy: {_yes_no(utilization.get('stepTherapyRequired'))}.",
        f"Quantity limits: {_quantity_limit_text(utilization)}.",
    ]


def _equivalent_sentences(result: dict[str, Any]) -> list[str]:
    sentences = []
    generic = result.get("genericEquivalent")
    if isinstance(generic, dict) and generic.get("available"):
        name = generic.get("drugDescription") or generic.get("drugName")
        if name:
            sentences.append(f"Generic equivalent available: {name}.")
    brand = result.get("brandEquivalent")
    if isinstance(brand, dict) and brand.get("available"):
        name = brand.get("drugDescription") or brand.get("drugName")
        if name:
            sentences.append(f"Brand equivalent available: {name}.")
    return sentences


def _pricing_sentence(
    result: dict[str, Any],
    *,
    include_unselected_hint: bool,
    context: dict[str, Any],
) -> str:
    pricing = _summary(result).get("pricing")
    if not isinstance(pricing, dict):
        pricing = _post_deductible_pricing(result)
    amount = pricing.get("totalPatientCost") if isinstance(pricing, dict) else None
    pricing_note = pricing.get("note") if isinstance(pricing, dict) else ""
    note = str(result.get("pricingNote") or pricing_note or "").strip()
    if amount not in (None, "") and not context.get("coverageDefaultPharmacyNpi"):
        return f"Estimated post-deductible patient cost: {_money(amount)}. {note}".strip()
    if include_unselected_hint and str(result.get("serviceType") or "").upper() == "U65":
        return "U65 pricing can be checked after the member selects a pharmacy."
    return note


def _post_deductible_pricing(result: dict[str, Any]) -> dict[str, Any]:
    plan_pricing = result.get("planPricing") if isinstance(result.get("planPricing"), dict) else {}
    post_deductible = (
        plan_pricing.get("postDeductable") if isinstance(plan_pricing.get("postDeductable"), dict) else {}
    )
    return post_deductible


def _quantity_limit_text(utilization: dict[str, Any]) -> str:
    applies = utilization.get("quantityLimitsApply")
    detail = str(utilization.get("quantityLimitDetail") or "").strip()
    if applies is True:
        return detail or "apply"
    if applies is False:
        return "do not apply"
    return "not returned"


def _utilization(result: dict[str, Any]) -> dict[str, Any]:
    utilization = result.get("utilizationManagement")
    return utilization if isinstance(utilization, dict) else {}


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    summary = result.get("coverageSummary")
    return summary if isinstance(summary, dict) else {}


def _drug(result: dict[str, Any]) -> str:
    summary = _summary(result)
    return str(
        summary.get("drugDescription")
        or result.get("drugDescription")
        or summary.get("drugName")
        or result.get("drugName")
        or "This drug"
    )


def _plan_suffix(result: dict[str, Any]) -> str:
    plan = _summary(result).get("planDescription") or result.get("planDescription")
    return f" under {plan}" if plan else ""


def _yes_no(value: Any) -> str:
    if value is True:
        return "required"
    if value is False:
        return "not required"
    return "not returned"


def _money(value: Any) -> str:
    try:
        return f"${float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)
