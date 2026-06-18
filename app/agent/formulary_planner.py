"""Structured formulary tool planning.

DSPy should extract entities and intent from natural language. This module
validates that structured output against formulary domain rules and produces a
tool execution plan. Keeping this policy layer explicit makes U65/O65 and
multi-drug orchestration testable without hardcoding natural-language routing
inside API handlers.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from app.config import get_settings

ServiceType = Literal["U65", "O65"]

FORMULARY_DISCLAIMER = (
    "This response is for formulary and coverage decision support only and is not medical advice."
)


@dataclass(frozen=True)
class FormularyEntities:
    """Structured entities produced by DSPy entity extraction."""

    intent: str = "coverage"
    drug_names: list[str] = field(default_factory=list)
    service_type: ServiceType | None = None
    year: str | None = None
    zipcode: str | None = None
    radius: int | None = None
    plan_code: str | None = None
    plan_hint: str | None = None
    pricing_requested: bool = False
    pharmacy_requested: bool = False
    comparison_requested: bool = False
    alternatives_requested: bool = False
    restrictions_requested: bool = False
    prior_authorization_requested: bool = False


@dataclass(frozen=True)
class ClarificationRequest:
    field: str
    question: str


@dataclass(frozen=True)
class PlannedToolCall:
    tool: str
    args: dict[str, Any]
    purpose: str
    depends_on: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ToolPlan:
    service_type: ServiceType | None
    year: str | None
    calls: list[PlannedToolCall] = field(default_factory=list)
    clarifications: list[ClarificationRequest] = field(default_factory=list)
    response_contract: dict[str, Any] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return not self.clarifications


class FormularyToolPlanner:
    """Build an MCP tool plan from DSPy-extracted formulary entities."""

    def build(self, entities: FormularyEntities) -> ToolPlan:
        settings = get_settings()
        service_type = _normalize_service_type(entities.service_type)
        year = entities.year or settings.default_year
        clarifications = _missing_required_fields(entities, service_type, year)
        if clarifications:
            return ToolPlan(service_type=service_type, year=year, clarifications=clarifications)

        assert service_type is not None
        assert year is not None

        calls: list[PlannedToolCall] = []
        drug_names = _dedupe_preserve_order(entities.drug_names)
        needs_pharmacy = service_type == "U65"

        if needs_pharmacy:
            calls.append(
                PlannedToolCall(
                    tool=settings.tool_find_pharmacy,
                    args={"zipCode": entities.zipcode, "radius": entities.radius or settings.default_pharmacy_radius},
                    purpose="Resolve pharmacyNPI for U65 coverage and pricing.",
                )
            )

        for drug_name in drug_names:
            calls.append(
                PlannedToolCall(
                    tool=settings.tool_search_drugs,
                    args={"name": drug_name, "serviceType": service_type},
                    purpose=f"Resolve drugId for {drug_name}.",
                )
            )

        if not entities.plan_code:
            calls.append(
                PlannedToolCall(
                    tool=settings.tool_get_plans,
                    args={"serviceType": service_type, "year": year},
                    purpose="Resolve available plans and planCode.",
                )
            )

        for drug_name in drug_names:
            coverage_args: dict[str, Any] = {
                "drugId": f"${{search_drugs.{drug_name}.drugId}}",
                "planCode": entities.plan_code or "${get_plans.planCode}",
                "year": year,
                "serviceType": service_type,
                "pharmacyNpi": (
                    "${find_pharmacy.pharmacyNpi}"
                    if service_type == "U65"
                    else settings.o65_default_pharmacy_npi
                ),
            }
            calls.append(
                PlannedToolCall(
                    tool=settings.tool_check_coverage,
                    args=coverage_args,
                    purpose=f"Retrieve grounded coverage result for {drug_name}.",
                    depends_on=[settings.tool_search_drugs, settings.tool_get_plans],
                )
            )

        return ToolPlan(
            service_type=service_type,
            year=year,
            calls=calls,
            response_contract={
                "human_readable": True,
                "structured_json": True,
                "disclaimer": FORMULARY_DISCLAIMER,
                "multi_drug": len(drug_names) > 1,
                "pricing_allowed": service_type == "U65",
            },
        )


def _missing_required_fields(
    entities: FormularyEntities,
    service_type: ServiceType | None,
    year: str | None,
) -> list[ClarificationRequest]:
    missing: list[ClarificationRequest] = []
    if service_type is None:
        missing.append(
            ClarificationRequest(
                field="serviceType",
                question="Do you have an Individual/Under-65 (U65) plan or a Medicare/Over-65 (O65) plan?",
            )
        )
    if not entities.drug_names:
        missing.append(
            ClarificationRequest(
                field="drugName",
                question="Which drug would you like me to check?",
            )
        )
    if year is None:
        missing.append(
            ClarificationRequest(
                field="year",
                question="Which plan year should I use for this coverage check?",
            )
        )
    if service_type == "U65":
        if not entities.zipcode:
            missing.append(
                ClarificationRequest(
                    field="zipcode",
                    question="What 5-digit ZIP code should I use to find a pharmacy for U65 pricing?",
                )
            )
        elif not re.fullmatch(r"\d{5}", entities.zipcode):
            missing.append(
                ClarificationRequest(
                    field="zipcode",
                    question="Please provide a valid 5-digit ZIP code for the pharmacy search.",
                )
            )
        if entities.radius is None and get_settings().default_pharmacy_radius is None:
            missing.append(
                ClarificationRequest(
                    field="radius",
                    question="What search radius in miles should I use for nearby pharmacies?",
                )
            )
    return missing


def _normalize_service_type(service_type: str | None) -> ServiceType | None:
    if not service_type:
        return None
    normalized = service_type.strip().upper()
    return normalized if normalized in {"U65", "O65"} else None  # type: ignore[return-value]


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        normalized = value.strip()
        key = normalized.lower()
        if normalized and key not in seen:
            seen.add(key)
            result.append(normalized)
    return result


def default_coverage_year() -> str:
    return get_settings().default_year or str(datetime.date.today().year)

