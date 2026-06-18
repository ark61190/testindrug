"""
Plan-type orchestration gate.

This module encodes the U65 vs O65 branching rules as **structured Python
logic**, NOT as LLM prompt text.  The DSPy intent classifier and tool router
still drive free-text understanding, but the hard business rules (pharmacy
required for U65, pharmacyNpi injected for O65) are enforced here.

Rules (mirrors DrugCoverageOrchestrationService.resolvePharmacyNpi):

  U65 (Individual / Under-65):
    1. find_pharmacy         → collect pharmacyNpi
    2. search_drugs          → collect drugId
    3. get_plans             → collect planCode
    4. check_drug_coverage   → requires drugId + planCode + pharmacyNpi

  O65 (Medicare / Over-65):
    1. search_drugs          → collect drugId
    2. get_plans             → collect planCode
    3. check_drug_coverage   → pharmacyNpi is ALWAYS injected as O65_DEFAULT_NPI
                               (backend also enforces this — belt + suspenders)

Exported:
  PlanTypeGate         — stateless logic class
  CoverageReadiness    — structured result of a gate check
  O65_DEFAULT_NPI      — the sentinel NPI used for all O65 lookups
  FALLBACK_RETAIL_NPI  — used when U65 pharmacyNpi is not yet collected
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from app.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (mirror Java DrugCoverageOrchestrationService / McpProperties)
# ---------------------------------------------------------------------------

O65_DEFAULT_NPI = "0000000000"   # default only; runtime value comes from config
FALLBACK_RETAIL_NPI = ""         # default only; runtime value comes from config


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CoverageReadiness:
    """
    Structured result of PlanTypeGate.check_coverage_readiness().

    ``ready``          — True when all required fields are present.
    ``missing``        — list of field names still needed before calling
                         check_drug_coverage.
    ``resolved_npi``   — the pharmacyNpi that MUST be passed to
                         check_drug_coverage (None when not yet ready).
    ``gate_action``    — one of:
                           'need_pharmacy'   U65, pharmacyNpi missing
                           'need_drug'       drugId missing
                           'need_plan'       planCode missing
                           'ready'           all inputs present
    """
    ready: bool
    missing: list[str]
    resolved_npi: str | None
    gate_action: Literal[
        "need_pharmacy", "need_drug", "need_plan", "ready"
    ]


@dataclass(frozen=True)
class PharmacyRequirement:
    """
    Whether the current flow requires pharmacy selection.
    Used by the orchestrator to decide whether to call find_pharmacy.
    """
    required: bool
    reason: str
    npi_if_not_required: str | None = None  # pre-filled NPI for O65


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------

class PlanTypeGate:
    """
    Stateless orchestration gate that enforces plan-type-specific rules.

    All methods are pure functions of the session_context dict: no side
    effects, no LLM calls, no HTTP calls. This is retained for security and
    argument validation around coverage calls, not for routing workflow steps.

    Example usage::

        gate = PlanTypeGate()

        # Decide if pharmacy selection is needed
        ph_req = gate.pharmacy_requirement(ctx)
        if ph_req.required and not ctx.get("pharmacyNpi"):
            calls.append({"tool": "find_pharmacy", "args": {...}})

        # Before calling check_drug_coverage, validate all inputs
        readiness = gate.check_coverage_readiness(ctx)
        if readiness.ready:
            calls.append({
                "tool": "check_drug_coverage",
                "args": {
                    ...,
                    "pharmacyNpi": readiness.resolved_npi,
                },
            })
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def pharmacy_requirement(self, ctx: dict) -> PharmacyRequirement:
        """
        Returns whether pharmacy selection is required for this session.

        U65 → required=True  (pharmacyNpi must come from find_pharmacy)
        O65 → required=False (O65_DEFAULT_NPI is always used)
        No serviceType yet → required=False (session not started)
        """
        service_type = (ctx.get("serviceType") or "").upper()

        if service_type == "U65":
            return PharmacyRequirement(
                required=True,
                reason="U65 members must select a pharmacy for accurate pricing.",
            )
        if service_type == "O65":
            return PharmacyRequirement(
                required=False,
                reason="O65/Medicare members use the system default pharmacy NPI.",
                npi_if_not_required=get_settings().o65_default_pharmacy_npi,
            )
        # serviceType not set yet
        return PharmacyRequirement(
            required=False,
            reason="Session not started — serviceType unknown.",
        )

    def resolve_pharmacy_npi(self, ctx: dict) -> str:
        """
        Return the pharmacyNpi to use for check_drug_coverage.

        Decision table:
          O65 → configured O65_DEFAULT_PHARMACY_NPI  (ignores anything in ctx)
          U65 → ctx["pharmacyNpi"] if present, else configured U65 fallback NPI
          unknown serviceType → configured U65 fallback NPI if present

        This method may return an empty string for U65 when no pharmacy has
        been selected and no development fallback is configured.
        """
        service_type = (ctx.get("serviceType") or "").upper()
        settings = get_settings()

        if service_type == "O65":
            logger.debug("[gate] resolve_pharmacy_npi: O65 → default NPI")
            return settings.o65_default_pharmacy_npi

        # U65 or unknown
        npi = (ctx.get("pharmacyNpi") or "").strip()
        if npi:
            logger.debug("[gate] resolve_pharmacy_npi: U65 → ctx NPI=%s", npi)
            return npi

        fallback_npi = settings.u65_fallback_pharmacy_npi.strip()
        if fallback_npi:
            logger.warning(
                "[gate] resolve_pharmacy_npi: U65 pharmacyNpi missing - using configured fallback NPI"
            )
            return fallback_npi

        logger.warning("[gate] resolve_pharmacy_npi: U65 pharmacyNpi missing and no fallback configured")
        return ""

    def check_coverage_readiness(self, ctx: dict) -> CoverageReadiness:
        """
        Validate that all required inputs are present before calling
        check_drug_coverage.

        Returns a CoverageReadiness describing what (if anything) is missing
        and what pharmacyNpi should be passed.
        """
        service_type = (ctx.get("serviceType") or "").upper()
        missing: list[str] = []

        # drug
        drug_id = (ctx.get("drugId") or "").strip()
        if not drug_id:
            missing.append("drugId")

        # plan
        plan_code = (ctx.get("planCode") or "").strip()
        if not plan_code:
            missing.append("planCode")

        # pharmacy — U65 only
        npi = self.resolve_pharmacy_npi(ctx)
        if service_type == "U65" and not npi:
            logger.warning(
                "[gate] U65 pharmacyNpi not yet collected - coverage is not ready"
            )
            missing.append("pharmacyNpi")

        if missing:
            # Decide which gate_action applies
            if "drugId" in missing:
                action: Literal["need_pharmacy", "need_drug", "need_plan", "ready"] = "need_drug"
            elif service_type == "U65" and not (ctx.get("pharmacyNpi") or "").strip():
                action = "need_pharmacy"
            else:
                action = "need_plan"

            logger.info(
                "[gate] coverage not ready: missing=%s  action=%s  serviceType=%s",
                missing, action, service_type,
            )
            return CoverageReadiness(
                ready=False,
                missing=missing,
                resolved_npi=None,
                gate_action=action,
            )

        logger.info(
            "[gate] coverage ready: drugId=%s  planCode=%s  npi=%s  serviceType=%s",
            drug_id, plan_code, npi, service_type,
        )
        return CoverageReadiness(
            ready=True,
            missing=[],
            resolved_npi=npi,
            gate_action="ready",
        )

    def next_required_step(self, ctx: dict) -> str:
        """
        Return the name of the NEXT tool that must be called, given the
        current session context.  Returns "" if all inputs are collected.

        Follows the canonical step order for each plan type:

          U65: start_session → find_pharmacy → search_drugs
                            → get_plans → check_drug_coverage
          O65: start_session → search_drugs → get_plans → check_drug_coverage
        """
        service_type = (ctx.get("serviceType") or "").upper()

        if not service_type:
            return "start_session"

        if service_type == "U65" and not (ctx.get("pharmacyNpi") or "").strip():
            return "find_pharmacy"

        if not (ctx.get("drugId") or "").strip():
            return "search_drugs"

        if not (ctx.get("planCode") or "").strip():
            return "get_plans"

        return ""   # all inputs collected → call check_drug_coverage

    def build_coverage_args(
        self,
        ctx: dict,
        *,
        drug_id: str | None = None,
        plan_code: str | None = None,
    ) -> dict:
        """
        Build the complete args dict for a check_drug_coverage call.

        Uses session_context for most values; ``drug_id`` and ``plan_code``
        override ctx when provided (useful for multi-drug loops).

        Always injects the correct pharmacyNpi via resolve_pharmacy_npi().
        """
        import datetime
        service_type = (ctx.get("serviceType") or "U65").upper()
        year = ctx.get("year") or str(datetime.date.today().year)
        resolved_drug_id  = drug_id  or ctx.get("drugId",  "")
        resolved_plan_code = plan_code or ctx.get("planCode", "")

        return {
            "drugId":      resolved_drug_id,
            "planCode":    resolved_plan_code,
            "year":        year,
            "serviceType": service_type,
            "pharmacyNpi": self.resolve_pharmacy_npi(ctx),
        }


# ---------------------------------------------------------------------------
# Module-level singleton (stateless — safe to share)
# ---------------------------------------------------------------------------

_gate = PlanTypeGate()


def get_gate() -> PlanTypeGate:
    """Return the shared PlanTypeGate instance."""
    return _gate
