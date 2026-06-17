"""Pure-Python LLM-driven Drug Coverage Chat Orchestration

Architecture:
  - IntentClassifier  (DSPy/Bedrock) — classifies user intent
  - ToolRouter        (DSPy/Bedrock) — decides which tool(s) to call and builds args
  - execute_tools     — calls the Java MCP server tools
  - normalize_results — merges tool results back into session_context
  - AnswerComposer    (DSPy/Bedrock) — composes the final user-facing reply

The LLM drives every routing and tool-selection decision.
No hardcoded if/elif step machine.
"""

from __future__ import annotations

import datetime
import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.config import get_settings
from app.dspy_modules import (
    AnswerComposer,
    DrugNameExtractor,
    PharmacyExtractor,
    DrugSelector,
    MultiDrugExtractor,
    IntentClassifier,
    ToolRouter,
    PlanMatcher,
    FollowUpClassifier,
    TransitionComposer,
)
from app.graph.state import AgentState
from app.orchestration.plan_type_gate import get_gate
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_answer_composer: AnswerComposer | None = None
_drug_name_extractor: DrugNameExtractor | None = None
_pharmacy_extractor: PharmacyExtractor | None = None
_drug_selector: DrugSelector | None = None
_multi_drug_extractor: MultiDrugExtractor | None = None
_intent_classifier: IntentClassifier | None = None
_tool_router: ToolRouter | None = None
_plan_matcher: PlanMatcher | None = None
_follow_up_classifier: FollowUpClassifier | None = None
_transition_composer: TransitionComposer | None = None


def _get_transition_composer() -> TransitionComposer:
    global _transition_composer
    if _transition_composer is None:
        _transition_composer = TransitionComposer()
    return _transition_composer


def _t(situation: str, ctx: dict | None = None, extra: str = "") -> str:
    """Shorthand — calls TransitionComposer and returns the LLM-generated message."""
    return _get_transition_composer().forward(
        situation=situation,
        session_context=ctx or {},
        extra_context=extra,
    )


_transition_composer: TransitionComposer | None = None


def _get_transition_composer() -> TransitionComposer:
    global _transition_composer
    if _transition_composer is None:
        _transition_composer = TransitionComposer()
    return _transition_composer


def _t(situation: str, ctx: dict | None = None, extra: str = "") -> str:
    """Shorthand — calls TransitionComposer and returns the LLM-generated message."""
    return _get_transition_composer().forward(
        situation=situation,
        session_context=ctx or {},
        extra_context=extra,
    )


def _get_answer_composer() -> AnswerComposer:
    global _answer_composer
    if _answer_composer is None:
        _answer_composer = AnswerComposer()
    return _answer_composer


def _get_drug_name_extractor() -> DrugNameExtractor:
    global _drug_name_extractor
    if _drug_name_extractor is None:
        _drug_name_extractor = DrugNameExtractor()
    return _drug_name_extractor


def _get_pharmacy_extractor() -> PharmacyExtractor:
    global _pharmacy_extractor
    if _pharmacy_extractor is None:
        _pharmacy_extractor = PharmacyExtractor()
    return _pharmacy_extractor


def _get_drug_selector() -> DrugSelector:
    global _drug_selector
    if _drug_selector is None:
        _drug_selector = DrugSelector()
    return _drug_selector


def _get_multi_drug_extractor() -> MultiDrugExtractor:
    global _multi_drug_extractor
    if _multi_drug_extractor is None:
        _multi_drug_extractor = MultiDrugExtractor()
    return _multi_drug_extractor


def _get_intent_classifier() -> IntentClassifier:
    global _intent_classifier

    if _intent_classifier is None:
        _intent_classifier = IntentClassifier()

    return _intent_classifier


def _get_tool_router() -> ToolRouter:
    global _tool_router

    if _tool_router is None:
        _tool_router = ToolRouter()

    return _tool_router


def _get_plan_matcher() -> PlanMatcher:
    global _plan_matcher

    if _plan_matcher is None:
        _plan_matcher = PlanMatcher()

    return _plan_matcher


def _get_follow_up_classifier() -> FollowUpClassifier:
    global _follow_up_classifier

    if _follow_up_classifier is None:
        _follow_up_classifier = FollowUpClassifier()

    return _follow_up_classifier


SESSION_KEYS = ("serviceType", "drugId", "drugName", "planCode", "planDescription", "year", "pharmacyNpi")

STEP_START = "START"
STEP_PHARMACY_SEARCH = "PHARMACY_SEARCH"
STEP_PHARMACY_PENDING = "PHARMACY_PENDING"
STEP_DRUG_SELECTED = "DRUG_SELECTED"
STEP_DRUG_PENDING = "DRUG_PENDING"
STEP_PLAN_PENDING = "PLAN_PENDING"
STEP_COVERAGE_SHOWN = "COVERAGE_SHOWN"
STEP_AWAITING_GENERIC = "AWAITING_GENERIC"

# ===========================================================================
# HELPERS — pharmacy parameter extraction (DSPy + Bedrock + regex fallback)
# ===========================================================================

# Decision constants used in structured logging
_DECISION_CALL_TOOL = "CALL_TOOL"
_DECISION_ASK_USER = "ASK_USER"


def _extract_pharmacy_params(text: str, ctx: dict | None = None) -> dict:
    """
    Extract zipcode and radius from free-form user text, merging with any
    partial values already stored in session_context from a previous turn.

    Flow:
      1. Run PharmacyExtractor (DSPy → Bedrock + regex fallback) on current input.
      2. Merge with ctx["_pending_zipcode"] / ctx["_pending_radius"] from prior turns.
      3. Apply config default for radius ONLY when DEFAULT_PHARMACY_RADIUS is set in env.
      4. Persist partial results back into ctx so the next turn can continue.
      5. Log extracted values and routing decision.

    Returns:
      {
        "zipcode":  str | "",
        "radius":   int | None,
        "decision": "CALL_TOOL" | "ASK_USER",
        "ask_msg":  str,
      }
    """
    ctx = ctx or {}

    extraction = _get_pharmacy_extractor().forward(user_message=text)
    zipcode: str = extraction.get("zipcode", "")
    radius: int | None = extraction.get("radius")

    # ── Merge with partial values saved from a previous turn ───────────────
    # If this turn only gave us radius, restore the zipcode we saved last turn
    if not zipcode:
        saved_zip = ctx.get("_pending_zipcode", "")
        if saved_zip:
            zipcode = saved_zip
            logger.debug(
                "_extract_pharmacy_params: restored zipcode=%r from session context", zipcode
            )

    # If this turn only gave us a zipcode, restore the radius we saved last turn
    if radius is None:
        saved_radius = ctx.get("_pending_radius")
        if saved_radius is not None:
            radius = int(saved_radius)
            logger.debug(
                "_extract_pharmacy_params: restored radius=%d from session context", radius
            )

    # Apply config-level default radius ONLY if explicitly set in env
    if radius is None:
        cfg_radius = get_settings().default_pharmacy_radius
        if cfg_radius is not None:
            radius = cfg_radius
            logger.debug("_extract_pharmacy_params: radius defaulted from config → %d", radius)

    # ── Structured extraction log ───────────────────────────────────────────
    logger.info(
        "[pharmacy_extract] extracted_zipcode=%r  extracted_radius=%r",
        zipcode, radius,
    )

    # ── Persist whatever we have so the NEXT turn can merge ────────────────
    if zipcode:
        ctx["_pending_zipcode"] = zipcode
    if radius is not None:
        ctx["_pending_radius"] = radius

    # ── Validation & decision ───────────────────────────────────────────────
    if not zipcode and radius is None:
        decision = _DECISION_ASK_USER
        ask_msg = _t("pharmacy_need_both", ctx)
    elif not zipcode:
        decision = _DECISION_ASK_USER
        ask_msg = _t("pharmacy_need_zip", ctx, extra=f"{radius} miles")
    elif radius is None:
        decision = _DECISION_ASK_USER
        ask_msg = _t("pharmacy_need_radius", ctx, extra=zipcode)
    else:
        # Both found — clear pending partials from context, no longer needed
        ctx.pop("_pending_zipcode", None)
        ctx.pop("_pending_radius", None)
        decision = _DECISION_CALL_TOOL
        ask_msg = ""

    logger.info(
        "[pharmacy_extract] decision=%s  zipcode=%r  radius=%r",
        decision, zipcode, radius,
    )

    return {
        "zipcode": zipcode,
        "radius": radius,
        "decision": decision,
        "ask_msg": ask_msg,
    }


def _match_plan_hint(plan_hint: str, plans: list) -> dict | None:
    """Match a free-text plan hint to the best plan using DSPy PlanMatcher."""
    return _get_plan_matcher().forward(plan_hint=plan_hint, plans=plans)


def _parse_drug_name(text: str) -> str:
    """Extract drug name from free-form user text using DSPy DrugNameExtractor."""
    return _get_drug_name_extractor()(user_message=text)


def _is_reset_intent(text: str) -> bool:
    lower = text.lower().strip()
    return lower in {"start over", "reset", "restart"} or "start over" in lower


def _detect_follow_up(text: str, state: AgentState) -> str | None:
    """
    Detect follow-up intent after coverage is shown.
    Uses keyword matching first, then Bedrock LLM for natural-language intents.
    Returns one of: 'generic' | 'brand' | 'different_plan' | 'different_drug' |
                    'new_drug_search' | 'change_type' | None
    """
    lower = text.lower()
    gen_id = state.get("generic_equivalent_drug_id") or ""
    brand_id = state.get("brand_equivalent_drug_id") or ""

    # ── Exact / keyword matching (fast, no LLM cost) ─────────────────────
    if ("generic" in lower) and gen_id:
        return "generic"
    if ("brand" in lower) and brand_id:
        return "brand"
    if any(p in lower for p in ("different plan", "another plan", "other plan", "change plan")):
        return "different_plan"
    if any(p in lower for p in ("different drug", "another drug", "something else", "change drug")):
        return "different_drug"
    if any(p in lower for p in ("change plan type", "switch to", "u65", "o65")):
        return "change_type"

    # ── DSPy-based intent classification for free-text inputs ────────────
    # Catches: "look for adderall 10mg", "find lipitor", "check metformin",
    #          "I want to look up atorvastatin", "search for a different plan", etc.
    return _get_follow_up_classifier().forward(user_message=text)


def _handle_multi_drug_coverage(
        drug_entries: list,  # list of {"name":str,"dosage":str,"prefer_generic":bool} OR plain str
        ctx: dict,
        plan_hint: str = "",  # optional plan name/type extracted from the user's message
) -> str:
    """
    For each drug entry: search → DSPy auto-select (with dosage context) → check_drug_coverage.
    Supports any number of drugs. Dosage and generic preference are used to auto-select the
    correct strength without user intervention.

    drug_entries may be:
      - list of dicts: [{"name":"adderall","dosage":"30mg","prefer_generic":False}, ...]
      - list of plain str (backward compat): ["adderall 30mg", "lipitor 10mg"]

    plan_hint: if provided and ctx has no planCode, tries to match plan by name from get_plans.
    """
    registry = ToolRegistry()
    service_type = ctx.get("serviceType") or "U65"
    pharmacy_npi = get_gate().resolve_pharmacy_npi(ctx)  # gate enforces U65/O65 rules
    year = ctx.get("year") or str(datetime.date.today().year)

    # ── Resolve plan from hint if planCode not yet in context ────────────
    if plan_hint and not ctx.get("planCode"):
        try:
            plans_result = registry.execute("get_plans", {"serviceType": service_type, "year": year})
            matched_plan = next(
                (
                    p for p in plans_result.get("plans", [])
                    if plan_hint.lower() in p.get("planDescription", "").lower()
                ),
                None,
            )
            if matched_plan:
                ctx["planCode"] = matched_plan["planCode"]
                ctx["planDescription"] = matched_plan["planDescription"]
                logger.info("[multi_drug] resolved plan_hint=%r → planCode=%s", plan_hint, ctx["planCode"])
        except Exception as _pe:
            logger.warning("plan_hint resolution failed: %s", _pe)

    plan_desc = ctx.get("planDescription", ctx.get("planCode", "your plan"))
    drug_count = len(drug_entries)
    sections: list[str] = [
        f"Here's the coverage for **{drug_count} drug(s)** on **{plan_desc}**:\n"
        + "─" * 48
    ]

    for drug_entry in drug_entries:
        # drug_entry is either a rich dict or a plain string (backward-compat)
        if isinstance(drug_entry, dict):
            drug_name = drug_entry.get("name", "")
            drug_dosage = drug_entry.get("dosage", "")
            prefer_gen = drug_entry.get("prefer_generic", False)
            # drugId is pre-resolved when the user selected a row from the table
            known_drug_id = str(drug_entry.get("drugId", "")).strip()
            known_drug_name = str(drug_entry.get("drugName", "")).strip()
        else:
            drug_name = str(drug_entry)
            drug_dosage = ""
            prefer_gen = False
            known_drug_id = ""
            known_drug_name = ""

        display_label = known_drug_name or drug_name
        display_dosage = drug_dosage
        sections.append(
            f"\n### 💊 {display_label.upper()}" + (f" — {display_dosage}" if display_dosage else "")
        )

        # ── Fast path: drugId already known from table row selection ──────
        # Skip search + DSPy entirely — the user already picked the exact drug.
        if known_drug_id:
            drug_id = known_drug_id
            drug_label = known_drug_name or drug_name
            drug_desc = drug_label
            logger.info("[multi_drug] using pre-selected drugId=%s name=%s", drug_id, drug_label)
            sections.append(f"**Selected:** {drug_desc}")

        else:
            # ── Step 1: Search ────────────────────────────────────────────
            try:
                search_result = registry.execute(
                    "search_drugs",
                    {"name": drug_name, "serviceType": service_type},
                )
            except Exception as exc:
                logger.warning("Multi-drug search failed for %r: %s", drug_name, exc)
                sections.append(f"❌ Search failed: {exc}")
                continue

            drugs = search_result.get("drugs", [])
            if not drugs:
                sections.append(f"❌ No drugs found matching **{drug_name}**.")
                continue

            # ── Step 2: DSPy auto-select (with dosage context) ────────────
            drug_query = drug_name
            if drug_dosage:
                drug_query = f"{drug_name} {drug_dosage}"
            if prefer_gen:
                drug_query = f"generic {drug_query}"

            selection = _get_drug_selector().forward(user_query=drug_query, drugs=drugs)

            if selection["confidence"] == "high" and selection["selected_value"]:
                val = selection["selected_value"]
                parts = val.split("|", 1)
                drug_id = parts[0].strip()
                drug_label = parts[1].strip() if len(parts) > 1 else drug_name
            else:
                # Low or no confidence — always fall back to drugs[0].
                # Never skip coverage: the user explicitly asked for this drug.
                first = drugs[0]
                drug_id = str(first.get("drugId", ""))
                drug_label = first.get("drugName", drug_name)
                logger.info(
                    "[multi_drug] low confidence for %r — falling back to first result: %s",
                    drug_name, drug_label,
                )

            # Resolve full description from the returned list
            drug_desc = next(
                (d.get("drugDescription", drug_label) for d in drugs
                 if str(d.get("drugId", "")) == drug_id),
                drug_label,
            )
            sections.append(f"**Matched:** {drug_desc}  _(reason: {selection.get('reason', 'best match')})_")

        # ── Step 3: Check coverage ────────────────────────────────────────
        try:
            cov = registry.execute(
                "check_drug_coverage",
                {
                    "drugId": drug_id,
                    "planCode": ctx.get("planCode", ""),
                    "year": year,
                    "serviceType": service_type,
                    "pharmacyNpi": pharmacy_npi,
                },
            )
        except Exception as exc:
            logger.warning("Multi-drug coverage check failed for %r: %s", drug_name, exc)
            sections.append(f"❌ Coverage check failed: {exc}")
            continue

        if not cov.get("found"):
            sections.append(
                "⚠️ Coverage information not found. "
                "Please contact Member Services for assistance."
            )
            continue

        # ── Step 4: Format coverage result ────────────────────────────────
        sections.append(f"**Coverage:** {cov.get('coverageDisplay', 'N/A')}")

        um = cov.get("utilizationManagement") or {}
        if um.get("priorAuthorizationRequired"):
            sections.append("⚠️ **Prior Authorization Required**")
        if um.get("stepTherapyRequired"):
            sections.append("⚠️ **Step Therapy Required**")
        if um.get("quantityLimitsApply"):
            sections.append(f"📦 **Quantity Limits:** {um.get('quantityLimitDetail', 'Yes')}")

        pricing = cov.get("planPricing") or {}
        post = pricing.get("postDeductable") or {}
        if post.get("available"):
            sections.append(f"💰 **Est. Cost (30-day):** **${post.get('totalPatientCost', 0):.2f}**")

        note = cov.get("pricingNote", "")
        if note:
            sections.append(f"_{note}_")

        sections.append("─" * 48)

    sections.append(COVERAGE_DISCLAIMER)
    sections.append("\nWould you like to check a different plan or look up another drug?")
    return "\n".join(sections)


# ===========================================================================
# HELPERS — UI options builders
# ===========================================================================

PLAN_TYPE_OPTIONS = [
    {"label": "Individual / Under-65 (U65)", "value": "U65"},
    {"label": "Medicare / Over-65 (O65)", "value": "O65"},
]

# COVERAGE_DISCLAIMER removed — the LLM (AnswerComposer / ComposeAnswerSignature)
# explains coverage display terms as part of the "coverage" response_type reply.

FOLLOW_UP_ALWAYS = [
    {"label": "Check a different plan", "value": "different plan"},
    {"label": "Look up a different drug", "value": "different drug"},
    {"label": "Start over", "value": "start over"},
]


def _build_pharmacy_options(pharmacies: list) -> list[dict]:
    opts = []
    for i, p in enumerate(pharmacies[:8]):
        opts.append(
            {"label": f"{i + 1}. {p.get('name', '')} — {p.get('address', '')}", "value": p.get("pharmacyNpi", "")})
    return opts


def _build_drug_options(drugs: list) -> list[dict]:
    opts = []
    for i, d in enumerate(drugs[:10]):
        label = f"{i + 1}. {d.get('drugName', '')}"
        if d.get("isGeneric"):
            label += " (Generic)"
        if d.get("drugDescription"):
            label += f" — {d.get('drugDescription')}"
        opts.append({"label": label, "value": f"{d.get('drugId', '')}|{d.get('drugName', '')}"})
    return opts


def _build_plan_options(plans: list) -> list[dict]:
    opts = []
    for i, p in enumerate(plans[:12]):
        opts.append({"label": f"{i + 1}. {p.get('planDescription', '')}",
                     "value": f"{p.get('planCode', '')}|{p.get('planDescription', '')}"})
    return opts


def _build_follow_up_options(state: AgentState, suppress_alt: bool = False) -> list[dict]:
    """
    Build follow-up quick-reply buttons.
    suppress_alt=True skips brand/generic buttons (used after multi-drug coverage results).
    """
    opts = []
    if not suppress_alt and not state.get("alternative_already_checked"):
        gen_id = state.get("generic_equivalent_drug_id")
        gen_name = state.get("generic_equivalent_drug_name", "")
        brand_id = state.get("brand_equivalent_drug_id")
        brand_name = state.get("brand_equivalent_drug_name", "")
        if gen_id:
            opts.append({"label": f"Check generic: {gen_name}", "value": "check generic"})
        elif brand_id:
            opts.append({"label": f"Check brand: {brand_name}", "value": "check brand"})
    opts.extend(FOLLOW_UP_ALWAYS)
    return opts


def _build_multi_drug_table(drug_groups: list[dict]) -> tuple[str, list[dict]]:
    """
    Build a plain numbered list of drug results grouped by drug name.
    Each entry is globally numbered so the user can reply with e.g. "1, 5, 8".

    Uses plain text formatting (no markdown pipe tables) for compatibility
    with chat UIs that don't render markdown tables.

    Args:
        drug_groups: list of {"drug_name": str, "dosage": str,
                               "prefer_generic": bool, "drugs": list[dict]}

    Returns:
        (display_text, flat_options_list)
        flat_options_list: [{"label": str, "value": "rowNum|drugId|drugName|origName|dosage"}, ...]
        — stored in pending_drug_list for row-number resolution on the next turn.
    """
    lines: list[str] = []
    options: list[dict] = []
    row = 1

    for group in drug_groups:
        orig_name = group["drug_name"]
        orig_dosage = group.get("dosage", "")
        drugs = group.get("drugs", [])

        # Group header — bold, uppercase
        header = orig_name.upper() + (f" {orig_dosage}" if orig_dosage else "")
        lines.append(f"\n**{header}**")

        if not drugs:
            lines.append("  ❌ No results found — check spelling.")
            continue

        for d in drugs[:10]:
            desc = d.get("drugDescription", "")
            name = d.get("drugName", "")
            is_gen = d.get("isGeneric", False)
            drug_id = str(d.get("drugId", ""))

            # Pull strength from description (e.g. "30 MG", "10MG")
            strength_match = re.search(r'\b\d+(?:\.\d+)?\s*(?:MG|MCG|ML|G)\b', desc, re.IGNORECASE)
            strength = strength_match.group(0) if strength_match else ""

            # Pull form from description
            form_match = re.search(
                r'\b(Oral Tablet|Oral Capsule Extended Release|Oral Capsule|'
                r'Injection|Patch|Cream|Solution|Suspension|Inhaler)\b',
                desc, re.IGNORECASE,
            )
            form = form_match.group(0) if form_match else ""

            # Build compact label: "#. Name  Form  Strength  (Generic)"
            parts = [p for p in [name, form, strength] if p]
            label_parts = " — ".join(parts) if parts else name
            gen_tag = "  *(Generic)*" if is_gen else ""
            lines.append(f"  **{row}.** {label_parts}{gen_tag}")

            # option value encodes all data needed to resolve on the next turn
            opt_value = f"{row}|{drug_id}|{name}|{orig_name}|{orig_dosage}"
            options.append({"label": f"{row}. {name} — {desc}", "value": opt_value})
            row += 1

    return "\n".join(lines), options


def _is_covered_as_alternate(coverage_display: str) -> bool:
    """
    Return True when the plan has already resolved the searched drug to its
    alternate form (brand dispensed as generic, or generic dispensed as brand).

    In these cases the API is already returning coverage for the substitute —
    there is no point offering to "check the generic/brand alternative" because
    that IS the result being shown.

    Matches (case-insensitive):
      • "covered as generic"  — brand drug not covered; generic equivalent used
      • "covered as brand"    — generic drug not covered; brand equivalent used
    """
    lower = (coverage_display or "").lower()
    return "covered as generic" in lower or "covered as brand" in lower


def _build_coverage_reply(data: dict, drug_name: str, plan_desc: str, is_branded: bool, alt_checked: bool) -> str:
    sb = [f"Here's the coverage for **{drug_name}** on **{plan_desc}**:\n"]
    coverage_display = data.get("coverageDisplay", "Not available")
    sb.append(f"**Coverage:** {coverage_display}")
    um = data.get("utilizationManagement")
    if um:
        if um.get("priorAuthorizationRequired"):
            sb.append("⚠️ **Prior Authorization Required**")
        if um.get("stepTherapyRequired"):
            sb.append("⚠️ **Step Therapy Required**")
        if um.get("quantityLimitsApply"):
            detail = um.get("quantityLimitDetail", "")
            sb.append(f"📦 **Quantity Limits:** {detail or 'Yes'}")
    pricing = data.get("planPricing")
    if pricing:
        sb.append("\n**Estimated Cost (30-day supply):**")
        post = pricing.get("postDeductable", {})
        if post.get("available"):
            sb.append(f"• After deductible: **${post.get('totalPatientCost', 0):.2f}**")
    note = data.get("pricingNote", "")
    if note:
        sb.append(f"_{note}_")
    # Do NOT suggest searching the alternate when the plan already resolved the
    # drug to its generic/brand substitute ("Covered as Generic / Covered as Brand").
    if not alt_checked and not _is_covered_as_alternate(coverage_display):
        if is_branded:
            gen = data.get("genericEquivalent", {})
            if gen.get("available"):
                sb.append(f"\n💊 Generic available: **{gen.get('drugName')}**. Check its coverage?")
        else:
            brand = data.get("brandEquivalent", {})
            if brand.get("available"):
                sb.append(f"\n💊 Brand version available: **{brand.get('drugName')}**. Check its coverage?")
    sb.append(COVERAGE_DISCLAIMER)
    return "\n".join(sb)


# ===========================================================================
# HELPER — reset
# ===========================================================================

def _do_reset(state: AgentState) -> dict[str, Any]:
    reply = _t("reset")
    return {
        "session_context": {},
        "conversation_step": STEP_START,
        "pending_pharmacy_list": [],
        "pending_drug_list": [],
        "pending_plan_list": [],
        "generic_equivalent_drug_id": None,
        "generic_equivalent_drug_name": None,
        "brand_equivalent_drug_id": None,
        "brand_equivalent_drug_name": None,
        "original_drug_is_branded": False,
        "alternative_already_checked": False,
        "is_multi_drug_session": False,
        "pending_multi_drug_entries": [],
        "selected_tool_calls": [],
        "tool_results": [],
        "tool_errors": [],
        "response_options": PLAN_TYPE_OPTIONS,
        "answer": reply,
        "intent": "session_start",
        "intent_reasoning": "Reset requested",
        "suggested_next_steps": "",
        "steps_executed": state.get("steps_executed", []) + ["reset"],
        "messages": [AIMessage(content=reply)],
    }


# ===========================================================================
# NODE 1 — orchestrate  (replaces classify_intent + route_tools)
# ===========================================================================

def orchestrate(state: AgentState) -> dict[str, Any]:
    q = state.get("question", "").strip()
    ctx = dict(state.get("session_context", {}))

    logger.info("[orchestrate] q=%r  ctx_keys=%s", q, list(ctx.keys()))

    # Hard reset — no LLM needed
    if _is_reset_intent(q):
        return _do_reset(state)

    # ── Inject equivalent drug IDs into ctx so ToolRouter LLM can use them ─
    # These live in state (not session_context), but the LLM needs them to
    # build a check_drug_coverage call when the user explicitly asks to check
    # the generic or brand equivalent (e.g. "check the generic for me").
    if state.get("generic_equivalent_drug_id"):
        ctx["generic_equivalent_drug_id"] = state["generic_equivalent_drug_id"]
        ctx["generic_equivalent_drug_name"] = state.get("generic_equivalent_drug_name", "")
    if state.get("brand_equivalent_drug_id"):
        ctx["brand_equivalent_drug_id"] = state["brand_equivalent_drug_id"]
        ctx["brand_equivalent_drug_name"] = state.get("brand_equivalent_drug_name", "")

    # ── Step 0: Structured-input context enrichment ────────────────────────
    # Parse values from UI-formatted inputs and store them in ctx BEFORE
    # the LLM is called.  This is not routing — it is value extraction.
    # The LLM sees the enriched ctx and routes correctly.

    # A) Pharmacy NPI selection (10-digit number sent by UI when user picks a pharmacy)
    #    Only applies when U65 and no NPI stored yet.
    if re.match(r'^\d{10}$', q) and ctx.get("serviceType") == "U65" and not ctx.get("pharmacyNpi"):
        ctx["pharmacyNpi"] = q
        logger.info("[orchestrate] pharmacyNpi stored from UI selection: %s", q)

    # B) Pipe-format drug selection: "drugId|drugName"  (e.g. "58151-0155-77|LIPITOR")
    #    Store drugId + drugName so the LLM sees them in ctx and routes to get_plans.
    _pipe_q = re.match(r'^([\w\-\.]+)\|(.+)$', q)
    if _pipe_q and not ctx.get("drugId"):
        _pid, _pname = _pipe_q.group(1).strip(), _pipe_q.group(2).strip()
        if re.search(r'\d', _pid):  # left side contains a digit → it's a drug ID
            ctx["drugId"] = _pid
            ctx["drugName"] = _pname
            logger.info("[orchestrate] drugId/drugName stored from pipe selection: %s | %s", _pid, _pname)

    # ── Step 1: LLM classifies intent ─────────────────────────────────────
    intent_result = _get_intent_classifier()(
        question=q,
        session_context=ctx,
    )
    intent = intent_result.intent
    reasoning = intent_result.reasoning
    logger.info("[orchestrate] LLM intent=%s  reason=%s", intent, reasoning)

    # ── Pharmacy re-search: clear stale pharmacyNpi so ToolRouter always calls find_pharmacy ──
    # When intent = pharmacy_search but pharmacyNpi is already in session, the ToolRouter LLM
    # would skip find_pharmacy (its rules say "only call when NPI is missing").
    # Clearing it here is the deterministic backstop: the LLM sees no NPI → correctly routes.
    if intent == "pharmacy_search" and ctx.get("pharmacyNpi"):
        logger.info(
            "[orchestrate] pharmacy_search with existing pharmacyNpi=%s — clearing for re-search",
            ctx["pharmacyNpi"],
        )
        ctx.pop("pharmacyNpi", None)

    # ── Step 2: LLM routes all tool calls ─────────────────────────────────
    # Every routing decision is made by a DSPy/LLM module — no hardcoded logic.
    #
    #   drug_search intent  → MultiDrugExtractor (DSPy/LLM):
    #       purpose-built to parse drug names + dosages from free text without
    #       contaminating the name with dosage strings or connector words.
    #
    #   all other intents   → ToolRouter (DSPy/LLM):
    #       handles session_start, pharmacy_search, plan_lookup, coverage_check,
    #       pipe-format selections (drugId|name, planCode|desc), general_query.
    #       The LLM sees the full session_context and decides which tool + args.
    direct_reply = ""
    direct_options: list[dict] = []
    calls: list[dict] = []

    # ── Placeholder words that are NOT real drug names ─────────────────────
    # When MultiDrugExtractor runs on a contextual phrase like "look for its
    # generic drug", the regex fallback may extract "its drug" or "generic drug"
    # literally. These tokens are pronouns/descriptors, not drug names.
    _PLACEHOLDER_TOKENS = frozenset({
        "its", "the", "a", "an", "this", "that", "drug", "generic", "brand",
        "medication", "medicine", "pill", "equivalent", "alternative", "version",
        "it", "one", "same", "above", "current",
    })

    def _is_placeholder_name(name: str) -> bool:
        """Return True if every word in name is a non-drug placeholder token."""
        words = {w.strip().lower() for w in name.split() if w.strip()}
        return bool(words) and words.issubset(_PLACEHOLDER_TOKENS)

    if intent == "drug_search":
        rich = _get_multi_drug_extractor().forward_rich(user_message=q)
        drug_entries = rich.get("drugs", [])
        plan_hint = rich.get("plan_hint", "")
        if plan_hint:
            ctx["_plan_hint"] = plan_hint

        # ── Guard: filter out placeholder names before calling search_drugs ──
        # If MultiDrugExtractor returned only placeholder tokens (e.g. "its drug",
        # "generic drug") AND a known equivalent exists in state, redirect to
        # coverage_check so the ToolRouter can use the correct equivalent drugId.
        real_drug_entries = [
            d for d in drug_entries
            if d.get("name") and not _is_placeholder_name(d["name"])
        ]
        if not real_drug_entries and drug_entries:
            has_generic_eq = bool(state.get("generic_equivalent_drug_id"))
            has_brand_eq = bool(state.get("brand_equivalent_drug_id"))
            if has_generic_eq or has_brand_eq:
                logger.info(
                    "[orchestrate] drug_search extracted only placeholder name(s) %s "
                    "with known equivalent in state — redirecting to coverage_check",
                    [d["name"] for d in drug_entries],
                )
                intent = "coverage_check"
                calls = _get_tool_router()(intent=intent, question=q, session_context=ctx)
                logger.info("[orchestrate] ToolRouter [intent=%s redirected]: %s", intent, calls)
            else:
                real_drug_entries = drug_entries  # no equivalent known — let search proceed and fail gracefully
        drug_entries = real_drug_entries

        if drug_entries:
            svc = ctx.get("serviceType", "U65")
            calls = [
                {"tool": "search_drugs", "args": {"name": d["name"], "serviceType": svc}}
                for d in drug_entries if d.get("name")
            ]
            ctx["_drug_dosages"] = {d["name"]: d.get("dosage", "") for d in drug_entries}
            logger.info("[orchestrate] drug_search → MultiDrugExtractor: %s  dosages=%s",
                        calls, ctx["_drug_dosages"])
        else:
            # No drug name extracted — could be a follow-up ("check another drug")
            # or a session-expired situation.
            if not ctx.get("serviceType"):
                # Session expired — restart gracefully, explain why
                direct_reply = _t("session_expired_drug_search", ctx)
                direct_options = PLAN_TYPE_OPTIONS
            else:
                # Session alive — just need the drug name
                direct_reply = _t("ask_drug_name", ctx)

    else:
        # ToolRouter (DSPy/LLM) handles everything else.
        # It receives intent + question + full session_context and returns tool calls.
        calls = _get_tool_router()(intent=intent, question=q, session_context=ctx)
        logger.info("[orchestrate] ToolRouter [intent=%s]: %s", intent, calls)

    if not calls and not direct_reply:
        if not ctx.get("serviceType"):
            # Generic session-expired / fresh-start fallback
            direct_reply = _t("no_session_fallback", ctx)
            direct_options = PLAN_TYPE_OPTIONS

    # ── Return orchestrate result ──────────────────────────────────────────
    # LLM (IntentClassifier + ToolRouter) handled all routing above.
    # ── All routing done by LLM above — dead legacy code below is skipped ──
    if False:  # pragma: no cover — entire block is unreachable dead code
        npi = q.strip()
        if re.match(r"^\d{10}$", npi):
            ctx["pharmacyNpi"] = npi
        row_nums = re.findall(r'\b(\d+)\b', q)
        pending_drug_opts = state.get("pending_drug_list") or []

        if is_multi_drug and pending_drug_opts and row_nums and not re.search(r'[a-zA-Z]', q):
            # User replied with row numbers — resolve by matching the encoded
            # row number in the value string (format: "rowNum|drugId|drugName|origName|dosage")
            # Build a lookup dict: row_num_str → opt dict
            row_lookup: dict[str, dict] = {}
            for opt in pending_drug_opts:
                opt_value = opt.get("value", "")
                first_seg = opt_value.split("|")[0]
                if first_seg.isdigit():
                    row_lookup[first_seg] = opt

            selected_entries: list[dict] = []
            for rnum in row_nums:
                opt = row_lookup.get(rnum)
                if not opt:
                    continue
                opt_value = opt.get("value", "")
                parts_v = opt_value.split("|")
                if len(parts_v) >= 3:
                    selected_entries.append({
                        "name": parts_v[3] if len(parts_v) > 3 else parts_v[2],
                        "dosage": parts_v[4] if len(parts_v) > 4 else "",
                        "prefer_generic": False,
                        "drugId": parts_v[1],
                        "drugName": parts_v[2],
                    })

            if selected_entries:
                logger.info("[multi_drug] user selected %d drug(s): %s",
                            len(selected_entries), [e["drugName"] for e in selected_entries])
                if ctx.get("planCode"):
                    # Plan already known → go straight to coverage
                    combined = _handle_multi_drug_coverage(selected_entries, ctx)
                    next_step = STEP_COVERAGE_SHOWN
                    direct_reply = combined
                    is_multi_drug = True
                    direct_options = _build_follow_up_options(state, suppress_alt=True)
                else:
                    # Need plan → store selected drugs and fetch plans
                    pending_multi = selected_entries
                    year = ctx.get("year") or str(datetime.date.today().year)
                    calls = [{"tool": "get_plans", "args": {
                        "serviceType": ctx.get("serviceType", "U65"),
                        "year": year,
                    }}]
                    next_step = STEP_PLAN_PENDING
            else:
                direct_reply = "I couldn't match those numbers to the drug list. Please select row numbers from the table above."
                direct_options = pending_drug_opts

        # ── Case B: single drug selected via drugId|drugName value ──────────
        elif "|" in q and not is_multi_drug:
            parts = q.split("|", 1)
            ctx["drugId"] = parts[0].strip()
            ctx["drugName"] = parts[1].strip()
            year = ctx.get("year") or str(datetime.date.today().year)
            service_type_b = ctx.get("serviceType", "U65")
            if ctx.get("planCode"):
                # Plan already known — skip plan selection, go straight to coverage
                pharmacy_npi_b = get_gate().resolve_pharmacy_npi(ctx)
                logger.info(
                    "[drug_select] planCode already in ctx (%s) — skipping get_plans, calling check_drug_coverage",
                    ctx["planCode"],
                )
                calls = [{"tool": "check_drug_coverage", "args": {
                    "drugId": ctx["drugId"],
                    "planCode": ctx["planCode"],
                    "year": year,
                    "serviceType": service_type_b,
                    "pharmacyNpi": pharmacy_npi_b,
                }}]
                next_step = STEP_COVERAGE_SHOWN
            else:
                calls = [{"tool": "get_plans", "args": {"serviceType": service_type_b, "year": year}}]

        else:
            # ── Multi-drug detection ────────────────────────────────────────
            rich_result = _get_multi_drug_extractor().forward_rich(user_message=q)
            multi_entries = rich_result.get("drugs", [])
            plan_hint_val = rich_result.get("plan_hint", "")
            multi_names = [d["name"] for d in multi_entries]

            if len(multi_entries) >= 2:
                logger.info("[multi_drug] %d drugs in DRUG step: %s  plan_hint=%r",
                            len(multi_entries), multi_names, plan_hint_val)
                is_multi_drug = True

                if ctx.get("planCode") or plan_hint_val:
                    # Plan known or hinted → immediately run coverage for all
                    combined = _handle_multi_drug_coverage(multi_entries, ctx, plan_hint=plan_hint_val)
                    next_step = STEP_COVERAGE_SHOWN
                    direct_reply = combined
                    direct_options = _build_follow_up_options(state, suppress_alt=True)
                else:
                    # No plan yet → search all drugs, build table, let user select rows
                    drug_groups: list[dict] = []
                    for entry in multi_entries:
                        dname = entry.get("name", "")
                        ddosage = entry.get("dosage", "")
                        try:
                            sr = ToolRegistry().execute("search_drugs", {
                                "name": dname,
                                "serviceType": ctx.get("serviceType", "U65"),
                            })
                            drugs_found = sr.get("drugs", [])
                            drug_groups.append({
                                "drug_name": dname,
                                "dosage": ddosage,
                                "prefer_generic": entry.get("prefer_generic", False),
                                "drugs": drugs_found,
                            })
                        except Exception as _e:
                            logger.warning("Search failed for %r: %s", dname, _e)
                            drug_groups.append({
                                "drug_name": dname,
                                "dosage": ddosage,
                                "prefer_generic": False,
                                "drugs": [],
                            })

                    list_text, all_opts = _build_multi_drug_table(drug_groups)
                    total_rows = len(all_opts)
                    intro = (
                            _t(
                                "multi_drug_table_intro",
                                ctx,
                                extra=f"drug_count={len(multi_entries)} total_rows={total_rows}",
                            )
                            + "\n" + list_text
                    )
                    pending_drug = all_opts  # stored for row-number resolution
                    pending_multi = []  # populated once user picks rows
                    next_step = STEP_DRUG_PENDING
                    direct_reply = intro
                    # Send all_opts so the frontend can render the checkable table.
                    # The isDrugSelectionOpts() detector in index.html keys on the
                    # "rowNum|drugId|drugName|origName|dosage" value format — it will
                    # render a checkbox table, NOT loose pill buttons.
                    direct_options = all_opts

            else:
                # ── Single drug: existing logic ─────────────────────────────
                is_multi_drug = False
                drug_name = _parse_drug_name(q)
                if drug_name:
                    # Preserve plan_hint extracted by forward_rich so normalize_results
                    # can auto-select the plan without showing the full list to the user.
                    if plan_hint_val:
                        ctx["_plan_hint"] = plan_hint_val
                        logger.info("[single_drug] plan_hint stored: %r", plan_hint_val)
                    calls = [{"tool": "search_drugs",
                              "args": {"name": drug_name, "serviceType": ctx.get("serviceType", "U65")}}]
                    next_step = STEP_DRUG_PENDING
                else:
                    direct_reply = _t("drug_name_required", ctx)

    if False:  # DEAD — remove this block; LLM routing handles everything above
        if "|" in q:
            parts = q.split("|", 1)
            ctx["planCode"] = parts[0].strip()
            ctx["planDescription"] = parts[1].strip()
        else:
            # Free-text input (e.g. "plans please", "BCBS") — try to fuzzy-match
            # against the saved plan list. If nothing matches, re-show the list.
            pending_plan_opts = state.get("pending_plan_list") or []
            raw_plans = []
            for opt in pending_plan_opts:
                v = opt.get("value", "")
                if "|" in v:
                    pc, pd = v.split("|", 1)
                    raw_plans.append({"planCode": pc.strip(), "planDescription": pd.strip()})

            matched = _match_plan_hint(q, raw_plans) if raw_plans else None
            if matched:
                ctx["planCode"] = matched["planCode"]
                ctx["planDescription"] = matched["planDescription"]
                logger.info(
                    "[PLAN_PENDING] free-text %r matched → planCode=%s planDesc=%s",
                    q, ctx["planCode"], ctx["planDescription"],
                )
            else:
                logger.info("[PLAN_PENDING] free-text %r did not match any plan — re-showing list", q)
                return {
                    "session_context": ctx,
                    "conversation_step": STEP_PLAN_PENDING,
                    "selected_tool_calls": [],
                    "is_multi_drug_session": is_multi_drug,
                    "pending_multi_drug_entries": pending_multi,
                    "pending_drug_list": pending_drug,
                    "pending_plan_list": pending_plan_opts,
                    "intent": step,
                    "intent_reasoning": "unrecognised plan text — re-showing plan list",
                    "answer": _t("plan_selection_unrecognised", ctx),
                    "response_options": pending_plan_opts,
                    "steps_executed": state.get("steps_executed", []) + ["orchestrate"],
                    "messages": [HumanMessage(content=q)] if q else [],
                }

        service_type = ctx.get("serviceType") or "U65"
        pharmacy_npi = get_gate().resolve_pharmacy_npi(ctx)

        if is_multi_drug and pending_multi:
            # ── Multi-drug: run coverage for all selected drugs at once ──────
            combined = _handle_multi_drug_coverage(pending_multi, ctx)
            next_step = STEP_COVERAGE_SHOWN
            direct_reply = combined
            # Keep pending_multi intact — needed if user clicks "different plan" again
            direct_options = _build_follow_up_options(state, suppress_alt=True)

        elif is_multi_drug and not pending_multi:
            # ── Multi-drug session but pending_multi was lost — rebuild from ctx ──
            # Safety net: pending_multi_drug_entries should always be populated when
            # is_multi_drug=True, but if it was cleared (e.g. old session state),
            # fall back to whatever single drug is known in ctx rather than silently
            # dropping to single-drug coverage without warning.
            logger.warning("[PLAN_PENDING] is_multi_drug=True but pending_multi empty — rebuilding from ctx")
            drug_id = ctx.get("drugId", "").strip()
            drug_name = ctx.get("drugName", "").strip()
            if drug_id and drug_name:
                rebuilt = [{"name": drug_name, "dosage": "", "prefer_generic": False,
                            "drugId": drug_id, "drugName": drug_name}]
                combined = _handle_multi_drug_coverage(rebuilt, ctx)
                next_step = STEP_COVERAGE_SHOWN
                direct_reply = combined
                pending_multi = rebuilt  # restore so next "different plan" works
                direct_options = _build_follow_up_options(state, suppress_alt=True)
            else:
                next_step = STEP_DRUG_SELECTED
                direct_reply = _t("ask_drug_name_for_plan", ctx)
                direct_options = []

        elif ctx.get("drugId", "").strip():
            # ── Single drug with known drugId: normal coverage check ──────────
            calls = [{"tool": "check_drug_coverage", "args": {
                "drugId": ctx.get("drugId", ""),
                "planCode": ctx.get("planCode", ""),
                "year": ctx.get("year", str(datetime.date.today().year)),
                "serviceType": service_type,
                "pharmacyNpi": pharmacy_npi,
            }}]
            next_step = STEP_COVERAGE_SHOWN

        else:
            # ── drugId missing — ask user to re-select ────────────────────────
            logger.warning("[PLAN_PENDING] drugId missing and no pending_multi — redirecting to drug selection")
            next_step = STEP_DRUG_SELECTED
            direct_reply = _t("ask_drug_name_for_plan", ctx)
            direct_options = []

    elif False:  # DEAD — was STEP_COVERAGE_SHOWN; LLM routing handles everything
        follow = _detect_follow_up(q, state)
        service_type = ctx.get("serviceType") or "U65"
        pharmacy_npi = get_gate().resolve_pharmacy_npi(ctx)

        # ── Multi-drug detection on follow-up (new multi-drug request) ───────
        if ctx.get("planCode") and follow not in ("generic", "brand", "different_plan", "change_type"):
            rich_result2 = _get_multi_drug_extractor().forward_rich(user_message=q)
            multi_entries2 = rich_result2.get("drugs", [])
            plan_hint2 = rich_result2.get("plan_hint", "")
            multi_names2 = [d["name"] for d in multi_entries2]
            if len(multi_entries2) >= 2:
                logger.info("[multi_drug] detected %d drugs: %s  plan_hint=%r",
                            len(multi_entries2), multi_names2, plan_hint2)
                combined = _handle_multi_drug_coverage(multi_entries2, ctx, plan_hint=plan_hint2)
                next_step = STEP_COVERAGE_SHOWN
                direct_reply = combined
                direct_options = _build_follow_up_options(state, suppress_alt=True)
                # Convert the resolved drug entries into the pending_multi format so
                # "look for another plan for the above drugs" can re-run them correctly.
                resolved_multi = [
                    {"name": d.get("name", ""), "dosage": d.get("dosage", ""),
                     "prefer_generic": d.get("prefer_generic", False),
                     "drugId": d.get("drugId", ""), "drugName": d.get("drugName", "")}
                    for d in multi_entries2
                ]
                return {
                    "session_context": ctx,
                    "conversation_step": next_step,
                    "selected_tool_calls": [],
                    "is_multi_drug_session": True,
                    "pending_multi_drug_entries": resolved_multi,
                    "intent": "multi_drug_coverage",
                    "intent_reasoning": f"multi-drug: {multi_names2}",
                    "answer": direct_reply,
                    "response_options": direct_options,
                    "steps_executed": state.get("steps_executed", []) + ["orchestrate_multi_drug"],
                    "messages": [HumanMessage(content=q)] if q else [],
                }

        # ── Route on classified follow-up intent ──────────────────────────
        if not is_multi_drug and follow in ("generic", "brand"):
            # ── Generic / brand swap (single-drug session only) ───────────
            alt_id = state.get("generic_equivalent_drug_id") if follow == "generic" else state.get(
                "brand_equivalent_drug_id")
            alt_name = state.get("generic_equivalent_drug_name") if follow == "generic" else state.get(
                "brand_equivalent_drug_name")
            ctx["drugId"] = alt_id or ""
            ctx["drugName"] = alt_name or ""
            calls = [{"tool": "check_drug_coverage", "args": {
                "drugId": alt_id or "",
                "planCode": ctx.get("planCode", ""),
                "year": ctx.get("year", str(datetime.date.today().year)),
                "serviceType": service_type,
                "pharmacyNpi": pharmacy_npi,
            }}]
            next_step = STEP_COVERAGE_SHOWN

        elif follow == "new_drug_search":
            # ── User asked to look up a new drug (free-text, LLM detected) ─
            # Extract drug(s) from the message using DSPy + Bedrock
            rich = _get_multi_drug_extractor().forward_rich(user_message=q)
            extracted = rich.get("drugs", [])

            # Clear previous drug & plan so the workflow re-runs cleanly
            ctx.pop("drugId", None)
            ctx.pop("drugName", None)
            is_multi_drug = False
            pending_multi = []

            if len(extracted) >= 2:
                # Multiple drugs → re-enter multi-drug flow
                is_multi_drug = True
                if ctx.get("planCode"):
                    combined = _handle_multi_drug_coverage(extracted, ctx, plan_hint=rich.get("plan_hint", ""))
                    next_step = STEP_COVERAGE_SHOWN
                    direct_reply = combined
                    direct_options = _build_follow_up_options(state, suppress_alt=True)
                else:
                    # Need plan selection — search all drugs, show table
                    next_step = STEP_DRUG_SELECTED
                    direct_reply = _t("multi_drug_search_expired", ctx)
            elif len(extracted) == 1:
                # Single drug → search it; pass full user message so DSPy
                # auto-selection gets the dosage/form qualifier
                drug_name_extracted = extracted[0].get("name", "")
                if drug_name_extracted:
                    calls = [{"tool": "search_drugs", "args": {
                        "name": drug_name_extracted,
                        "serviceType": ctx.get("serviceType", "U65"),
                    }}]
                    next_step = STEP_DRUG_PENDING
                    logger.info("[follow_up] new_drug_search → search_drugs name=%r", drug_name_extracted)
                else:
                    direct_reply = _t("ask_drug_name", ctx)
                    direct_options = _build_follow_up_options(state, suppress_alt=is_multi_drug)
            else:
                # LLM said new_drug_search but couldn't extract a name
                direct_reply = _t("drug_name_required", ctx)
                next_step = STEP_DRUG_SELECTED
                direct_options = []

        elif follow == "different_plan":
            # ── Check same drug(s) on a different plan ────────────────────
            # Clear only the plan — preserve drug selection (single or multi).
            # is_multi_drug and pending_multi are intentionally kept so that
            # STEP_PLAN_PENDING can re-run coverage for the same drugs on the
            # new plan without asking the user to re-select.
            ctx.pop("planCode", None)
            ctx.pop("planDescription", None)
            year = ctx.get("year") or str(datetime.date.today().year)
            calls = [{"tool": "get_plans", "args": {"serviceType": service_type, "year": year}}]

        elif follow == "different_drug":
            # ── Start fresh drug lookup ───────────────────────────────────
            ctx.pop("drugId", None)
            ctx.pop("drugName", None)
            ctx.pop("planCode", None)
            ctx.pop("planDescription", None)
            is_multi_drug = False
            pending_multi = []
            next_step = STEP_DRUG_SELECTED
            direct_reply = _t("different_drug", ctx)

        elif follow == "change_type":
            return _do_reset(state)

        else:
            # ── Nothing matched — genuine unknown input ────────────────────
            direct_reply = _t("unknown_input", ctx)
            direct_options = _build_follow_up_options(state, suppress_alt=is_multi_drug)

    return {
        "session_context": ctx,
        "selected_tool_calls": calls,
        "intent": intent,
        "intent_reasoning": reasoning,
        "answer": direct_reply,
        "response_options": direct_options,
        "steps_executed": state.get("steps_executed", []) + ["orchestrate"],
        "messages": [HumanMessage(content=q)] if q else [],
    }


# ===========================================================================
# NODE 2 — execute_tools
# ===========================================================================

def execute_tools(state: AgentState) -> dict[str, Any]:
    logger.info("[execute_tools] calls=%s", [c.get("tool") for c in state.get("selected_tool_calls", [])])
    registry = ToolRegistry()
    results: list[dict] = []
    errors: list[str] = []
    tool_messages: list[BaseMessage] = []

    ctx = state.get("session_context", {})

    for call in state.get("selected_tool_calls", []):
        tool_name = call.get("tool", "")
        tool_args = dict(call.get("args", {}))  # copy so we don't mutate the original

        # ── Ensure required fields are always present for check_drug_coverage ──
        # The ToolRouter LLM may omit pharmacyNpi or use the wrong year.
        # The PlanTypeGate is the single source of truth for NPI resolution.
        if tool_name == "check_drug_coverage":
            # Resolve pharmacyNpi via gate (O65→default, U65→session or fallback)
            if "pharmacyNpi" not in tool_args or not tool_args.get("pharmacyNpi"):
                resolved_npi = get_gate().resolve_pharmacy_npi(ctx)
                tool_args["pharmacyNpi"] = resolved_npi
                logger.info(
                    "[execute_tools] gate resolved pharmacyNpi=%s  serviceType=%s",
                    resolved_npi,
                    tool_args.get("serviceType") or ctx.get("serviceType"),
                )
            # Always prefer year from session_context — LLM may default to wrong year
            if ctx.get("year"):
                tool_args["year"] = ctx["year"]
                logger.info("[execute_tools] using session year=%s", ctx["year"])
        try:
            result = registry.execute(tool_name, tool_args)
            results.append({"tool": tool_name, "args": tool_args, "result": result, "success": True})
            tool_messages.append(ToolMessage(
                content=json.dumps(result, default=str),
                tool_call_id=f"{tool_name}_{len(results)}",
                name=tool_name,
            ))
            logger.info("Tool '%s' succeeded", tool_name)
        except (KeyError, ValueError, RuntimeError) as exc:
            msg = f"Tool '{tool_name}' error: {exc}"
            logger.warning(msg)
            errors.append(msg)
            results.append({"tool": tool_name, "args": tool_args, "result": {}, "success": False, "error": str(exc)})
            tool_messages.append(ToolMessage(
                content=f"Error: {exc}",
                tool_call_id=f"{tool_name}_{len(results)}_err",
                name=tool_name,
            ))

    return {
        "tool_results": results,
        "tool_errors": errors,
        "messages": tool_messages,
        "steps_executed": state.get("steps_executed", []) + ["execute_tools"],
    }


# ===========================================================================
# NODE 3 — normalize_results
# Merges tool data back into session_context and pending selection lists.
# Mirrors Java MCPToolClient unwrap + ConversationState field updates.
# ===========================================================================
def normalize_results(state: AgentState) -> dict[str, Any]:  # noqa: C901
    logger.info("[normalize_results]")
    ctx = dict(state.get("session_context", {}))
    step = state.get("conversation_step", STEP_START)
    pending_pharmacy = list(state.get("pending_pharmacy_list") or [])
    pending_drug = list(state.get("pending_drug_list") or [])
    pending_plan = list(state.get("pending_plan_list") or [])
    gen_drug_id = state.get("generic_equivalent_drug_id")
    gen_drug_name = state.get("generic_equivalent_drug_name")
    brand_drug_id = state.get("brand_equivalent_drug_id")
    brand_drug_name = state.get("brand_equivalent_drug_name")
    is_branded = state.get("original_drug_is_branded", False)
    alt_checked = state.get("alternative_already_checked", False)
    response_options: list[dict] = list(state.get("response_options") or [])
    inline_tool_results: list[dict] = []  # inline calls made during normalization
    next_step = step
    response_type = "general"  # will be set per tool below

    for entry in state.get("tool_results", []):
        if not entry.get("success"):
            continue
        result = entry.get("result", {})
        tool_name = entry.get("tool", "")
        args = entry.get("args", {})

        # Always persist args used in this call
        for k in SESSION_KEYS:
            if k in args and args[k]:
                ctx[k] = args[k]

        if tool_name == "start_session":
            service_type = result.get("serviceType", args.get("serviceType", ""))
            ctx["serviceType"] = service_type
            response_type = "session_start"
            if service_type == "U65":
                next_step = STEP_PHARMACY_SEARCH
            else:
                next_step = STEP_DRUG_SELECTED
            response_options = []

        elif tool_name == "find_pharmacy":
            pharmacies = result.get("pharmacies", [])
            if result.get("found") and pharmacies:
                opts = _build_pharmacy_options(pharmacies)
                pending_pharmacy = opts
                next_step = STEP_PHARMACY_PENDING
                response_type = "pharmacy_list"
                response_options = opts
            else:
                response_type = "no_results"
                response_options = []

        elif tool_name == "search_drugs":
            drugs = result.get("drugs", [])
            drug_query = args.get("name", "")
            if result.get("found") and drugs:
                opts = _build_drug_options(drugs)

                # Track searched names for multi-drug
                searched_names: list[str] = ctx.get("_searched_drug_names", [])
                if drug_query and drug_query not in searched_names:
                    searched_names.append(drug_query)
                    ctx["_searched_drug_names"] = searched_names

                # Accumulate drug groups
                drug_groups_ctx: list[dict] = ctx.get("_drug_groups", [])
                drug_groups_ctx.append({"name": drug_query, "drugs": drugs, "opts": opts})
                ctx["_drug_groups"] = drug_groups_ctx

                # DSPy auto-selection using stored dosage hint
                _drug_dosages = ctx.get("_drug_dosages", {})
                _dosage_hint = _drug_dosages.get(drug_query, "") or _drug_dosages.get(drug_query.lower(), "")
                original_question = (
                    f"{drug_query} {_dosage_hint}".strip() if _dosage_hint
                    else state.get("question", drug_query)
                )
                selection = _get_drug_selector().forward(
                    user_query=original_question,
                    drugs=drugs,
                )

                if selection["confidence"] == "high" and selection["selected_value"]:
                    # ── Auto-selected: parse value and proceed directly ────────
                    val = selection["selected_value"]
                    parts = val.split("|", 1)
                    auto_drug_id = parts[0].strip()
                    auto_drug_name = parts[1].strip() if len(parts) > 1 else val

                    # Find the full description for a rich confirmation message
                    matched_desc = next(
                        (
                            d.get("drugDescription", auto_drug_name)
                            for d in drugs
                            if str(d.get("drugId", "")) == auto_drug_id
                        ),
                        auto_drug_name,
                    )

                    ctx["drugId"] = auto_drug_id
                    ctx["drugName"] = auto_drug_name

                    # Skip DRUG_PENDING — jump straight to plan lookup
                    year = ctx.get("year") or str(__import__("datetime").date.today().year)
                    service_type = ctx.get("serviceType", "U65")

                    logger.info(
                        "[drug_auto_select] drugId=%s  drugName=%s  reason=%s",
                        auto_drug_id, auto_drug_name, selection["reason"],
                    )

                    pending_drug = opts  # keep list in case user wants to change

                    # ── Fast path: plan already known — go straight to coverage ──
                    if ctx.get("planCode"):
                        pharmacy_npi_ad = get_gate().resolve_pharmacy_npi(ctx)
                        cov_args = {
                            "drugId": auto_drug_id,
                            "planCode": ctx["planCode"],
                            "year": year,
                            "serviceType": service_type,
                            "pharmacyNpi": pharmacy_npi_ad,
                        }
                        logger.info("[drug_auto_select] planCode in ctx — calling check_drug_coverage inline")
                        from app.tools.registry import ToolRegistry as _TR
                        try:
                            cov_fast = _TR().execute("check_drug_coverage", cov_args)
                            inline_tool_results.append({
                                "tool": "check_drug_coverage", "args": cov_args,
                                "result": cov_fast, "success": True,
                                "_auto_selected_drug": matched_desc,
                            })
                            if cov_fast.get("found"):
                                is_branded_fast = cov_fast.get("isBrandedDrug", False)
                                _fast_alt = _is_covered_as_alternate(cov_fast.get("coverageDisplay", ""))
                                gen_fast = cov_fast.get("genericEquivalent", {})
                                brd_fast = cov_fast.get("brandEquivalent", {})
                                if is_branded_fast and gen_fast.get("available") and not _fast_alt:
                                    gen_drug_id = gen_fast.get("drugId")
                                    gen_drug_name = gen_fast.get("drugName")
                                if not is_branded_fast and brd_fast.get("available") and not _fast_alt:
                                    brand_drug_id = brd_fast.get("drugId")
                                    brand_drug_name = brd_fast.get("drugName")
                                is_branded = is_branded_fast
                                response_type = "coverage"
                                response_options = _build_follow_up_options({  # type: ignore[arg-type]
                                    "alternative_already_checked": alt_checked,
                                    "generic_equivalent_drug_id": gen_drug_id,
                                    "generic_equivalent_drug_name": gen_drug_name,
                                    "brand_equivalent_drug_id": brand_drug_id,
                                    "brand_equivalent_drug_name": brand_drug_name,
                                })
                            else:
                                response_type = "no_results"
                                response_options = _build_follow_up_options(state)
                            next_step = STEP_COVERAGE_SHOWN
                        except Exception as _fast_exc:
                            logger.warning("Fast-path coverage check failed: %s — falling back to plan list", _fast_exc)
                            ctx.pop("planCode", None)
                            ctx.pop("planDescription", None)
                            next_step = STEP_PLAN_PENDING
                            response_type = "plan_list"
                    else:
                        # No plan in context — must fetch plans next
                        next_step = STEP_PLAN_PENDING

                    # ── No plan yet — fetch plans inline ──────────────────────
                    if next_step == STEP_PLAN_PENDING:
                        from app.tools.registry import ToolRegistry as _TR
                        gp_args = {"serviceType": service_type, "year": year}
                        try:
                            plans_result = _TR().execute("get_plans", gp_args)
                            plans = plans_result.get("plans", [])
                            inline_tool_results.append({
                                "tool": "get_plans", "args": gp_args,
                                "result": plans_result, "success": True,
                                "_auto_selected_drug": matched_desc,
                            })
                            if plans_result.get("found") and plans:
                                plan_opts = _build_plan_options(plans)
                                pending_plan = plan_opts
                                plan_hint = ctx.pop("_plan_hint", "").strip()
                                auto_plan = _match_plan_hint(plan_hint, plans) if plan_hint else None
                                if auto_plan:
                                    ctx["planCode"] = auto_plan["planCode"]
                                    ctx["planDescription"] = auto_plan["planDescription"]
                                    logger.info("[plan_auto_select] hint=%r → %s", plan_hint, ctx["planCode"])
                                    pharmacy_npi_cov = get_gate().resolve_pharmacy_npi(ctx)
                                    cov_args2 = {
                                        "drugId": auto_drug_id,
                                        "planCode": ctx["planCode"],
                                        "year": year,
                                        "serviceType": service_type,
                                        "pharmacyNpi": pharmacy_npi_cov,
                                    }
                                    try:
                                        cov_result = _TR().execute("check_drug_coverage", cov_args2)
                                        inline_tool_results.append({
                                            "tool": "check_drug_coverage", "args": cov_args2,
                                            "result": cov_result, "success": True,
                                            "_auto_selected_drug": matched_desc,
                                        })
                                        if cov_result.get("found"):
                                            is_branded_cov = cov_result.get("isBrandedDrug", False)
                                            _cov_alt = _is_covered_as_alternate(cov_result.get("coverageDisplay", ""))
                                            gen_cov = cov_result.get("genericEquivalent", {})
                                            brand_cov = cov_result.get("brandEquivalent", {})
                                            if is_branded_cov and gen_cov.get("available") and not _cov_alt:
                                                gen_drug_id = gen_cov.get("drugId")
                                                gen_drug_name = gen_cov.get("drugName")
                                            if not is_branded_cov and brand_cov.get("available") and not _cov_alt:
                                                brand_drug_id = brand_cov.get("drugId")
                                                brand_drug_name = brand_cov.get("drugName")
                                            is_branded = is_branded_cov
                                            response_type = "coverage"
                                            response_options = _build_follow_up_options({  # type: ignore
                                                "alternative_already_checked": alt_checked,
                                                "generic_equivalent_drug_id": gen_drug_id,
                                                "generic_equivalent_drug_name": gen_drug_name,
                                                "brand_equivalent_drug_id": brand_drug_id,
                                                "brand_equivalent_drug_name": brand_drug_name,
                                            })
                                        else:
                                            response_type = "no_results"
                                            response_options = []
                                        next_step = STEP_COVERAGE_SHOWN
                                    except Exception as _cov_exc:
                                        logger.warning("Inline coverage after plan hint failed: %s", _cov_exc)
                                        # Fall through to show plan list
                                        auto_plan = None
                                if not auto_plan:
                                    next_step = STEP_PLAN_PENDING
                                    response_type = "plan_list"
                                    response_options = plan_opts
                            else:
                                response_type = "no_results"
                                response_options = []
                        except Exception as _exc:
                            logger.warning("Inline get_plans call failed: %s", _exc)
                            response_type = "plan_list"
                            response_options = []

                else:
                    # ── Low confidence: show drug list, let DSPy compose the reply ──
                    logger.info(
                        "[drug_auto_select] confidence=low reason=%s — showing drug list",
                        selection["reason"],
                    )
                    pending_drug = opts
                    next_step = STEP_DRUG_PENDING
                    response_type = "drug_list"
                    response_options = opts  # drug selection buttons — NOT plan buttons
            else:
                # ── search_drugs returned no results ──────────────────────────
                # If a generic or brand equivalent is already known from a prior
                # coverage result AND the user was asking for the equivalent,
                # automatically inline-call check_drug_coverage with the known
                # equivalent drugId rather than showing a dead-end "no results".
                _fallback_eq_id = gen_drug_id or brand_drug_id
                _fallback_eq_name = gen_drug_name or brand_drug_name
                _plan_code_fb = ctx.get("planCode", "")
                if _fallback_eq_id and _plan_code_fb:
                    logger.info(
                        "[normalize_results] search_drugs no_results — falling back to "
                        "known equivalent drugId=%s name=%s",
                        _fallback_eq_id, _fallback_eq_name,
                    )
                    from app.tools.registry import ToolRegistry as _TR_fb
                    _fb_args = {
                        "drugId": _fallback_eq_id,
                        "planCode": _plan_code_fb,
                        "year": ctx.get("year", str(__import__("datetime").date.today().year)),
                        "serviceType": ctx.get("serviceType", "O65"),
                        "pharmacyNpi": get_gate().resolve_pharmacy_npi(ctx),
                    }
                    try:
                        _fb_cov = _TR_fb().execute("check_drug_coverage", _fb_args)
                        inline_tool_results.append({
                            "tool": "check_drug_coverage", "args": _fb_args,
                            "result": _fb_cov, "success": True,
                        })
                        if _fb_cov.get("found"):
                            _fb_alt = _is_covered_as_alternate(_fb_cov.get("coverageDisplay", ""))
                            _fb_gen = _fb_cov.get("genericEquivalent", {})
                            _fb_brd = _fb_cov.get("brandEquivalent", {})
                            is_branded = _fb_cov.get("isBrandedDrug", False)
                            if is_branded and _fb_gen.get("available") and not _fb_alt:
                                gen_drug_id = _fb_gen.get("drugId")
                                gen_drug_name = _fb_gen.get("drugName")
                            if not is_branded and _fb_brd.get("available") and not _fb_alt:
                                brand_drug_id = _fb_brd.get("drugId")
                                brand_drug_name = _fb_brd.get("drugName")
                            ctx["drugId"] = _fallback_eq_id
                            ctx["drugName"] = _fallback_eq_name or ""
                            response_type = "coverage"
                            response_options = _build_follow_up_options({  # type: ignore[arg-type]
                                "alternative_already_checked": True,
                                "generic_equivalent_drug_id": gen_drug_id,
                                "generic_equivalent_drug_name": gen_drug_name,
                                "brand_equivalent_drug_id": brand_drug_id,
                                "brand_equivalent_drug_name": brand_drug_name,
                            })
                            next_step = STEP_COVERAGE_SHOWN
                        else:
                            response_type = "no_results"
                            response_options = _build_follow_up_options(state)
                            next_step = STEP_COVERAGE_SHOWN
                    except Exception as _fb_exc:
                        logger.warning("Fallback equivalent coverage check failed: %s", _fb_exc)
                        response_type = "no_results"
                        response_options = []
                else:
                    response_type = "no_results"
                    response_options = []

        elif tool_name == "get_plans":
            plans = result.get("plans", [])
            service_type = args.get("serviceType", ctx.get("serviceType", ""))
            year = args.get("year", ctx.get("year", ""))
            if result.get("found") and plans:
                opts = _build_plan_options(plans)
                pending_plan = opts

                # Auto-select plan if user mentioned a plan hint earlier
                plan_hint_gp = ctx.pop("_plan_hint", "").strip()
                auto_plan_gp = _match_plan_hint(plan_hint_gp, plans) if plan_hint_gp else None

                if auto_plan_gp:
                    ctx["planCode"] = auto_plan_gp["planCode"]
                    ctx["planDescription"] = auto_plan_gp["planDescription"]
                    logger.info("[plan_auto_select/get_plans] hint=%r → %s", plan_hint_gp, ctx["planDescription"])
                    drug_id_gp = ctx.get("drugId", "")
                    if drug_id_gp:
                        pharmacy_npi_gp = get_gate().resolve_pharmacy_npi(ctx)
                        cov_gp_args = {
                            "drugId": drug_id_gp,
                            "planCode": ctx["planCode"],
                            "year": year or str(datetime.date.today().year),
                            "serviceType": service_type,
                            "pharmacyNpi": pharmacy_npi_gp,
                        }
                        try:
                            from app.tools.registry import ToolRegistry as _TR2
                            cov_gp = _TR2().execute("check_drug_coverage", cov_gp_args)
                            inline_tool_results.append({
                                "tool": "check_drug_coverage", "args": cov_gp_args,
                                "result": cov_gp, "success": True,
                            })
                            if cov_gp.get("found"):
                                is_branded_gp = cov_gp.get("isBrandedDrug", False)
                                _gp_alt = _is_covered_as_alternate(cov_gp.get("coverageDisplay", ""))
                                gen_gp = cov_gp.get("genericEquivalent", {})
                                brd_gp = cov_gp.get("brandEquivalent", {})
                                if is_branded_gp and gen_gp.get("available") and not _gp_alt:
                                    gen_drug_id = gen_gp.get("drugId")
                                    gen_drug_name = gen_gp.get("drugName")
                                if not is_branded_gp and brd_gp.get("available") and not _gp_alt:
                                    brand_drug_id = brd_gp.get("drugId")
                                    brand_drug_name = brd_gp.get("drugName")
                                is_branded = is_branded_gp
                                next_step = STEP_COVERAGE_SHOWN
                                response_type = "coverage"
                                response_options = _build_follow_up_options({  # type: ignore[arg-type]
                                    "alternative_already_checked": alt_checked,
                                    "generic_equivalent_drug_id": gen_drug_id,
                                    "generic_equivalent_drug_name": gen_drug_name,
                                    "brand_equivalent_drug_id": brand_drug_id,
                                    "brand_equivalent_drug_name": brand_drug_name,
                                })
                            else:
                                next_step = STEP_COVERAGE_SHOWN
                                response_type = "no_results"
                                response_options = []
                        except Exception as _cov_gp_exc:
                            logger.warning("Inline coverage after plan auto-select failed: %s", _cov_gp_exc)
                            auto_plan_gp = None

                if not auto_plan_gp:
                    next_step = STEP_PLAN_PENDING
                    response_type = "plan_list"
                    response_options = opts
            else:
                response_type = "no_results"
                response_options = []

        elif tool_name == "check_drug_coverage":
            if not result.get("found"):
                response_type = "no_results"
                response_options = _build_follow_up_options(state)
                next_step = STEP_COVERAGE_SHOWN
            else:
                is_branded = result.get("isBrandedDrug", False)
                coverage_display_val = result.get("coverageDisplay", "")
                coverage_already_alternate = _is_covered_as_alternate(coverage_display_val)

                # ── Key rule ──────────────────────────────────────────────
                # "Covered as Generic" / "Covered as Brand":
                #   The tool response IS ALREADY the generic/brand substitute's
                #   coverage — the plan resolved to the alternate form internally.
                #   There is NO separate drug to look up; the displayed result
                #   already IS the alternate's coverage.
                #   → Do NOT store equivalent IDs (nothing further to check).
                #   → Store a flag in ctx so the LLM can explain this to the user
                #     if they ask about the generic/brand equivalent.
                #
                # Normal brand coverage (not "covered as alternate"):
                #   Brand is covered on its own, AND a generic alternative exists.
                #   → Store gen_drug_id so the user CAN look up the generic separately.
                if coverage_already_alternate:
                    gen_drug_id = gen_drug_name = None
                    brand_drug_id = brand_drug_name = None
                    ctx["coverage_already_alternate"] = True
                else:
                    ctx.pop("coverage_already_alternate", None)
                    gen = result.get("genericEquivalent", {})
                    if is_branded and gen.get("available"):
                        gen_drug_id = gen.get("drugId")
                        gen_drug_name = gen.get("drugName")
                    else:
                        gen_drug_id = gen_drug_name = None
                    brand = result.get("brandEquivalent", {})
                    if not is_branded and brand.get("available"):
                        brand_drug_id = brand.get("drugId")
                        brand_drug_name = brand.get("drugName")
                    else:
                        brand_drug_id = brand_drug_name = None

                if alt_checked:
                    gen_drug_id = gen_drug_name = brand_drug_id = brand_drug_name = None

                response_type = "coverage"
                response_options = _build_follow_up_options({  # type: ignore[arg-type]
                    "alternative_already_checked": alt_checked or coverage_already_alternate,
                    "generic_equivalent_drug_id": gen_drug_id,
                    "generic_equivalent_drug_name": gen_drug_name,
                    "brand_equivalent_drug_id": brand_drug_id,
                    "brand_equivalent_drug_name": brand_drug_name,
                })
                next_step = STEP_COVERAGE_SHOWN

    # ── Multi-drug: smart auto-select with dosage matching ────────────────
    drug_groups = ctx.get("_drug_groups", [])
    if len(drug_groups) > 1:
        original_q = state.get("question", "")
        auto_selected: list[dict] = []
        needs_choice: list[dict] = []

        for grp in drug_groups:
            grp_name = grp["name"]
            grp_drugs = grp["drugs"]
            grp_opts = grp["opts"]
            sel = _get_drug_selector().forward(user_query=original_q, drugs=grp_drugs)
            if sel["confidence"] == "high" and sel["selected_value"]:
                parts = sel["selected_value"].split("|", 1)
                auto_selected.append({
                    "drugId": parts[0].strip(),
                    "drugName": parts[1].strip() if len(parts) > 1 else parts[0],
                    "drugSearchName": grp_name,
                    "reason": sel["reason"],
                })
                logger.info("[multi-drug] auto-selected '%s' → %s", grp_name, sel["selected_value"])
            else:
                needs_choice.append({"name": grp_name, "drugs": grp_drugs, "opts": grp_opts})
                logger.info("[multi-drug] low confidence for '%s' — showing list", grp_name)

        if not needs_choice:
            ctx["drugIds"] = auto_selected
            ctx.pop("_drug_groups", None)
            ctx.pop("_searched_drug_names", None)
            pending_drug = []  # coverage already shown — clear stale drug list

            # ── Coverage was already computed inline (planCode was in ctx) ──
            # next_step / response_type / response_options are already set to
            # STEP_COVERAGE_SHOWN / "coverage" / follow-up options by the
            # per-drug fast-path above.  Do NOT overwrite them with a plan list.
            if next_step == STEP_COVERAGE_SHOWN:
                logger.info("[multi-drug] coverage already shown inline — skipping get_plans")
            else:
                # Plan not yet known — fetch the plan list so user can pick
                year_md = ctx.get("year") or str(__import__("datetime").date.today().year)
                svc_md = ctx.get("serviceType", "O65")
                from app.tools.registry import ToolRegistry as _TRmd
                try:
                    plans_md = _TRmd().execute("get_plans", {"serviceType": svc_md, "year": year_md})
                    if plans_md.get("found") and plans_md.get("plans"):
                        plan_opts = _build_plan_options(plans_md["plans"])
                        ctx["year"] = year_md
                        response_options = plan_opts
                        next_step = STEP_PLAN_PENDING
                        response_type = "plan_list"
                except Exception as _e:
                    logger.warning("[multi-drug] get_plans after auto-select failed: %s", _e)
                    next_step = STEP_PLAN_PENDING
                    response_type = "plan_list"
        else:
            ctx["drugIds"] = auto_selected
            ctx.pop("_drug_groups", None)
            ctx.pop("_searched_drug_names", None)
            all_opts = [opt for grp in needs_choice for opt in grp["opts"]]
            pending_drug = all_opts
            response_options = all_opts
            next_step = STEP_DRUG_PENDING
            response_type = "drug_list"

    elif len(drug_groups) == 1:
        ctx.pop("_drug_groups", None)
        ctx.pop("_searched_drug_names", None)

    updates: dict[str, Any] = {
        "session_context": ctx,
        "conversation_step": next_step,
        "pending_pharmacy_list": pending_pharmacy,
        "pending_drug_list": pending_drug,
        "pending_plan_list": pending_plan,
        "generic_equivalent_drug_id": gen_drug_id,
        "generic_equivalent_drug_name": gen_drug_name,
        "brand_equivalent_drug_id": brand_drug_id,
        "brand_equivalent_drug_name": brand_drug_name,
        "original_drug_is_branded": is_branded,
        "alternative_already_checked": alt_checked,
        "response_options": response_options,
        "response_type": response_type,
        "inline_tool_results": inline_tool_results,
        "answer": "",  # cleared — compose_answer (DSPy) writes the reply
        "steps_executed": state.get("steps_executed", []) + ["normalize_results"],
    }
    return updates


# ===========================================================================
# NODE 4 — compose_answer
# Uses the answer already built in normalize_results, or falls back to DSPy
# only when tool calls produced no parseable reply (e.g. general questions).
# ===========================================================================

def compose_answer(state: AgentState) -> dict[str, Any]:
    """NODE 4 — Always uses DSPy/LLM to compose the final user-facing answer.

    normalize_results sets state["response_type"] and clears state["answer"]
    so that the LLM — not hardcoded templates — writes every reply.
    Direct replies set by orchestrate (reset, no-session prompts) are the
    only exception and bypass this node via should_execute_tools routing.
    """
    logger.info("[compose_answer]")

    # Direct replies from orchestrate (e.g. reset, early-exit prompts) are
    # already in state["answer"] AND have no tool_results — honour them as-is.
    tool_results = state.get("tool_results", [])
    pre_answer = state.get("answer", "")
    if pre_answer and pre_answer.strip() and not tool_results:
        ai_msg = AIMessage(content=pre_answer)
        return {
            "answer": pre_answer,
            "suggested_next_steps": "",
            "steps_executed": state.get("steps_executed", []) + ["compose_answer"],
            "messages": [ai_msg],
        }

    # Merge inline tool results (get_plans / check_coverage called during normalization)
    # so DSPy sees the full picture: e.g. "drug auto-selected → plans fetched → show plan list"
    inline_tool_results = state.get("inline_tool_results") or []
    full_tool_results = tool_results + inline_tool_results

    # All other cases: let DSPy + Bedrock compose the response.
    response_type = state.get("response_type") or "general"
    prediction = _get_answer_composer()(
        question=state.get("question", ""),
        session_context=state.get("session_context", {}),
        tool_results=full_tool_results,
        response_type=response_type,
    )
    ai_msg = AIMessage(content=prediction.answer)
    return {
        "answer": prediction.answer,
        "suggested_next_steps": prediction.suggested_next_steps,
        "response_type": response_type,
        "steps_executed": state.get("steps_executed", []) + ["compose_answer"],
        "messages": [ai_msg],
    }


# ===========================================================================
# CONDITIONAL EDGE — skip execute_tools if orchestrate already gave a reply
# ===========================================================================

def should_execute_tools(state: AgentState) -> str:
    return "execute_tools" if state.get("selected_tool_calls") else "compose_answer"


# ===========================================================================
# GRAPH FACTORY
# ===========================================================================

# ===========================================================================
# LANGCHAIN SEQUENTIAL PIPELINE  (replaces LangGraph StateGraph)
#
# Pipeline:  orchestrate → [execute_tools → normalize_results]? → compose_answer
#
# Each node returns a *partial* dict; _merge() applies it onto the running
# state so later nodes always see a fully populated AgentState.
# ===========================================================================

def _merge(state: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """
    Shallow-merge `updates` into `state`.

    List fields are *replaced* (not concatenated) — every node is responsible
    for carrying forward lists it wants to keep.  This mirrors how LangGraph
    nodes work when they return full list values rather than deltas.
    """
    merged = {**state}
    for k, v in updates.items():
        if k == "messages" and isinstance(v, list):
            # Append new messages to the existing thread
            existing = merged.get("messages") or []
            merged["messages"] = existing + v
        else:
            merged[k] = v
    return merged


class _SequentialWorkflow:
    """
    Pure-Python LangChain workflow runner.

    Replaces LangGraph's StateGraph.compile().invoke() with a simple
    sequential call chain.  The same four node functions are called in
    the same order; the conditional edge (skip execute_tools when no tool
    calls were queued) is reproduced with a plain ``if`` statement.
    """

    def invoke(self, initial_state: dict[str, Any]) -> dict[str, Any]:
        state: dict[str, Any] = dict(initial_state)

        # Node 1 — orchestrate (classify step, build tool call list or direct reply)
        try:
            state = _merge(state, orchestrate(state))
        except Exception as exc:
            logger.error("[pipeline] orchestrate failed: %s", exc, exc_info=True)
            state["answer"] = "I'm sorry, something went wrong. Please try again."
            state["response_options"] = []
            return state

        # Conditional edge — only call tools when orchestrate queued some
        if should_execute_tools(state) == "execute_tools":
            # Node 2 — execute_tools
            try:
                state = _merge(state, execute_tools(state))
            except Exception as exc:
                logger.error("[pipeline] execute_tools failed: %s", exc, exc_info=True)
                state.setdefault("tool_errors", []).append(str(exc))

            # Node 3 — normalize_results (merge tool data back into session_context)
            try:
                state = _merge(state, normalize_results(state))
            except Exception as exc:
                logger.error("[pipeline] normalize_results failed: %s", exc, exc_info=True)

        # Node 4 — compose_answer (use pre-built answer or fall back to DSPy)
        try:
            state = _merge(state, compose_answer(state))
        except Exception as exc:
            logger.error("[pipeline] compose_answer failed: %s", exc, exc_info=True)
            state.setdefault("answer", "I'm sorry, I was unable to compose a response.")

        return state


# Public singleton — imported by service.py exactly as before
compiled_workflow = _SequentialWorkflow()
