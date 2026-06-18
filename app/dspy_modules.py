"""
DSPy Signatures and Modules used by the LangGraph workflow.

No hardcoded prompts live in graph nodes — all reasoning is expressed here
as typed DSPy Signatures and Modules.
"""

import json
import logging
import re
from typing import Literal

import dspy

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Available tool names (single source of truth)
# ---------------------------------------------------------------------------
AVAILABLE_TOOLS = [
    "start_session",
    "find_pharmacy",
    "search_drugs",
    "get_plans",
    "check_drug_coverage",
]

TOOL_LIST_STR = ", ".join(AVAILABLE_TOOLS)


# ===========================================================================
# SIGNATURE 1 — Intent Classification
# ===========================================================================

class ClassifyIntentSignature(dspy.Signature):
    """
    You are a healthcare formulary assistant. Classify the user's message into
    exactly one intent by looking at both the message AND session_context.

    ── SESSION CONTEXT tells you what is already known ──
    Read the JSON in session_context carefully before classifying:
      serviceType  — U65 (Individual) or O65 (Medicare); absent = no session yet
      pharmacyNpi  — pharmacy chosen; absent = no pharmacy yet (U65 only)
      drugId       — drug chosen; absent = no drug yet
      planCode     — plan chosen; absent = no plan yet
      year         — plan year

    ── INTENT RULES (apply in order, stop at first match) ──

    session_start
      • serviceType is missing from session_context, OR
      • User states their plan type: "U65", "O65", "Medicare", "Individual", "Under 65", "Over 65"
      Examples: "U65", "I have Medicare", "Individual plan"

    pharmacy_search
      • serviceType = "U65" AND pharmacyNpi is missing, AND
      • User provides a ZIP code, city, or asks to find a pharmacy
      Examples: "35244", "35244 within 10 miles", "find pharmacy near Birmingham"
      NOTE: A bare 5-digit number when U65 + no pharmacy → pharmacy_search, NOT drug_search

    drug_search
      • User mentions one or more drug NAMES they want to look up, OR
      • User asks to look up ANOTHER / DIFFERENT drug (follow-up after coverage shown), OR
      • User asks about "other drugs", "a different drug", "another medication"
        — even if session_context is EMPTY (session expired), this is still drug_search.
      • drugId is NOT yet in session_context
      • Message contains a recognisable drug name OR a follow-up phrase implying drug lookup
      Examples:
        "lipitor"
        "adderall 30mg"
        "I need metformin and lipitor"
        "can I look for other drugs under the same plan"   ← follow-up, no drug name yet
        "can I check another drug"                         ← follow-up, no drug name yet
        "I also take metformin, can you check that too"    ← follow-up with drug name
        "what about adderall"                              ← follow-up with drug name
        "look up a different medication"                   ← follow-up, no drug name yet
      NOT this: "57844-0110-01|ADDERALL" ← that is a drug_selected (see plan_lookup)

    plan_lookup
      • drugId IS in session_context AND planCode is NOT yet known, OR
      • User selects a drug via pipe format "drugId|drugName" (e.g. "57844-0110-01|ADDERALL"), OR
      • User states their plan name in free text (e.g. "I am under Blue Value Gold", "my plan is HMO Select")
      Examples:
        "57844-0110-01|ADDERALL"          ← drug was just selected, need plan next
        "I am under plan Blue Value Gold"  ← user told us their plan name
        "Blue Advantage HMO"              ← plan name stated
        "which plans are available"       ← wants to see plans

    coverage_check
      • drugId AND planCode are BOTH in session_context, OR
      • User selects a plan via pipe format "planCode|planDescription"
        (e.g. "D122Y59R|Blue Value Gold HMO") when drugId is already known, OR
      • ⚠️ User asks about the GENERIC or BRAND EQUIVALENT of the current drug using
        a pronoun or contextual reference — e.g. "look for its generic drug",
        "find its generic", "check its brand", "what about the generic version",
        "is there a generic for it", "look for generic equivalent" —
        AND session_context contains "generic_equivalent_drug_id" OR
        "brand_equivalent_drug_id". These are NOT new drug searches — they refer
        to the equivalent already known from the last coverage result.
      Examples:
        "D122Y59R|Blue Value Gold HMO"       ← plan was just selected, check coverage now
        "check my coverage"                  ← all info already in session
        "look for its generic drug"          ← generic_equivalent_drug_id in session → coverage_check
        "find its generic"                   ← same
        "check its brand equivalent"         ← brand_equivalent_drug_id in session → coverage_check
        "is the generic covered?"            ← same

    general_query
      • None of the above — a general question, greeting, or clarification
      Examples: "what does prior auth mean?", "thank you", "how does this work?"
    """

    question: str = dspy.InputField(desc="The user's raw question or message.")
    session_context: str = dspy.InputField(
        desc="JSON string of current session state (serviceType, drugId, planCode, pharmacyNpi, year, drugIds, etc.)."
    )
    intent: Literal[
        "session_start",
        "pharmacy_search",
        "drug_search",
        "plan_lookup",
        "coverage_check",
        "general_query",
    ] = dspy.OutputField(desc="The single best-matching intent category.")
    reasoning: str = dspy.OutputField(
        desc="One-sentence explanation of why this intent was chosen."
    )


# ===========================================================================
# SIGNATURE 2 — Tool Selection
# ===========================================================================

class SelectToolsSignature(dspy.Signature):
    """
    You are an intelligent healthcare formulary agent. Based on the user's message
    and everything already known in session_context, decide which tool(s) to call.

    ═══════════════════════════════════════════════════════════════
    TOOL REFERENCE
    ═══════════════════════════════════════════════════════════════

    start_session(serviceType)
      WHEN    : serviceType is missing from session_context.
      ARGS    : serviceType = "U65" (Individual/Under-65) or "O65" (Medicare/Over-65)
      EXAMPLE : [{"tool": "start_session", "args": {"serviceType": "U65"}}]

    find_pharmacy(zipCode, radius)
      WHEN    : serviceType="U65" AND EITHER:
                  (a) pharmacyNpi is missing from session, OR
                  (b) The user explicitly asks to find / search / change / look for a pharmacy
                      (e.g. "find a pharmacy in hoover", "find me a pharmacy near 35244",
                       "I want to change my pharmacy", "search for pharmacies near me").
                In case (b), call find_pharmacy even if pharmacyNpi is already in session —
                the user is deliberately looking for a different pharmacy.
      ARGS    : zipCode = 5-digit US ZIP code (extract from user message or infer from city/state)
                radius  = search radius in miles (integer; default 10 if not stated)
      NOTE    : A bare 5-digit number (e.g. "35244") when U65 + no pharmacy → pharmacy_search.
      IMPORTANT: The argument name is "zipCode" (camelCase Z) — NOT "zipcode".
      EXAMPLE : [{"tool": "find_pharmacy", "args": {"zipCode": "35244", "radius": 10}}]

    search_drugs(name, serviceType)
      WHEN    : User mentions a drug name AND drugId is not yet in session_context.
                This intent is handled separately — you will rarely need to call this.
      ARGS    : name = drug name ONLY (no dosage, no mg, no strength)
                serviceType from session_context
      EXAMPLE : [{"tool": "search_drugs", "args": {"name": "lipitor", "serviceType": "O65"}}]

    get_plans(serviceType, year)
      WHEN    : drugId IS in session_context AND planCode is NOT yet known. Call this to fetch plans.
                Also call when user states a plan name in free text — the system will auto-match it.
      ARGS    : serviceType and year from session_context (year defaults to current year if missing)
      EXAMPLE : [{"tool": "get_plans", "args": {"serviceType": "U65", "year": "2026"}}]

    check_drug_coverage(drugId, planCode, year, serviceType, pharmacyNpi)
      WHEN    : drugId AND planCode are BOTH known (from session or from this message).
      ARGS    :
        drugId      — from session_context["drugId"] by default.
                      ⚠️ GENERIC/BRAND EQUIVALENT: If the user asks to check the
                      generic equivalent (e.g. "check the generic", "is the generic
                      covered?", "generic equivalent coverage", "see if the generic
                      equivalent is covered") AND session_context contains
                      "generic_equivalent_drug_id", use THAT value as drugId instead
                      of session_context["drugId"].
                      Similarly, if the user asks about the brand equivalent AND
                      session_context contains "brand_equivalent_drug_id", use that.
        planCode    — from session_context["planCode"]
        year        — from session_context["year"] (current year if missing)
        serviceType — from session_context["serviceType"]
        pharmacyNpi — U65: session_context["pharmacyNpi"] from Pharmacy Tool.
                      O65: use session_context["o65_default_pharmacy_npi"] if present,
                      otherwise leave blank and the execution gate will inject
                      the configured default.
      EXAMPLE (O65 – original drug):
        [{"tool": "check_drug_coverage", "args": {"drugId": "57844-0110-01", "planCode": "D122Y59R", "year": "2026", "serviceType": "O65", "pharmacyNpi": "<configured_o65_default>"}}]
      EXAMPLE (O65 – user asked "check the generic equivalent", generic_equivalent_drug_id="12345-678-90"):
        [{"tool": "check_drug_coverage", "args": {"drugId": "12345-678-90", "planCode": "D122Y59R", "year": "2026", "serviceType": "O65", "pharmacyNpi": "<configured_o65_default>"}}]
      EXAMPLE (U65):
        [{"tool": "check_drug_coverage", "args": {"drugId": "57844-0110-01", "planCode": "D122Y59R", "year": "2026", "serviceType": "U65", "pharmacyNpi": "1234567890"}}]

    ═══════════════════════════════════════════════════════════════
    SPECIAL INPUT PATTERNS — read these carefully
    ═══════════════════════════════════════════════════════════════

    PIPE FORMAT  "leftPart|rightPart"
      The chat UI sends user selections back as "value|label" strings.
      You must recognise these and call the correct next tool.

      Pattern A — Drug selected: "alphanumericId|DRUGNAME"
        The LEFT side is a drug ID (contains digits, letters, hyphens — NOT a word).
        e.g. "57844-0110-01|ADDERALL"  or  "00071-0155-23|LIPITOR"
        → drugId = left part, drugName = right part
        → If planCode is NOT in session → call get_plans
        → If planCode IS in session   → call check_drug_coverage using session planCode
        EXAMPLE (no plan yet):
          question = "57844-0110-01|ADDERALL", session has no planCode, serviceType="U65", year="2026"
          → [{"tool": "get_plans", "args": {"serviceType": "U65", "year": "2026"}}]

      Pattern B — Plan selected: "planCode|Plan Description"
        The LEFT side is a plan code (short alphanumeric string like "D122Y59R", "HMO2026").
        e.g. "D122Y59R|Blue Value Gold" or "PPO2026|Blue PPO Select"
        → planCode = left part, planDescription = right part
        → Call check_drug_coverage using drugId from session + extracted planCode
        EXAMPLE:
          question = "D122Y59R|Blue Value Gold", session has drugId="57844-0110-01", serviceType="U65",
          pharmacyNpi="1112223334", year="2026"
          → [{"tool": "check_drug_coverage", "args": {"drugId": "57844-0110-01", "planCode": "D122Y59R", "year": "2026", "serviceType": "U65", "pharmacyNpi": "1112223334"}}]

    FREE-TEXT PLAN NAME  (intent = plan_lookup)
      User states their plan name or hints at it.
      e.g. "I am under plan Blue Value Gold", "my plan is HMO Select", "Blue Advantage"
      → Call get_plans (the system will auto-match the name from the returned list)
      EXAMPLE:
          question = "I am under plan Blue Value Gold", session has drugId="57844-0110-01",
          serviceType="U65", year="2026"
          → [{"tool": "get_plans", "args": {"serviceType": "U65", "year": "2026"}}]

    ZIP CODE / PHARMACY SEARCH  (intent = pharmacy_search, serviceType = "U65")
      A 5-digit number, city/state, or explicit pharmacy search request.
      → Call find_pharmacy regardless of whether pharmacyNpi is already in session.
        If pharmacyNpi is already set, the user is asking to change/find a new pharmacy.
      Use radius=10 if not stated.
      EXAMPLE (no prior pharmacy):
          question = "35244", session has serviceType="U65", no pharmacyNpi
          → [{"tool": "find_pharmacy", "args": {"zipCode": "35244", "radius": 10}}]
      EXAMPLE (pharmacy already selected — user wants a new one):
          question = "find a pharmacy in hoover", session has serviceType="U65", pharmacyNpi="1234567890"
          → [{"tool": "find_pharmacy", "args": {"zipCode": "35244", "radius": 10}}]

    ═══════════════════════════════════════════════════════════════
    DECISION CHECKLIST — apply in order, stop at first YES
    ═══════════════════════════════════════════════════════════════
    1. serviceType missing?
       → start_session with the plan type the user stated.
    2. serviceType="U65" AND (pharmacyNpi missing OR user explicitly asked to find/change a pharmacy)?
       → find_pharmacy with extracted ZIP and radius (default 10).
       NOTE: "find a pharmacy in hoover", "search for a pharmacy near me", "change my pharmacy",
             "look for a pharmacy near 35244" are all explicit pharmacy search requests — call
             find_pharmacy even if pharmacyNpi is already stored in the session.
    3. Question has pipe format "drugId|DRUGNAME" AND planCode NOT in session?
       → get_plans with serviceType + year from session.
    4. Question has pipe format "planCode|Description" AND drugId in session?
       → check_drug_coverage with drugId from session + planCode from the pipe left-side.
    5. intent=plan_lookup and user stated a plan name in free text?
       → get_plans with serviceType + year from session.
    6. User asks to check the GENERIC equivalent AND session_context has
       "coverage_already_alternate" = true?
       → Return []. The coverage already displayed IS the generic equivalent's
         coverage. No further tool call is needed — the LLM will explain this.
    7. User asks to check the BRAND equivalent AND session_context has
       "coverage_already_alternate" = true?
       → Return []. Same reason — the displayed coverage already IS the alternate.
    8. User asks to check the GENERIC equivalent (e.g. "is the generic covered?",
       "check the generic for me", "generic equivalent coverage") AND
       session_context has "generic_equivalent_drug_id" AND planCode is in session?
       → check_drug_coverage using generic_equivalent_drug_id as drugId.
    9. User asks to check the BRAND equivalent (e.g. "what about the brand?",
       "check brand version") AND session_context has "brand_equivalent_drug_id"
       AND planCode is in session?
       → check_drug_coverage using brand_equivalent_drug_id as drugId.
    10. drugId in session but planCode missing?
       → get_plans with serviceType + year from session.
    11. drugId AND planCode both in session?
       → check_drug_coverage with all values from session.
    12. None of the above?
       → Return [].

    OUTPUT FORMAT — return ONLY a valid JSON array.
    Each element has exactly two keys: "tool" (string) and "args" (object).
    Use ONLY these tool names: start_session, find_pharmacy, search_drugs, get_plans, check_drug_coverage.
    Never invent argument names. Return [] if no tool is needed.
    """

    intent: str = dspy.InputField(
        desc="Classified intent: session_start / pharmacy_search / drug_search / plan_lookup / coverage_check / general_query."
    )
    question: str = dspy.InputField(desc="The user's original message.")
    session_context: str = dspy.InputField(
        desc="JSON of current session state — serviceType, drugId, planCode, pharmacyNpi, year, etc."
    )
    tool_calls_json: str = dspy.OutputField(
        desc=(
            "Valid JSON array of tool calls. Each: {\"tool\": \"<name>\", \"args\": {}}. "
            "Example get_plans: [{\"tool\": \"get_plans\", \"args\": {\"serviceType\": \"U65\", \"year\": \"2026\"}}]. "
            "Example coverage: [{\"tool\": \"check_drug_coverage\", \"args\": {\"drugId\": \"57844-0110-01\", "
            "\"planCode\": \"D122Y59R\", \"year\": \"2026\", \"serviceType\": \"U65\", \"pharmacyNpi\": \"1234567890\"}}]. "
            "Return [] if no tool is needed."
        )
    )


# ===========================================================================
# SIGNATURE 3 — Pharmacy Parameter Extraction (zipcode + radius)
# ===========================================================================

class PharmacyExtractionSignature(dspy.Signature):
    """
    You are a pharmacy-search parameter extractor for a healthcare formulary assistant.

    Your ONLY job is to extract two values from the user's message:
      1. zipcode  — a US 5-digit ZIP code (string, e.g. "35242")
      2. radius   — a numeric search radius in miles (integer, e.g. 10)

    Extraction rules:
    - ZIP directly present ("35242") → extract as-is.
    - City/state only ("Birmingham AL", "near Chicago Illinois") →
        infer the most representative/central ZIP for that city+state.
    - Radius phrases like "10 miles", "within 25 mi", "25-mile radius" → return the integer only.
    - If zipcode cannot be determined → return empty string "".
    - If radius cannot be determined → return -1 (signals missing, do NOT invent a default).
    - If multiple ZIPs appear, pick the one most contextually relevant to the pharmacy search.

    Examples:
      "Find pharmacies near 35242 within 10 miles"   → zipcode="35242", radius=10
      "Pharmacy near Birmingham Alabama 15 miles"    → zipcode="35203", radius=15
      "Pharmacies near 90210 within 25 mi"           → zipcode="90210", radius=25
      "Show nearby pharmacies"                       → zipcode="",      radius=-1
      "Find pharmacies near Chicago IL"              → zipcode="60601", radius=-1
    """

    user_message: str = dspy.InputField(
        desc="Raw user message that may contain ZIP code, city/state, and/or a radius."
    )
    zipcode: str = dspy.OutputField(
        desc="5-digit US ZIP code extracted or inferred from the message. Empty string if unknown."
    )
    radius: int = dspy.OutputField(
        desc="Search radius in miles as an integer. Return -1 if not mentioned or not determinable."
    )


class PharmacyExtractor(dspy.Module):
    """
    DSPy module to extract zipcode and radius from free-form user input.

    Strategy:
      1. Run DSPy ChainOfThought (backed by Bedrock) for semantic extraction.
      2. Apply regex fallback for zipcode if DSPy returns blank.
      3. Apply regex fallback for radius if DSPy returns -1.
      4. Return structured dict with extracted values and confidence flags.
    """

    _ZIP_RE    = re.compile(r"\b(\d{5})\b")
    _RADIUS_RE = re.compile(r"\b(\d+)\s*(?:miles?|mi)\b", re.IGNORECASE)

    def __init__(self) -> None:
        super().__init__()
        self.extract = dspy.ChainOfThought(PharmacyExtractionSignature)

    def forward(self, user_message: str) -> dict:
        """
        Returns:
          {
            "zipcode":         str | "",
            "radius":          int | None,
            "zip_from_llm":    bool,
            "radius_from_llm": bool,
          }
        """
        zipcode: str       = ""
        radius:  int | None = None
        zip_from_llm    = False
        radius_from_llm = False

        # ── Step 1: DSPy / Bedrock extraction ──────────────────────────────
        try:
            result = self.extract.__call__(user_message=user_message)

            raw_zip    = (str(result.zipcode) or "").strip()
            # DSPy always returns output fields as strings — coerce radius to int
            raw_radius_str = str(result.radius).strip()

            if re.match(r"^\d{5}$", raw_zip):
                zipcode      = raw_zip
                zip_from_llm = True

            # Accept any positive integer; -1 or non-numeric means "not found"
            try:
                raw_radius_int = int(raw_radius_str)
                if raw_radius_int > 0:
                    radius          = raw_radius_int
                    radius_from_llm = True
            except (ValueError, TypeError):
                pass  # falls through to regex fallback below

            logger.debug(
                "PharmacyExtractor DSPy: zipcode=%r radius_raw=%r radius_parsed=%r",
                raw_zip, raw_radius_str, radius,
            )
        except Exception as exc:
            logger.warning("PharmacyExtractor DSPy call failed: %s — applying regex fallback", exc)

        # ── Step 2: Regex fallback for zipcode ─────────────────────────────
        if not zipcode:
            zips = self._ZIP_RE.findall(user_message)
            if zips:
                # Prefer the first 5-digit number that looks like a real ZIP
                zipcode = zips[0]
                logger.debug("PharmacyExtractor regex ZIP fallback: %r", zipcode)

        # ── Step 3: Regex fallback for radius ──────────────────────────────
        if radius is None:
            m = self._RADIUS_RE.search(user_message)
            if m:
                radius = int(m.group(1))
                logger.debug("PharmacyExtractor regex radius fallback: %d", radius)

        return {
            "zipcode":         zipcode,
            "radius":          radius,
            "zip_from_llm":    zip_from_llm,
            "radius_from_llm": radius_from_llm,
        }


# ===========================================================================
# SIGNATURE 4 — Multi-Drug Structured Intent Extraction
# ===========================================================================

class MultiDrugIntentSignature(dspy.Signature):
    """
    You are a structured intent extractor for a healthcare formulary assistant.

    From the user's message, extract ALL of the following in one pass and return
    a JSON object with exactly these two keys:

    {
      "drugs": [
        { "name": "<drug name as typed>", "dosage": "<strength or empty>", "prefer_generic": true/false },
        ...
      ],
      "plan_hint": "<plan name/type mentioned by user, or empty string>"
    }

    CRITICAL RULES:
    - "name" : The drug name ONLY. No dosage, no units, no connector words (with/for/at/of).
               CORRECT: "lipitor"      WRONG: "lipitor with"  WRONG: "lipitor 10 mg"
               CORRECT: "adderall xr"  WRONG: "adderall with 10 mg"
    - "dosage": Any strength the user mentioned (e.g. "10 mg", "30mg", "XR 30mg"). Empty if none.
               If the user says "drug1 and drug2 with 10 mg", the dosage applies to ALL drugs listed.
    - "prefer_generic": true only if user said "generic" near that drug name.
    - "plan_hint": Insurance plan name if mentioned. Empty string otherwise.
    - Connector words like "with", "for", "and", "at" must NEVER appear in the "name" field.

    Examples:
      "I want adderall 30mg and lipitor 10mg for my Blue Rx plan"
      → {"drugs": [{"name":"adderall","dosage":"30mg","prefer_generic":false},
                   {"name":"lipitor","dosage":"10mg","prefer_generic":false}],
         "plan_hint": "Blue Rx"}

      "addrall and lipitor with 10 mg"
      → {"drugs": [{"name":"addrall","dosage":"10 mg","prefer_generic":false},
                   {"name":"lipitor","dosage":"10 mg","prefer_generic":false}],
         "plan_hint": ""}

      "looking for lipitor and adderall with 10 mg"
      → {"drugs": [{"name":"lipitor","dosage":"10 mg","prefer_generic":false},
                   {"name":"adderall","dosage":"10 mg","prefer_generic":false}],
         "plan_hint": ""}

      "find generic lipitor and adderall xr 20mg"
      → {"drugs": [{"name":"lipitor","dosage":"","prefer_generic":true},
                   {"name":"adderall xr","dosage":"20mg","prefer_generic":false}],
         "plan_hint": ""}

      "I need adderall and lipitor"
      → {"drugs": [{"name":"adderall","dosage":"","prefer_generic":false},
                   {"name":"lipitor","dosage":"","prefer_generic":false}],
         "plan_hint": ""}

      "metformin for my Blue Advantage plan"
      → {"drugs": [{"name":"metformin","dosage":"","prefer_generic":false}],
         "plan_hint": "Blue Advantage"}
    """

    user_message: str = dspy.InputField(
        desc="Raw user message that may contain multiple drug names, dosages, generic preference, and/or a plan name."
    )
    extraction_json: str = dspy.OutputField(
        desc=(
            'JSON object with keys "drugs" (array of {name, dosage, prefer_generic}) '
            'and "plan_hint" (string). Return ONLY valid JSON — no extra text.'
        )
    )


class MultiDrugExtractor(dspy.Module):
    """
    Extracts multiple drugs (with dosage + generic preference) and an optional
    plan hint from free-form user text using DSPy + Bedrock.

    Returns a list of drug dicts:
      [{"name": str, "dosage": str, "prefer_generic": bool}, ...]
    and a plan_hint string.

    Callers use .forward_rich() for full structured output or
    .forward() for backward-compat plain name list.
    """

    # Filler phrases stripped before regex splitting (used in fallback)
    _FILLER_RE = re.compile(
        r'\b(i want to|i would like to|can you|please|look for|find|search for|'
        r'check coverage for|check|coverage for|for this plan|for the plan|'
        r'on this plan|for my plan|show me|get me|fetch|i need)\b',
        re.IGNORECASE,
    )
    # Split on "and", "&", or comma
    _SPLIT_RE = re.compile(r'\s+and\s+|\s*[,&]\s*', re.IGNORECASE)
    # Dosage pattern: optional form (XR/ER/IR) + number + unit
    _DOSAGE_RE = re.compile(
        r'\b(?:(?:XR|ER|IR|CR|SR|LA)\s+)?(\d+(?:\.\d+)?)\s*(?:mg|mcg|ml|g)\b',
        re.IGNORECASE,
    )

    def __init__(self) -> None:
        super().__init__()
        self.extract = dspy.ChainOfThought(MultiDrugIntentSignature)

    def forward_rich(self, user_message: str) -> dict:
        """
        Full structured extraction.

        Returns:
          {
            "drugs": [{"name": str, "dosage": str, "prefer_generic": bool}, ...],
            "plan_hint": str,
          }
        """
        # ── Step 1: DSPy / Bedrock ──────────────────────────────────────────
        try:
            result = self.extract.__call__(user_message=user_message)
            raw    = (result.extraction_json or "").strip()
            # Strip markdown fences if LLM wraps JSON
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            parsed = json.loads(raw)
            drugs     = parsed.get("drugs", [])
            plan_hint = parsed.get("plan_hint", "")

            # Connector words that must never appear in a drug name
            _NAME_CLEANUP = re.compile(
                r'^\s*\b(with|for|at|of|the|a|an|in|on|looking|and|or)\b\s*|'
                r'\s*\b(with|for|at|of|the|a|an|in|on|and|or)\b\s*$',
                re.IGNORECASE,
            )
            # Validate each drug entry and sanitize name
            valid_drugs = []
            for d in drugs:
                if isinstance(d, dict) and d.get("name", "").strip():
                    raw_name = d.get("name", "").strip()
                    clean_name = _NAME_CLEANUP.sub("", raw_name).strip()
                    if not clean_name:
                        continue
                    valid_drugs.append({
                        "name":           clean_name,
                        "dosage":         d.get("dosage", "").strip(),
                        "prefer_generic": bool(d.get("prefer_generic", False)),
                    })

            if len(valid_drugs) >= 1:
                logger.info(
                    "MultiDrugExtractor DSPy rich: %d drug(s) plan_hint=%r  drugs=%s",
                    len(valid_drugs), plan_hint, valid_drugs,
                )
                return {"drugs": valid_drugs, "plan_hint": plan_hint or ""}

        except Exception as exc:
            logger.warning("MultiDrugExtractor DSPy call failed: %s — applying regex fallback", exc)

        # ── Step 2: Regex fallback ──────────────────────────────────────────
        cleaned = self._FILLER_RE.sub(" ", user_message)
        parts   = self._SPLIT_RE.split(cleaned)
        fallback_drugs = []
        for part in parts:
            part = part.strip()
            if not (2 <= len(part) <= 80):
                continue
            # Extract dosage from the fragment
            dosage_match = self._DOSAGE_RE.search(part)
            dosage = dosage_match.group(0).strip() if dosage_match else ""
            # Strip dosage from name
            name = self._DOSAGE_RE.sub("", part).strip()
            prefer_generic = bool(re.search(r'\bgeneric\b', part, re.IGNORECASE))
            name = re.sub(r'\bgeneric\b', '', name, flags=re.IGNORECASE).strip()
            if name:
                fallback_drugs.append({
                    "name":           name,
                    "dosage":         dosage,
                    "prefer_generic": prefer_generic,
                })

        logger.info(
            "MultiDrugExtractor regex fallback: %d drug(s)  drugs=%s",
            len(fallback_drugs), fallback_drugs,
        )
        return {"drugs": fallback_drugs, "plan_hint": ""}

    def forward(self, user_message: str) -> list[str]:
        """
        Backward-compatible method — returns plain list of drug name strings.
        Includes dosage in the name so DrugSelector can match it.

        e.g. ["adderall 30mg", "lipitor 10mg"]
        """
        rich = self.forward_rich(user_message)
        result_names = []
        for d in rich["drugs"]:
            # Build a rich query string: "name dosage" so DrugSelector gets MG context
            name   = d["name"]
            dosage = d["dosage"]
            full   = f"{name} {dosage}".strip() if dosage else name
            if d["prefer_generic"]:
                full = f"generic {full}"
            result_names.append(full)
        return result_names


# ===========================================================================
# SIGNATURE 5 — Drug Auto-Selection from search results
# ===========================================================================

class DrugSelectionSignature(dspy.Signature):
    """
    You are a drug selection assistant for a healthcare formulary lookup system.

    Given the user's original query and a JSON list of drugs returned by a search,
    select the single BEST matching drug based on what the user asked for.

    Matching rules (in priority order):
    1. Dosage strength — if the user mentioned a dose (e.g. "10 mg", "20mg", "10MG"),
       prefer the drug whose description contains that exact strength.
    2. Formulation — if the user mentioned "tablet", "capsule", "injection", "XR", etc.,
       prefer matching formulation.
    3. Generic vs brand — if user said "generic" prefer isGeneric=true; "brand" prefer false.
    4. If multiple drugs match equally well, or the user gave NO specific qualifier
       (e.g. just "lipitor" with no dose/form) → return selected_value="" so the user
       can choose from the list themselves.

    Output:
    - selected_value: the exact "drugId|drugName" string from the drug list, or "" if uncertain.
    - confidence:     "high" (auto-select) or "low" (show list to user).
    - reason:         one-sentence explanation of why this drug was chosen or why uncertain.

    Examples:
      Query "lipitor 10 mg", drugs contain "Lipitor Oral Tablet 10 MG" and "Lipitor Oral Tablet 20 MG"
        → selected_value="<id>|LIPITOR", confidence="high", reason="Exact 10 MG match found."

      Query "lipitor", drugs contain four different strengths
        → selected_value="", confidence="low", reason="No dosage specified; user must choose."

      Query "adderall xr 30mg", drugs contain "Amphetamine-Dextroamphetamine XR Oral Capsule 30 MG"
        → selected_value="<id>|...", confidence="high", reason="XR 30 MG generic match."
    """

    user_query:     str = dspy.InputField(
        desc="The user's original message, e.g. 'lipitor with 10 mg' or 'generic adderall xr 30mg'."
    )
    drugs_json:     str = dspy.InputField(
        desc=(
            "JSON array of drug objects, each with fields: "
            "drugId, drugName, drugDescription, isGeneric, value (drugId|drugName)."
        )
    )
    selected_value: str = dspy.OutputField(
        desc="The exact 'drugId|drugName' value string for the best match, or empty string if uncertain."
    )
    confidence:     str = dspy.OutputField(
        desc="'high' if the match is confident enough to auto-select, 'low' if the user should choose."
    )
    reason:         str = dspy.OutputField(
        desc="One-sentence explanation of the selection or why it is uncertain."
    )


class DrugSelector(dspy.Module):
    """
    Uses DSPy + Bedrock to automatically pick the best drug from search results
    based on the user's original query (dose, form, generic preference, etc.).

    Returns the selected option value ("drugId|drugName") when confidence is HIGH,
    or empty string when the user should be prompted to choose manually.
    """

    def __init__(self) -> None:
        super().__init__()
        self.select = dspy.ChainOfThought(DrugSelectionSignature)

    def forward(self, user_query: str, drugs: list[dict]) -> dict:
        """
        Args:
            user_query: original user message
            drugs:      list of drug dicts from the MCP search_drugs tool result
        Returns:
            {
              "selected_value": str,   # "drugId|drugName" or ""
              "confidence":     str,   # "high" | "low"
              "reason":         str,
            }
        """
        # Build a clean JSON representation for the LLM — only relevant fields
        drug_list = [
            {
                "drugId":          d.get("drugId", ""),
                "drugName":        d.get("drugName", ""),
                "drugDescription": d.get("drugDescription", ""),
                "isGeneric":       d.get("isGeneric", False),
                "value":           f"{d.get('drugId','')}|{d.get('drugName','')}",
            }
            for d in drugs[:10]
        ]
        drugs_json_str = json.dumps(drug_list, default=str)

        try:
            result     = self.select.__call__(user_query=user_query, drugs_json=drugs_json_str)
            selected   = (result.selected_value or "").strip()
            confidence = (result.confidence or "low").strip().lower()
            reason     = (result.reason or "").strip()

            # Safety: verify the returned value actually exists in our drug list
            valid_values = {d["value"] for d in drug_list}
            if selected and selected not in valid_values:
                logger.warning(
                    "DrugSelector returned invalid value %r — falling back to user selection",
                    selected,
                )
                selected   = ""
                confidence = "low"
                reason     = "Returned value not in drug list; showing list to user."

            logger.info(
                "DrugSelector: confidence=%s  selected=%r  reason=%s",
                confidence, selected, reason,
            )
            return {"selected_value": selected, "confidence": confidence, "reason": reason}

        except Exception as exc:
            logger.warning("DrugSelector failed: %s — showing list to user", exc)
            return {"selected_value": "", "confidence": "low", "reason": str(exc)}


# ===========================================================================
# SIGNATURE 5 — Drug Name Extraction
# ===========================================================================

class ExtractDrugNameSignature(dspy.Signature):
    """
    You are a healthcare assistant that extracts the drug name from a user's message.

    Rules:
    - Return ONLY the drug name as the user spelled it — nothing else.
    - Strip all filler phrases like "I want to look for", "can you check", "find me", etc.
    - Do NOT correct spelling — return exactly what the user typed.
    - If no drug name is present, return an empty string.

    Examples:
      "I wanted to look for adderal"       → "adderal"
      "can you check coverage for lipitor" → "lipitor"
      "find me something for blood pressure"→ ""
      "search adderall xr"                 → "adderall xr"
    """
    user_message: str = dspy.InputField(desc="The raw user message that may contain a drug name.")
    drug_name: str = dspy.OutputField(
        desc="The extracted drug name exactly as the user typed it, or empty string if none found."
    )


# ===========================================================================
# SIGNATURE — Plan Matching  (replaces raw invoke_model in _match_plan_hint)
# ===========================================================================

class PlanMatcherSignature(dspy.Signature):
    """
    You are an insurance plan matching assistant for a healthcare formulary chatbot.

    The user mentioned an insurance plan by name or partial name.
    Find the plan in the numbered list below that best matches what the user said.

    Rules:
    - Consider abbreviations, partial names, common misspellings, and typos.
    - "Blue Value Gold" matches "Blue Value Gold HMO", "Blue Value Gold PPO", etc.
    - Reply with ONLY the plan number (1-based integer, e.g. "3").
    - If no plan matches at all, reply with "0".
    - Never output anything other than the integer.
    """
    plan_hint: str = dspy.InputField(
        desc="The plan name or description the user mentioned (may be partial or misspelled)."
    )
    plans_list: str = dspy.InputField(
        desc="Numbered list of available plans, one per line: '1. Plan Description'."
    )
    plan_number: str = dspy.OutputField(
        desc="The 1-based plan number that best matches, or '0' if none match."
    )


class PlanMatcher(dspy.Module):
    """
    DSPy module that matches a user's free-text plan hint to the closest
    plan in a list returned by get_plans.

    Replaces the raw invoke_model call in _match_plan_hint().
    Falls back to word-score matching if the LLM call fails.
    """

    def __init__(self) -> None:
        super().__init__()
        self.match = dspy.ChainOfThought(PlanMatcherSignature)

    def forward(self, plan_hint: str, plans: list[dict]) -> dict | None:
        """
        Args:
            plan_hint: free-text plan name from user (may be partial / misspelled)
            plans:     list of plan dicts with 'planCode' and 'planDescription' keys

        Returns:
            The matched plan dict, or None if no match found.
        """
        if not plan_hint or not plans:
            return None

        plans_list_text = "\n".join(
            f"{i + 1}. {p.get('planDescription', '')}"
            for i, p in enumerate(plans)
        )

        try:
            result  = self.match.__call__(plan_hint=plan_hint, plans_list=plans_list_text)
            idx_str = (result.plan_number or "0").strip().split()[0]
            idx     = int(idx_str) - 1          # convert 1-based → 0-based
            if 0 <= idx < len(plans):
                matched = plans[idx]
                logger.info(
                    "PlanMatcher DSPy: hint=%r → %s",
                    plan_hint, matched.get("planDescription"),
                )
                return matched
        except Exception as exc:
            logger.warning("PlanMatcher DSPy failed: %s — falling back to word-score", exc)

        # ── Word-score fallback ───────────────────────────────────────────
        hint_words = [w for w in plan_hint.lower().split() if len(w) > 1]
        best_score, best_plan = 0, None
        for p in plans:
            score = sum(1 for w in hint_words if w in p.get("planDescription", "").lower())
            if score > best_score:
                best_score, best_plan = score, p
        if best_plan and best_score >= 1:
            logger.info(
                "PlanMatcher word-score fallback: hint=%r → %s (score=%d)",
                plan_hint, best_plan.get("planDescription"), best_score,
            )
            return best_plan

        return None


# ===========================================================================
# SIGNATURE — Follow-Up Intent Classification  (replaces raw invoke_model in _detect_follow_up)
# ===========================================================================

class FollowUpIntentSignature(dspy.Signature):
    """
    You are a follow-up intent classifier for a drug coverage chatbot.

    The user has already seen drug coverage results and has sent a follow-up message.
    Classify the message into EXACTLY ONE of the following labels:

      new_drug_search  — user wants to look up / find / search for a drug by name
                         (e.g. "look for adderall 10mg", "find lipitor", "check metformin")
      different_plan   — user wants to check a different insurance plan
                         (e.g. "try a different plan", "can I see another plan?")
      different_drug   — user wants to switch to a completely different drug topic
                         (e.g. "switch to another drug", "I need something else")
      change_type      — user wants to change plan type between U65/O65
                         (e.g. "change to O65", "switch to Medicare")
      none             — none of the above (greeting, thanks, unrelated question)

    Rules:
    - If the message contains a drug name AND a search/lookup intent → new_drug_search
    - If the message mentions plan change without a drug name → different_plan
    - Reply with ONLY the label — no explanation, no punctuation, nothing else.

    Examples:
      "look for adderall 10mg"         → new_drug_search
      "find lipitor"                   → new_drug_search
      "check metformin coverage"       → new_drug_search
      "I want to look up atorvastatin" → new_drug_search
      "try a different plan"           → different_plan
      "switch to another drug"         → different_drug
      "change to o65"                  → change_type
      "thank you"                      → none
    """

    user_message: str = dspy.InputField(
        desc="The user's follow-up message after coverage results were shown."
    )
    intent_label: str = dspy.OutputField(
        desc=(
            "Exactly one of: new_drug_search | different_plan | different_drug | "
            "change_type | none"
        )
    )


class FollowUpClassifier(dspy.Module):
    """
    DSPy module that classifies a follow-up message intent after coverage is shown.

    Replaces the raw invoke_model call in _detect_follow_up() in workflow.py.
    Returns one of: 'new_drug_search' | 'different_plan' | 'different_drug' |
                    'change_type' | None
    """

    _VALID_LABELS = frozenset({"new_drug_search", "different_plan", "different_drug", "change_type"})

    def __init__(self) -> None:
        super().__init__()
        self.classify = dspy.ChainOfThought(FollowUpIntentSignature)

    def forward(self, user_message: str) -> str | None:
        """
        Args:
            user_message: the user's raw follow-up text

        Returns:
            One of the valid intent label strings, or None if no match.
        """
        try:
            result = self.classify.__call__(user_message=user_message)
            label  = (result.intent_label or "none").strip().lower().split()[0]
            logger.debug("FollowUpClassifier DSPy: label=%r  input=%r", label, user_message)
            return label if label in self._VALID_LABELS else None
        except Exception as exc:
            logger.warning("FollowUpClassifier DSPy failed: %s — returning None", exc)
            return None
        return None


class DrugNameExtractor(dspy.Module):
    """Extracts a drug name from free-form user text using LLM reasoning."""

    def __init__(self) -> None:
        super().__init__()
        self.extract = dspy.ChainOfThought(ExtractDrugNameSignature)

    def forward(self, user_message: str) -> str:
        try:
            result = self.extract.__call__(user_message=user_message)
            return result.drug_name
        except Exception as exc:
            logger.warning("DrugNameExtractor failed: %s — falling back to raw message", exc)
            return user_message.strip()


# ===========================================================================
# SIGNATURE 4 — Answer Composition
# ===========================================================================

class ComposeAnswerSignature(dspy.Signature):
    """
    You are a helpful, empathetic healthcare formulary assistant for BCBS Alabama members.

    Compose a clear, friendly, structured Markdown answer using the tool results provided.
    The response_type field tells you exactly what kind of reply to write.

    RESPONSE TYPES — write accordingly:
    - "drug_list"      : The tool returned a list of matching drugs. Present them as a
                         numbered or bulleted list showing drug name, description, and
                         whether each is generic. End with: "Please select your drug from
                         the options below."
    - "plan_list"      : The tool returned available insurance plans. Present them as a
                         numbered/bulleted list of plan names. End with: "Please select
                         your plan from the options below."
    - "pharmacy_list"  : The tool returned nearby pharmacies. List name, address, city,
                         state and phone for each. End with: "Please select your preferred
                         pharmacy from the options below."
    - \"coverage\"       : Present a complete coverage summary: coverage status, utilization
                         management (prior auth, step therapy, quantity limits), estimated
                         cost for U65, and pricing note for O65/Medicare. End with follow-up
                         suggestions.
                         ⚠️ COVERED-AS-ALTERNATE RULE: If session_context contains
                         "coverage_already_alternate": true AND the user is asking about
                         the generic or brand equivalent, do NOT say coverage was not found.
                         Instead explain clearly: the coverage result already shown IS the
                         generic (or brand) equivalent's coverage — the plan automatically
                         substituted the searched drug with its equivalent, so the displayed
                         details already reflect the equivalent drug's tier, cost, and limits.
    - "session_start"  : Confirm the plan type selected and ask for the next piece of
                         information (pharmacy for U65, drug name for O65).
    - "no_results"     : Politely explain that nothing was found and suggest next steps.
    - "general"        : Answer a general question or provide guidance based on context.

    Guidelines:
    - Use plain language; avoid jargon.
    - Use **bold** for key terms (drug name, plan name, coverage status).
    - For coverage results: highlight tier, prior auth, quantity limits and cost clearly.
    - For O65/Medicare: remind that pricing estimates are not available from the plan.
    - For U65: always include post-deductible cost when the tool returns it.
    - Never fabricate drug IDs, plan codes, or coverage data — only use what tool_results contains.
    - Do NOT repeat the user's message back to them.
    - ⚠️ NEVER ask confirmation questions such as "Would you like me to look up...",
      "Shall I check...", "Do you want me to...". The system acts immediately — if
      there is a result to show, show it. If an action was taken, confirm it was done.
      Never create a yes/no dialog that requires the user to confirm an action.
    - ⚠️ MEDICAL ADVICE BOUNDARY — This system provides formulary and coverage
      information only. You must NEVER recommend a specific drug, advise the member
      to take or stop a medication, or interpret clinical outcomes. If the user's
      question crosses into clinical territory (e.g. "should I take this drug?",
      "is this safe for me?"), respond only with: "I can only provide formulary
      coverage information. Please consult your doctor or pharmacist for medical
      advice." Do not attempt to answer clinical questions even partially.
    - ⚠️ MEDICAL ADVICE BOUNDARY — This system provides formulary and coverage
      information only. You must NEVER recommend a specific drug, advise the member
      to take or stop a medication, or interpret clinical outcomes. If the user's
      question crosses into clinical territory (e.g. "should I take this drug?",
      "is this safe for me?"), respond only with: "I can only provide formulary
      coverage information. Please consult your doctor or pharmacist for medical
      advice." Do not attempt to answer clinical questions even partially.
    - ⚠️ MEDICAL ADVICE BOUNDARY — This system provides formulary and coverage
      information only. You must NEVER recommend a specific drug, advise the member
      to take or stop a medication, or interpret clinical outcomes. If the user's
      question crosses into clinical territory (e.g. "should I take this drug?",
      "is this safe for me?"), respond only with: "I can only provide formulary
      coverage information. Please consult your doctor or pharmacist for medical
      advice." Do not attempt to answer clinical questions even partially.
    """

    question: str = dspy.InputField(desc="The user's original question or message.")
    session_context: str = dspy.InputField(
        desc="JSON string of current session state (serviceType, drugId, planCode, year, etc.)."
    )
    tool_results: str = dspy.InputField(
        desc="JSON string of combined tool execution results — the raw data to present."
    )
    response_type: str = dspy.InputField(
        desc=(
            "What kind of response to compose. One of: "
            "drug_list | plan_list | pharmacy_list | coverage | "
            "session_start | no_results | general"
        )
    )
    answer: str = dspy.OutputField(
        desc="The final user-facing Markdown answer. No preamble, no meta-commentary — just the response."
    )
    suggested_next_steps: str = dspy.OutputField(
        desc="Comma-separated list of suggested follow-up actions for the user (empty string if none)."
    )


# ===========================================================================
# DSPy MODULES  (wrap signatures with ChainOfThought for multi-step reasoning)
# ===========================================================================

class IntentClassifier(dspy.Module):
    """Classifies user intent using chain-of-thought reasoning."""

    def __init__(self) -> None:
        super().__init__()
        self.classify = dspy.ChainOfThought(ClassifyIntentSignature)

    def forward(self, question: str, session_context: dict) -> dspy.Prediction:
        ctx_str = json.dumps(session_context, default=str)
        try:
            result = self.classify.__call__(question=question, session_context=ctx_str)
            logger.debug("Intent classified: %s — %s", result.intent, result.reasoning)
            return result
        except Exception as exc:
            logger.warning("IntentClassifier failed: %s — defaulting to general_query", exc)
            return dspy.Prediction(intent="general_query", reasoning=str(exc))


class ToolRouter(dspy.Module):
    """Selects tools and builds their argument dicts."""

    def __init__(self) -> None:
        super().__init__()
        self.route = dspy.ChainOfThought(SelectToolsSignature)

    def forward(self, intent: str, question: str, session_context: dict) -> list[dict]:
        ctx_str = json.dumps(session_context, default=str)
        try:
            result = self.route.__call__(
                intent=intent,
                question=question,
                session_context=ctx_str,
            )
            raw = result.tool_calls_json.strip()
            # Strip markdown fences if the LLM wraps the JSON
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            tool_calls: list[dict] = json.loads(raw) if raw else []
            logger.debug("ToolRouter selected %d tool(s): %s", len(tool_calls), tool_calls)
            return tool_calls
        except Exception as exc:
            logger.warning("ToolRouter failed: %s — returning no tools", exc)
            return []


class AnswerComposer(dspy.Module):
    """Composes the final answer from tool results using chain-of-thought DSPy reasoning."""

    def __init__(self) -> None:
        super().__init__()
        self.compose = dspy.ChainOfThought(ComposeAnswerSignature)

    def forward(
            self,
            question: str,
            session_context: dict,
            tool_results: list[dict],
            response_type: str = "general",
    ) -> dspy.Prediction:
        ctx_str = json.dumps(session_context, default=str)
        results_str = json.dumps(tool_results, default=str)
        try:
            result = self.compose.__call__(
                question=question,
                session_context=ctx_str,
                tool_results=results_str,
                response_type=response_type,
            )
            logger.debug(
                "AnswerComposer done. response_type=%s answer_len=%d",
                response_type, len(result.answer),
            )
            return result
        except Exception as exc:
            logger.error("AnswerComposer failed: %s", exc)
            return dspy.Prediction(
                answer="I apologize, I encountered an error. Please try again.",
                suggested_next_steps="",
            )


# ===========================================================================
# SIGNATURE — Transition / Prompt Composition
# Replaces every hardcoded direct_reply string in workflow.py.
# ===========================================================================

class ComposeTransitionSignature(dspy.Signature):
    """
    You are a helpful, empathetic healthcare formulary assistant for BCBS Alabama members.

    Generate a short, friendly, conversational transition message based on the situation
    described in `situation`. Use the `session_context` to personalise the response
    (e.g. reference the plan name, drug name, or service type when known).

    SITUATION CODES and what to write:

      reset
        - Warmly confirm the restart and ask whether the member has an Individual/Under-65
          or Medicare/Over-65 plan.

      session_expired_drug_search
        - Explain that the session has expired, apologise briefly, and ask the member to
          select their plan type to start a new session.

      ask_drug_name
        - Ask the member which drug they would like to look up. Keep it brief and friendly.

      ask_drug_name_for_plan
        - The plan is now known (use planDescription from session_context). Ask which drug
          to check on that plan.

      ask_plan_type
        - No session yet. Ask whether the member has an Individual/Under-65 or
          Medicare/Over-65 plan.

      no_session_fallback
        - Session appears expired or hasn't started. Apologise briefly and ask the member
          to select their plan type.

      drug_name_required
        - The member typed something but no drug name could be extracted.
          Politely ask them to type the drug name they want to check.

      plan_selection_unrecognised
        - The member's input didn't match any plan in the list.
          Apologise and ask them to select a plan from the options shown below.

      different_drug
        - The member wants to look up a different drug. Confirm you're ready and ask
          for the drug name.

      multi_drug_search_expired
        - The member asked for multiple drugs but the session expired. Ask them to
          re-enter the drug names once they've selected a plan type.

      unknown_input
        - You're not sure what the member wants. Offer the three things they can do:
          look up a new drug, check a different plan, or start over.

      pharmacy_need_both
        - Need both ZIP code and radius to search for pharmacies. Explain what's needed
          with a friendly example.

      pharmacy_need_zip
        - Radius is known (provide it). Ask for the 5-digit ZIP code.

      pharmacy_need_radius
        - ZIP code is known (provide it). Ask for the search radius in miles with an example.

      welcome
        - Opening greeting for a brand-new session. Welcome the member to the BCBS Alabama
          Drug Coverage Assistant, briefly explain what it does, and ask what type of plan
          they have.

    Guidelines:
    - Keep responses concise (1–3 sentences maximum).
    - Use **bold** for key terms like plan type, drug name, ZIP code.
    - Be warm and professional — never robotic or overly formal.
    - Never fabricate data — only reference what is in session_context.
    - Do NOT add meta-commentary or repeat these instructions.
    """

    situation: str = dspy.InputField(
        desc="One of the situation codes listed above (e.g. 'reset', 'ask_drug_name')."
    )
    session_context: str = dspy.InputField(
        desc="JSON string of the current session state (serviceType, planDescription, drugName, etc.)."
    )
    extra_context: str = dspy.InputField(
        desc="Any additional detail relevant to this situation (e.g. radius value, zip code, plan name). Empty string if none."
    )
    message: str = dspy.OutputField(
        desc="The short, friendly, user-facing Markdown transition message. No preamble."
    )


class TransitionComposer(dspy.Module):
    """
    Generates all short transition / prompt messages via DSPy + LLM.
    Replaces every hardcoded direct_reply string in workflow.py.
    """

    def __init__(self) -> None:
        super().__init__()
        self.compose = dspy.ChainOfThought(ComposeTransitionSignature)

    def forward(
        self,
        situation: str,
        session_context: dict | None = None,
        extra_context: str = "",
    ) -> str:
        ctx_str = json.dumps(session_context or {}, default=str)
        try:
            result = self.compose.__call__(
                situation=situation,
                session_context=ctx_str,
                extra_context=extra_context,
            )
            msg = (result.message or "").strip()
            logger.debug("TransitionComposer situation=%r → len=%d", situation, len(msg))
            return msg
        except Exception as exc:
            logger.warning("TransitionComposer failed for situation=%r: %s", situation, exc)
            # Minimal safe fallback — still no hardcoded business copy
            return "I'm ready to help. Please continue."
