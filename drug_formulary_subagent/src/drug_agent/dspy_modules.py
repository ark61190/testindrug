from __future__ import annotations
import json, re
from typing import Any
from .models import ParsedRequest, DrugMention

try:
    import dspy
except ImportError:  # tests can exercise deterministic fallback without optional dependency
    dspy = None

if dspy:
    class RequestInterpretationSignature(dspy.Signature):
        """Interpret a drug formulary request and return strict JSON matching ParsedRequest.

        Extract medication base names only. Never include conversational/request wording
        such as "show me", "tell me", "give me", "coverage results for", "details for",
        "price of", "cost of", "under my insurance", or "under my plan" in a drug name.
        Keep strength and form in their separate fields. Never create IDs or coverage facts.

        Examples:
        - "Show me the coverage results for Lipitor" -> drug name "Lipitor"
        - "Give me details for Jardiance 10 mg" -> name "Jardiance", strength "10 mg"
        - "Show coverage for Lipitor and Metformin 500 mg" -> two drug mentions:
          Lipitor; Metformin with strength 500 mg
        - "How much is Ozempic 0.5 mg at CVS?" -> pricing, Ozempic, 0.5 mg, CVS
        """
        latest_message: str = dspy.InputField()
        active_state_json: str = dspy.InputField()
        parsed_request_json: str = dspy.OutputField(
            desc="Strict JSON matching ParsedRequest. Every drugs[].name must be only the bare medication name."
        )

    class DrugNameRepairSignature(dspy.Signature):
        """Repair a malformed drug-name extraction.

        Return only the medication base name explicitly present in the original message.
        Remove request wording, coverage/price wording, plan wording, dose, form, pharmacy,
        ZIP code, and sentence fragments. Do not guess a drug that was not written.
        """
        original_message: str = dspy.InputField()
        failed_candidate: str = dspy.InputField()
        corrected_drug_name: str = dspy.OutputField(desc="Bare medication base name only")


    class IntentClassificationSignature(dspy.Signature):
        """Classify a formulary message using the active private session context.

        Return only allowed intents and request types. Do not extract or invent IDs,
        coverage facts, plan codes, drug IDs, or pharmacy NPIs.
        """
        latest_message: str = dspy.InputField()
        active_state_json: str = dspy.InputField()
        classification_json: str = dspy.OutputField(
            desc='Strict JSON: {"intent": allowed intent, "request_type": allowed request type, "confidence": 0..1}'
        )

    class FormularyEntityExtractionSignature(dspy.Signature):
        """Extract only entities explicitly written in the latest message.

        Medication names must be bare base names. Strength/form, pharmacy, ZIP,
        radius, option numbers, and correction/removal fields must be separate.
        Never invent IDs or coverage facts.
        """
        latest_message: str = dspy.InputField()
        entity_json: str = dspy.OutputField(
            desc='Strict JSON matching ParsedRequest entity fields; bare medication names only.'
        )

    class FollowupResolutionSignature(dspy.Signature):
        """Resolve pronouns and follow-up references against private session state.

        Examples include: it, that drug, the first one, the other one, there,
        Walgreens instead, I meant 25 mg. Reference only objects that exist in state.
        """
        latest_message: str = dspy.InputField()
        active_state_json: str = dspy.InputField()
        resolution_json: str = dspy.OutputField(
            desc='Strict JSON with resolved_references and changed_fields. Never create IDs.'
        )

    class ToolPlanSignature(dspy.Signature):
        """Propose a formulary tool plan using only the supplied live MCP catalog.

        The proposal is advisory. Do not invent tools or internal identifiers.
        Use symbolic references such as $drugIdFrom:0 for values from earlier steps.
        """
        parsed_request_json: str = dspy.InputField()
        active_state_json: str = dspy.InputField()
        tool_catalog_json: str = dspy.InputField()
        proposed_plan_json: str = dspy.OutputField(
            desc='Strict JSON: {"steps":[{"tool":str,"arguments":object,"depends_on":[]}]}'
        )

    class ClarificationSignature(dspy.Signature):
        """Write one concise member-facing clarification from sanitized options.

        Never expose option values, plan codes, drug IDs, NPIs, or other internal IDs.
        """
        user_message: str = dspy.InputField()
        pending_selection_json: str = dspy.InputField()
        clarification: str = dspy.OutputField()

    class ToolErrorRecoverySignature(dspy.Signature):
        """Classify a sanitized tool failure into an allowed recovery action.

        Allowed actions: retry_once, ask_clarification, use_deterministic_fallback,
        or fail_safely. Never claim the lookup succeeded.
        """
        tool_name: str = dspy.InputField()
        sanitized_error_json: str = dspy.InputField()
        recovery_json: str = dspy.OutputField(
            desc='Strict JSON with action and optional user_message.'
        )

    class ToolResultInterpretationSignature(dspy.Signature):
        """Interpret validated Java MCP facts without changing their meaning.

        Return a structured member-facing summary. Never infer missing coverage,
        pricing, tier, PA, ST, or QL values.
        """
        user_message: str = dspy.InputField()
        validated_results_json: str = dspy.InputField()
        interpretation_json: str = dspy.OutputField()

    class GroundedResponseSignature(dspy.Signature):
        """Compose a concise answer using only supplied validated tool results and response hints. Never show internal IDs."""
        user_message: str = dspy.InputField()
        validated_results_json: str = dspy.InputField()
        response_hints_json: str = dspy.InputField()
        answer: str = dspy.OutputField()

class RequestInterpreter:
    def __init__(self, lm: Any | None = None):
        self.lm = lm
        self.program = dspy.Predict(RequestInterpretationSignature) if dspy and lm is not None else None
        self.intent_program = dspy.Predict(IntentClassificationSignature) if dspy and lm is not None else None
        self.entity_program = dspy.Predict(FormularyEntityExtractionSignature) if dspy and lm is not None else None
        self.followup_program = dspy.Predict(FollowupResolutionSignature) if dspy and lm is not None else None
        self.repair_program = dspy.Predict(DrugNameRepairSignature) if dspy and lm is not None else None
        if self.program is not None:
            self.program.demos = [
                dspy.Example(
                    latest_message="Show me the coverage results for Lipitor?",
                    active_state_json="{}",
                    parsed_request_json='{"request_type":"new_request","intent":"coverage","drugs":[{"name":"Lipitor","strength":null,"form":null}]}',
                ).with_inputs("latest_message", "active_state_json"),
                dspy.Example(
                    latest_message="Give me details for Jardiance 10 mg.",
                    active_state_json="{}",
                    parsed_request_json='{"request_type":"new_request","intent":"coverage","drugs":[{"name":"Jardiance","strength":"10 mg","form":null}]}',
                ).with_inputs("latest_message", "active_state_json"),
                dspy.Example(
                    latest_message="Show coverage for Lipitor and Metformin 500 mg.",
                    active_state_json="{}",
                    parsed_request_json='{"request_type":"new_request","intent":"coverage","drugs":[{"name":"Lipitor","strength":null,"form":null},{"name":"Metformin","strength":"500 mg","form":null}]}',
                ).with_inputs("latest_message", "active_state_json"),
                dspy.Example(
                    latest_message="How much is Ozempic 0.5 mg at CVS?",
                    active_state_json="{}",
                    parsed_request_json='{"request_type":"new_request","intent":"pricing","drugs":[{"name":"Ozempic","strength":"0.5 mg","form":null}],"pharmacy_names":["CVS"]}',
                ).with_inputs("latest_message", "active_state_json"),
            ]

    def __call__(self, message: str, active_state: dict[str, Any]) -> ParsedRequest:
        if self.program:
            state_json = json.dumps(active_state, default=str)
            try:
                with dspy.context(lm=self.lm):
                    classification = json.loads(self.intent_program(
                        latest_message=message, active_state_json=state_json
                    ).classification_json)
                    entities = json.loads(self.entity_program(latest_message=message).entity_json)
                    resolution = json.loads(self.followup_program(
                        latest_message=message, active_state_json=state_json
                    ).resolution_json)
                merged = dict(entities or {})
                merged["intent"] = classification.get("intent", merged.get("intent", "coverage"))
                merged["request_type"] = classification.get("request_type", merged.get("request_type", "new_request"))
                merged["resolved_references"] = resolution.get("resolved_references", {})
                merged["changed_fields"] = resolution.get("changed_fields", {})
                parsed = ParsedRequest.model_validate(merged)
            except Exception:
                # A modular LLM failure falls back to the original all-in-one DSPy
                # extractor, then deterministic parsing if that output is invalid.
                try:
                    with dspy.context(lm=self.lm):
                        result = self.program(latest_message=message, active_state_json=state_json)
                    parsed = ParsedRequest.model_validate_json(result.parsed_request_json)
                except Exception:
                    parsed = self.rule_based(message, active_state)
            return self._sanitize_parsed(parsed, message)
        return self._sanitize_parsed(self.rule_based(message, active_state), message)


    REQUEST_NOISE_PATTERNS = (
        r"\bshow\s+me\b", r"\btell\s+me\b", r"\bgive\s+me\b",
        r"\bcan\s+you\b", r"\bcould\s+you\b", r"\bwould\s+you\b", r"\bwhether\b",
        r"\bplease\b", r"\blook\s+up\b", r"\blookup\b", r"\bcheck\b",
        r"\bshow\b", r"\bfind\b", r"\bcoverage\s+results?\s+(?:for|of)\b",
        r"\bcoverage\s+details?\s+(?:for|of)\b", r"\bdetails?\s+(?:for|of|about)\b",
        r"\bcoverage\s+(?:for|of)\b", r"\bprice\s+(?:for|of)\b",
        r"\bcost\s+(?:for|of)\b", r"\bformulary\s+(?:results?|details?|information)\s+(?:for|of|about)\b", r"\bformulary\s+details?\s+for\b",
        r"\bunder\s+my\s+(?:health\s+)?(?:insurance|plan|coverage)\b",
        r"\bunder\s+the\s+plan\b", r"\bis\s+covered\b", r"\bcovered\b",
        r"\bcoverage\b", r"\bresults?\b", r"\binformation\b", r"\bformulary\b", r"\bplease\b",
    )
    SUSPICIOUS_DRUG_WORDS = {
        "show", "tell", "give", "coverage", "result", "results", "detail", "details",
        "insurance", "plan", "price", "cost", "covered", "formulary", "information",
    }

    @classmethod
    def normalize_drug_candidate(cls, value: str) -> str:
        candidate = (value or "").strip(" \t\r\n,;:.?!-")
        for pattern in cls.REQUEST_NOISE_PATTERNS:
            candidate = re.sub(pattern, " ", candidate, flags=re.I)
        candidate = re.sub(r"\s+", " ", candidate).strip()
        while True:
            updated = re.sub(r"^(?:me|the|a|an|for|of|about)\s+", "", candidate, flags=re.I)
            if updated == candidate:
                break
            candidate = updated
        candidate = re.sub(r"\s+(?:for me|please|is)$", "", candidate, flags=re.I)
        candidate = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|%)\b", " ", candidate, flags=re.I)
        candidate = re.sub(r"\b(?:tablet|capsule|injection|solution|cream|patch)s?\b", " ", candidate, flags=re.I)
        candidate = re.sub(r"\s+", " ", candidate).strip(" ,.?-")
        return candidate

    @classmethod
    def is_valid_drug_candidate(cls, value: str) -> bool:
        if not value or len(value) > 80:
            return False
        words = set(re.findall(r"[a-z]+", value.lower()))
        return not bool(words & cls.SUSPICIOUS_DRUG_WORDS)

    def _sanitize_parsed(self, parsed: ParsedRequest, original_message: str) -> ParsedRequest:
        cleaned = []
        for drug in parsed.drugs:
            candidate = self.normalize_drug_candidate(drug.name)
            if not self.is_valid_drug_candidate(candidate) and self.repair_program is not None:
                with dspy.context(lm=self.lm):
                    repaired = self.repair_program(
                        original_message=original_message, failed_candidate=drug.name
                    ).corrected_drug_name
                candidate = self.normalize_drug_candidate(repaired)
            if self.is_valid_drug_candidate(candidate):
                cleaned.append(DrugMention(name=candidate, strength=drug.strength, form=drug.form))
        parsed.drugs = cleaned
        return parsed

    @staticmethod
    def rule_based(message: str, active_state: dict[str, Any]) -> ParsedRequest:
        low = message.lower().strip()
        intent = "coverage"
        if any(term in low for term in ["price", "cost", "pay", "cheapest", "how much"]):
            intent = "pricing"
        if low.startswith("compare") and any(chain in low for chain in ["cvs", "walgreens", "publix", "walmart", "rite aid", "costco", "kroger", "target", "sam's club"]):
            intent = "pricing"
        if "tier" in low:
            intent = "tier"
        if "prior authorization" in low or "need approval" in low or "require approval" in low:
            intent = "prior_authorization"
        if "step therapy" in low:
            intent = "step_therapy"
        if "quantity limit" in low:
            intent = "quantity_limit"
        if "restriction" in low:
            intent = "restrictions"
        if low.startswith("what does") or low.startswith("what is prior authorization"):
            intent = "explain_term"

        zip_match = re.search(r"\b(\d{5})\b", message)
        radius_match = re.search(r"\b(\d{1,2})\s*(?:mile|miles|mi)\b", low)
        chains = [
            c for c in ["CVS", "Walgreens", "Publix", "Walmart", "Rite Aid", "Costco", "Kroger", "Target", "Sam's Club"]
            if c.lower() in low
        ]

        nums = []
        if re.fullmatch(r"(?:#|option\s*)?\d+", low):
            nums = [int(re.search(r"\d+", low).group())]
        elif active_state.get("pending_selection"):
            nums = [int(x) for x in re.findall(r"(?:option\s*|#)?(\d+)", low)]

        req_type = "new_request"
        if "also" in low:
            req_type = "extend_existing_request"
        if "instead" in low or "different pharmacy" in low or "change pharmacy" in low or "switch pharmacy" in low:
            req_type = "modify_existing_request"
        if "i meant" in low or re.search(r"\bnot\b", low):
            req_type = "correction"
        if active_state.get("pending_selection") and (nums or zip_match):
            req_type = "clarification_answer"

        if intent == "explain_term":
            return ParsedRequest(
                request_type="related_general_question",
                intent=intent,
                pharmacy_names=chains,
                zip_code=zip_match.group(1) if zip_match else None,
                radius=int(radius_match.group(1)) if radius_match else None,
                selected_option_numbers=nums,
            )

        # Replace pharmacy chains and location/plan clauses before splitting drug clauses.
        work = message
        for chain in chains:
            work = re.sub(re.escape(chain), " ", work, flags=re.I)
        work = re.sub(r"\b(?:zip|zipcode)\s*[:#-]?\s*\d{5}\b", " ", work, flags=re.I)
        work = re.sub(r"\b\d{5}\b", " ", work)
        work = re.sub(r"\b(?:within|near)\s+\d{1,2}\s*(?:mile|miles|mi)\b", " ", work, flags=re.I)
        work = re.sub(r"\b(?:at|near)\s*(?:and\s*)?(?=$|[,?.])", " ", work, flags=re.I)
        work = re.sub(
            r"^(?:please\s+)?(?:which pharmacy is cheapest for|is there a quantity limit for|show me the coverage results for|show me coverage results for|show me the coverage details for|show me coverage details for|give me the coverage results for|give me coverage results for|give me the details for|give me details for|tell me the coverage results for|tell me coverage results for|can you show me the coverage results for|could you show me the coverage results for|compare|check|look up|lookup|show me|show|tell me|give me|is|are|does|do|what tier is|how much is|how much will i pay for)\s+",
            "",
            work.strip(),
            flags=re.I,
        )
        work = re.sub(r"\b(?:covered|coverage results?|coverage details?|details?|under my insurance|under my plan|under the plan|require prior authorization|need prior authorization|need approval|require approval|step therapy|quantity limit|restrictions?)\b", " ", work, flags=re.I)
        work = re.sub(r"\b(?:at|near)\s*$", " ", work, flags=re.I)

        clauses = [c.strip(" ,.?-") for c in re.split(r"\s*(?:,|\band\b|\bvs\.?\b|&)\s*", work, flags=re.I)]
        drugs = []
        for clause in clauses:
            clause = re.sub(r"^(?:also|for|the|a|an)\s+", "", clause.strip(), flags=re.I)
            clause = re.sub(r"\s+(?:at|near|from)\s*$", "", clause, flags=re.I)
            clause = re.sub(r"\s+", " ", clause).strip()
            if not clause or clause.lower() in {"all", "both", "pharmacies", "pharmacy", "my plan"}:
                continue
            match = re.fullmatch(
                r"([A-Za-z][A-Za-z0-9' -]*?)(?:\s+(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml)))?(?:\s+(tablet|capsule|injection|solution))?",
                clause,
                re.I,
            )
            if not match:
                continue
            name = match.group(1).strip()
            name = re.sub(r"^(?:price of|cost of|coverage for)\s+", "", name, flags=re.I).strip()
            if len(name) >= 2 and name.lower() not in {"it", "first", "second", "third", "both"}:
                drugs.append(DrugMention(name=name, strength=match.group(2), form=match.group(3)))

        return ParsedRequest(
            request_type=req_type,
            intent=intent,
            drugs=drugs,
            pharmacy_names=chains,
            zip_code=zip_match.group(1) if zip_match else None,
            radius=int(radius_match.group(1)) if radius_match else None,
            selected_option_numbers=nums,
            asks_for_all_pharmacies=("all" in low or "cheapest" in low),
        )

class ToolPlanAdvisor:
    """DSPy proposes a plan; deterministic Python validates every step."""
    ALLOWED_SYMBOLIC_PREFIXES = ("$drugIdFrom:", "$pharmacyNpiFrom:", "$planCodeFrom:")

    def __init__(self, lm: Any | None = None):
        self.lm = lm
        self.program = dspy.Predict(ToolPlanSignature) if dspy and lm is not None else None

    def propose(self, parsed: ParsedRequest, active_state: dict[str, Any], tool_catalog: dict[str, Any]) -> dict[str, Any]:
        if self.program is None:
            return {"steps": []}
        with dspy.context(lm=self.lm):
            raw = self.program(
                parsed_request_json=parsed.model_dump_json(),
                active_state_json=json.dumps(active_state, default=str),
                tool_catalog_json=json.dumps(tool_catalog, default=str),
            ).proposed_plan_json
        try:
            return self.validate(json.loads(raw), tool_catalog)
        except Exception:
            return {"steps": []}

    @classmethod
    def validate(cls, plan: dict[str, Any], tool_catalog: dict[str, Any]) -> dict[str, Any]:
        advertised = {t.get("name"): t for t in tool_catalog.get("tools", []) if t.get("name")}
        clean=[]
        for index, step in enumerate(plan.get("steps", [])):
            name=step.get("tool")
            args=step.get("arguments") or {}
            deps=step.get("depends_on") or []
            if name not in advertised or not isinstance(args, dict):
                continue
            if any(not isinstance(d, int) or d < 0 or d >= index for d in deps):
                continue
            schema=advertised[name].get("inputSchema") or {}
            allowed=set((schema.get("properties") or {}).keys())
            required=set(schema.get("required") or [])
            if schema.get("additionalProperties") is False and set(args)-allowed:
                continue
            concrete={k for k,v in args.items() if not (isinstance(v,str) and v.startswith("$"))}
            if not required.issubset(concrete | set(args)):
                continue
            clean.append({"tool":name,"arguments":args,"depends_on":deps})
        return {"steps":clean}


class ClarificationGenerator:
    def __init__(self, lm: Any | None = None):
        self.lm=lm
        self.program=dspy.Predict(ClarificationSignature) if dspy and lm is not None else None

    def __call__(self, user_message: str, pending: dict[str, Any], fallback: str) -> str:
        if self.program is None:
            return fallback
        sanitized={"kind":pending.get("kind"),"prompt":fallback,"groups":{}}
        for group, options in (pending.get("groups") or {}).items():
            sanitized["groups"][group]=[{"number":i+1,"label":o.get("label","")} for i,o in enumerate(options)]
        try:
            with dspy.context(lm=self.lm):
                answer=self.program(user_message=user_message,pending_selection_json=json.dumps(sanitized)).clarification
            return answer.strip() or fallback
        except Exception:
            return fallback


class ErrorRecoveryAdvisor:
    ALLOWED={"retry_once","ask_clarification","use_deterministic_fallback","fail_safely"}
    def __init__(self, lm: Any | None = None):
        self.lm=lm
        self.program=dspy.Predict(ToolErrorRecoverySignature) if dspy and lm is not None else None
    def advise(self, tool_name: str, error: dict[str, Any]) -> dict[str, Any]:
        if self.program is None:
            return {"action":"fail_safely"}
        sanitized={k:error.get(k) for k in ("code","message","recoverable") if k in error}
        try:
            with dspy.context(lm=self.lm):
                raw=self.program(tool_name=tool_name,sanitized_error_json=json.dumps(sanitized)).recovery_json
            value=json.loads(raw)
            if value.get("action") not in self.ALLOWED:
                return {"action":"fail_safely"}
            return value
        except Exception:
            return {"action":"fail_safely"}


class ResponseSynthesizer:
    def __init__(self, lm: Any | None = None):
        self.lm = lm
        self.interpret_program = dspy.Predict(ToolResultInterpretationSignature) if dspy and lm is not None else None
        self.program = dspy.Predict(GroundedResponseSignature) if dspy and lm is not None else None

    def __call__(self, message: str, results: list[dict[str, Any]], hints: list[str]) -> str:
        if self.program:
            try:
                with dspy.context(lm=self.lm):
                    interpretation = self.interpret_program(
                        user_message=message,
                        validated_results_json=json.dumps(results, default=str),
                    ).interpretation_json
                    return self.program(
                        user_message=message,
                        validated_results_json=interpretation,
                        response_hints_json=json.dumps(hints),
                    ).answer
            except Exception:
                return self.fallback(results)
        return self.fallback(results)

    @staticmethod
    def fallback(results: list[dict[str, Any]]) -> str:
        if not results: return "I could not retrieve coverage information."
        lines=[]
        for r in results:
            drug=r.get("drugDescription") or r.get("drugName") or "Drug"
            pharmacy=r.get("pharmacyName")
            display=r.get("coverageDisplay") or ("Covered" if r.get("covered") else "Not covered")
            tier=r.get("tierDescription")
            um=r.get("utilizationManagement") or {}
            price=((r.get("planPricing") or {}).get("postDeductable") or {}).get("totalPatientCost")
            bits=[display]
            if tier: bits.append(str(tier))
            if price is not None: bits.append(f"estimated cost ${price}")
            if um.get("priorAuthorizationRequired"): bits.append("prior authorization required")
            if um.get("stepTherapyRequired"): bits.append("step therapy required")
            if um.get("quantityLimitsApply"): bits.append("quantity limits apply")
            prefix=f"{drug} at {pharmacy}" if pharmacy else drug
            lines.append(f"{prefix}: " + "; ".join(bits) + ".")
        return "\n".join(lines) + "\n\nCoverage and pricing are estimates based on the formulary information returned by your plan; actual cost may vary."
