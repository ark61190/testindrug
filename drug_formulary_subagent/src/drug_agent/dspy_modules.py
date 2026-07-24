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
        """Extract a drug formulary request. Never create IDs or coverage facts."""
        latest_message: str = dspy.InputField()
        active_state_json: str = dspy.InputField()
        parsed_request_json: str = dspy.OutputField(desc="JSON matching ParsedRequest")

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

    def __call__(self, message: str, active_state: dict[str, Any]) -> ParsedRequest:
        if self.program:
            with dspy.context(lm=self.lm):
                result = self.program(latest_message=message, active_state_json=json.dumps(active_state, default=str))
            return ParsedRequest.model_validate_json(result.parsed_request_json)
        return self.rule_based(message, active_state)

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
            r"^(?:please\s+)?(?:which pharmacy is cheapest for|is there a quantity limit for|compare|check|look up|lookup|show|tell me|is|are|does|do|what tier is|how much is|how much will i pay for)\s+",
            "",
            work.strip(),
            flags=re.I,
        )
        work = re.sub(r"\b(?:covered|coverage|under my plan|under the plan|require prior authorization|need prior authorization|need approval|require approval|step therapy|quantity limit|restrictions?)\b", " ", work, flags=re.I)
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

class ResponseSynthesizer:
    def __init__(self, lm: Any | None = None):
        self.program = dspy.Predict(GroundedResponseSignature) if dspy and lm is not None else None

    def __call__(self, message: str, results: list[dict[str, Any]], hints: list[str]) -> str:
        if self.program:
            with dspy.context(lm=self.lm):
                return self.program(user_message=message, validated_results_json=json.dumps(results, default=str), response_hints_json=json.dumps(hints)).answer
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
