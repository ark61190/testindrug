"""Formulary-specific context and MCP result policy."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from app.config import get_settings
from app.framework.json_utils import dict_or_empty, get_path, json_dumps

AGENT_CONTRACT_VERSION = "formulary-agent-result-v2"

_TOOL_RESULT_LIST_KEYS = ("responseOptions", "drugs", "plans", "pharmacies")
_TOOL_RESULT_KEEP_KEYS = {
    "found",
    "query",
    "message",
    "serviceType",
    "planType",
    "pricingNote",
    "drugId",
    "drugName",
    "drugDescription",
    "planCode",
    "planName",
    "planDescription",
    "year",
    "planYear",
    "pharmacyNpi",
    "pharmacyName",
    "zipCode",
    "radius",
    "totalFound",
    "totalPlans",
    "covered",
    "coverageDisplay",
    "tierCode",
    "tierDescription",
    "formularyCode",
    "NDC",
    "utilizationManagement",
    "planPricing",
    "isBrandedDrug",
    "coverageSummary",
    "genericEquivalent",
    "brandEquivalent",
    "agent",
}
_CONTEXT_UPDATE_KEYS = (
    "serviceType",
    "drugId",
    "drugName",
    "drugDescription",
    "planCode",
    "planName",
    "planDescription",
    "year",
    "planYear",
    "pharmacyNpi",
    "pharmacyName",
)
_OPTION_TOOL_METADATA_KEYS = (
    ("drugId", "search_drugs"),
    ("planCode", "get_plans"),
    ("pharmacyNpi", "find_pharmacy"),
)
_PHARMACY_CHANGE_PHRASES = (
    "different pharmacy",
    "another pharmacy",
    "new pharmacy",
    "change pharmacy",
    "change the pharmacy",
    "switch pharmacy",
    "switch the pharmacy",
    "use a different pharmacy",
    "use another pharmacy",
    "try a different pharmacy",
    "try another pharmacy",
)
_PHARMACY_CONTEXT_KEYS = (
    "pharmacyNpi",
    "pharmacyName",
    "pharmacyUserConfirmed",
    "zipCode",
    "radius",
    "lastPharmacyZip",
)
_PLAN_CONTEXT_KEYS = (
    "serviceType",
    "planCode",
    "planDescription",
    "planUserConfirmed",
)
_DRUG_CONTEXT_KEYS = (
    "drugId",
    "drugName",
    "drugDescription",
    "drugUserConfirmed",
    "resolvedDrugSelections",
    "searchedDrugNames",
    "comparedDrugIds",
    "comparedDrugNames",
    "comparedDrugDescriptions",
    "genericEquivalent",
    "brandEquivalent",
    "lastCoverageDisplay",
)
_STALE_OPTION_HISTORY_TOOLS = ("find_pharmacy", "search_drugs")
_COVERAGE_INTENT_TERMS = (
    "covered",
    "coverage",
    "formulary",
    "tier",
    "cost",
    "costs",
    "price",
    "pricing",
    "copay",
    "co pay",
    "check",
    "lookup",
    "look up",
    "look for",
    "search",
    "find",
    "prior authorization",
    "prior auth",
    "pa",
    "preauth",
    "authorization required",
    "quantity limit",
    "quantity limits",
    "qty limit",
    "ql",
    "step therapy",
    "st",
    "restriction",
    "restrictions",
)
_PRICING_INTENT_TERMS = (
    "cost",
    "costs",
    "price",
    "pricing",
    "copay",
    "co pay",
    "co-pay",
    "how much",
    "out of pocket",
    "cheapest",
    "lowest",
)
_COVERAGE_DETAIL_INTENTS = {"coverage", "prior_authorization", "step_therapy", "quantity_limit", "tier"}
_PRICING_INTENTS = {"pricing", "coverage_and_pricing"}
_STRENGTH_RE = r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|gm|ml|units?|iu|%)\b"
_DRUG_FORM_HINTS = (
    "xr",
    "er",
    "extended release",
    "delayed release",
    "tablet",
    "capsule",
    "oral",
    "solution",
    "pen injector",
    "injection",
    "injectable",
)
_REQUESTED_DRUG_PATTERNS = (
    r"\bi\s+meant\s+(?P<drug>.+?)(?:\s+not\s+.+)?$",
    r"\bwhat\s+about\s+(?P<drug>.+)$",
    r"\bhow\s+much\s+(?:will|would|do|does|did|can)\s+(?:i|we|the\s+member)\s+pay\s+(?:for\s+)?(?P<drug>.+)$",
    r"\bhow\s+much\s+(?:is|are|will|would|does|do)\s+(?P<drug>.+?)(?:\s+(?:at|near|from|with|using)\b|$)",
    r"\b(?:which\s+)?(?:nearby\s+)?pharmacy\s+(?:(?:has\s+the|is)\s+)?(?:lowest|cheapest)\s+(?:price\s+)?(?:for|of)\s+(?P<drug>.+?)(?:\s+(?:at|near|in|from|with|using)\b|$)",
    r"\bcompare\s+(?:the\s+)?(?:price|prices|cost|costs|pricing|copay|co\s+pay)\s+(?:for|of)\s+(?P<drug>.+?)(?:\s+(?:at|near|from|with|using)\b|$)",
    r"\bcompare\s+(?P<drug>.+?)\s+(?:price|prices|cost|costs|pricing|copay|co\s+pay)(?:\s+(?:at|near|from|with|using)\b|$)",
    r"\blowest\s+price\s+(?:for|of)\s+(?P<drug>.+)$",
    r"\b(?:price|cost|pricing|copay|co\s+pay)\s+(?:for|of)\s+(?P<drug>.+)$",
    r"\b(?:does|do)\s+(?:my\s+)?plan\s+(?:have|require|need)\s+(?:a\s+|any\s+)?(?:quantity\s+limits?|qty\s+limits?|ql|step\s+therapy|st|prior\s+authorization|prior\s+auth|pa|restrictions?)\s+(?:for|on)\s+(?P<drug>.+)$",
    r"\b(?:prior\s+authorization|prior\s+auth|preauth|pa|step\s+therapy|st|quantity\s+limits?|qty\s+limits?|ql|restrictions?)\s+(?:requirement|requirements|required|needed|apply|applies)?\s*(?:for|on)?\s+(?P<drug>.+)$",
    r"\b(?:check|lookup|look up|look for|search|find|price|cost)\s+(?:for\s+)?(?P<drug>.+?)\s+(?:at|with|using|near)\s+(?:a\s+)?(?:different|new|another)\s+pharmacy\b",
    r"\b(?:check|lookup|look up|look for|search|find)\s+(?:for\s+)?(?P<drug>.+?)\s+(?:different|new|another)\s+pharmacy\b",
    r"\bwhat\s+tier\s+(?:is|are)\s+(?P<drug>.+)$",
    r"\b(?:is|are)\s+(?:prior\s+authorization|prior\s+auth|preauth|pa|step\s+therapy|st|quantity\s+limits?|qty\s+limits?|ql|a\s+quantity\s+limit)\s+(?:required|needed|applied?|there)?\s*(?:for|on)\s+(?P<drug>.+)$",
    r"\bcheck\s+if\s+(?P<drug>.+?)\s+(?:is|are)\s+(?:covered|on\s+(?:my\s+)?formulary|in\s+(?:my\s+)?formulary)\b",
    r"\b(?:is|are)\s+(?P<drug>.+?)\s+(?:covered|on\s+(?:my\s+)?formulary|in\s+(?:my\s+)?formulary)\b",
    r"\b(?:does|do)\s+(?P<drug>.+?)\s+(?:require|need|have)\b",
    r"\bhow\s+much\s+(?:will|does|would|is)?\s*(?P<drug>[a-z][a-z0-9\s-]+?)\s+(?:cost|run|be)\b",
    r"\b(?:what|how\s+much)\s+(?:is|are|will|does)?\s*(?:the\s+)?(?:cost|price|pricing|copay|co\s+pay)\s+(?:for|of)?\s*(?P<drug>.+)$",
    r"\bcoverage\s+for\s+(?P<drug>.+)$",
    r"\bplan\s+for\s+(?P<drug>.+)$",
    r"\b(?:check|lookup|look up|look for|search|find|price|cost|pricing|copay)\s+(?:for\s+)?(?P<drug>.+)$",
)
_PLAN_NAME_PATTERNS = (
    r"\b(?:switch|change|use|using|actually\s+use)\s+(?:to\s+)?(?:my\s+)?(?:new\s+)?(?P<plan>[a-z0-9][a-z0-9\s-]*(?:bronze|silver|gold|platinum|advantage|complete|standardized)[a-z0-9\s-]*(?:\s+plan)?)\b",
    r"\bchanged\s+to\s+(?:my\s+)?(?:new\s+)?(?P<plan>[a-z0-9][a-z0-9\s-]*(?:bronze|silver|gold|platinum|advantage|complete|standardized)[a-z0-9\s-]*(?:\s+plan)?)\b",
    r"\b(?:under|on)\s+(?:my\s+)?(?:new\s+)?(?P<plan>[a-z0-9][a-z0-9\s-]*(?:bronze|silver|gold|platinum|advantage|complete|standardized)[a-z0-9\s-]*(?:\s+plan)?)\b",
)
_PHARMACY_NAME_HINTS = {
    "cvs": "CVS",
    "costco": "Costco",
    "kroger": "Kroger",
    "publix": "Publix",
    "rite aid": "Rite Aid",
    "sams club": "Sam's Club",
    "sam s club": "Sam's Club",
    "target": "Target",
    "walgreens": "Walgreens",
    "walmart": "Walmart",
}


class FormularyDomainPolicy:
    """Domain behavior used by the generic DSPy/MCP runtime loop."""

    contract_version = AGENT_CONTRACT_VERSION

    def prepare_session_context(self, session_context: dict[str, Any]) -> dict[str, Any]:
        prepared = dict(session_context)
        _normalize_plan_name_context(prepared)
        if not prepared.get("year"):
            prepared["year"] = get_settings().default_year or str(date.today().year)
        return prepared

    def prepare_turn_context(
        self,
        *,
        message: str,
        session_context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Apply deterministic session cleanup before DSPy planning.

        A mid-session request like "check Adderall at a different pharmacy"
        must not inherit the previous drug or pharmacy identifiers. Those IDs
        remain useful as historical context, but they are no longer valid
        arguments for a new coverage call.
        """

        prepared = dict(session_context)
        prepared.pop("_turnSelectionSourceTool", None)
        prepared.pop("_turnSelectionValue", None)
        prepared.pop("_turnRequestedDrugNames", None)
        _normalize_plan_name_context(prepared)
        normalized_message = _normalize_text(message)
        _apply_option_selection(normalized_message, prepared)
        existing_plan_name = _context_plan_name(prepared)
        message_plan_name = _extract_plan_name(normalized_message)
        if message_plan_name:
            if prepared.get("planCode") and not _plan_names_match(
                message_plan_name,
                existing_plan_name or "",
            ):
                previous_plan_code = prepared.get("planCode")
                previous_plan_name = prepared.get("planDescription") or existing_plan_name
                previous_service_type = prepared.get("serviceType")
                if previous_plan_code:
                    prepared["previousPlanCode"] = previous_plan_code
                if previous_plan_name:
                    prepared["previousPlanDescription"] = previous_plan_name
                if previous_service_type:
                    prepared["previousServiceType"] = previous_service_type
                for key in _PLAN_CONTEXT_KEYS:
                    prepared.pop(key, None)
            prepared["planName"] = message_plan_name
            prepared["pendingPlanName"] = message_plan_name

        pharmacy_change_requested = _is_pharmacy_change_request(normalized_message)
        requested_drug_specs = _extract_requested_drug_specs(normalized_message)
        requested_drug_names = [spec["name"] for spec in requested_drug_specs]
        pending_plan_name = _pending_plan_name(prepared)
        pricing_requested = _is_pricing_request(normalized_message)
        if pricing_requested:
            prepared["requestIntent"] = "pricing"

        if pending_plan_name and prepared.get("planCode"):
            current_plan_name = str(prepared.get("planDescription") or "").strip()
            if current_plan_name and not _plan_names_match(pending_plan_name, current_plan_name):
                previous_plan_code = prepared.get("planCode")
                previous_plan_name = prepared.get("planDescription")
                previous_service_type = prepared.get("serviceType")
                if previous_plan_code:
                    prepared["previousPlanCode"] = previous_plan_code
                if previous_plan_name:
                    prepared["previousPlanDescription"] = previous_plan_name
                if previous_service_type:
                    prepared["previousServiceType"] = previous_service_type
                for key in _PLAN_CONTEXT_KEYS:
                    prepared.pop(key, None)
                prepared["planName"] = pending_plan_name
                prepared["pendingPlanName"] = pending_plan_name

        zip_code = _extract_zip_code(normalized_message)
        if zip_code:
            radius = _extract_radius(normalized_message)
            prepared["pendingPharmacyZipCode"] = zip_code
            prepared["lastPharmacyZip"] = zip_code
            prepared["pendingPharmacyRadius"] = (
                radius
                or prepared.get("pendingPharmacyRadius")
                or get_settings().default_pharmacy_radius
                or 5
            )

        pharmacy_names = _extract_pharmacy_names(normalized_message)
        if pharmacy_names:
            prepared["pendingPharmacyNames"] = pharmacy_names
            if len(pharmacy_names) == 1:
                prepared["pendingPharmacyName"] = pharmacy_names[0]
            else:
                prepared.pop("pendingPharmacyName", None)

        if prepared.get("coverageDefaultPharmacyNpi") and (
            pricing_requested or pharmacy_change_requested or pharmacy_names or zip_code
        ):
            for key in ("pharmacyNpi", "pharmacyName", "pharmacyUserConfirmed", "coverageDefaultPharmacyNpi"):
                prepared.pop(key, None)

        if pharmacy_change_requested:
            previous_pharmacy_npi = prepared.get("pharmacyNpi")
            previous_pharmacy_name = prepared.get("pharmacyName")
            previous_zip = prepared.get("zipCode") or prepared.get("lastPharmacyZip")
            if previous_pharmacy_npi:
                prepared["previousPharmacyNpi"] = previous_pharmacy_npi
            if previous_pharmacy_name:
                prepared["previousPharmacyName"] = previous_pharmacy_name
            if previous_zip:
                prepared["previousPharmacyZip"] = previous_zip
            for key in _PHARMACY_CONTEXT_KEYS:
                prepared.pop(key, None)
            prepared["pharmacyChangeRequested"] = True
            prepared["pendingPharmacyChange"] = True
            if zip_code:
                prepared["pendingPharmacyZipCode"] = zip_code
                prepared["lastPharmacyZip"] = zip_code
                prepared["pendingPharmacyRadius"] = (
                    _extract_radius(normalized_message)
                    or get_settings().default_pharmacy_radius
                    or 5
                )

        if requested_drug_names:
            prepared["_turnRequestedDrugNames"] = requested_drug_names
            prepared["pendingDrugNames"] = requested_drug_names
            if len(requested_drug_names) == 1:
                prepared["pendingDrugName"] = requested_drug_names[0]
            else:
                prepared.pop("pendingDrugName", None)

            dose_hints = _dose_hints_by_drug(requested_drug_specs)
            if dose_hints:
                prepared["pendingDrugDoseHints"] = dose_hints
            else:
                prepared.pop("pendingDrugDoseHints", None)

            if dose_hints or len(requested_drug_names) > 1 or not _matches_current_drug(
                requested_drug_names[0],
                prepared,
            ):
                previous_drug_id = prepared.get("drugId")
                previous_drug_name = prepared.get("drugName")
                if previous_drug_id:
                    prepared["previousDrugId"] = previous_drug_id
                if previous_drug_name:
                    prepared["previousDrugName"] = previous_drug_name
                for key in _DRUG_CONTEXT_KEYS:
                    prepared.pop(key, None)

        if pharmacy_change_requested or requested_drug_names:
            _drop_stale_option_history(prepared, _STALE_OPTION_HISTORY_TOOLS)
            prepared.pop("lastResponseOptions", None)
            prepared.pop("lastToolNames", None)

        return prepared

    def adjust_tool_calls(
        self,
        calls: list[dict[str, Any]],
        *,
        session_context: dict[str, Any],
        tool_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Repair/guard tool calls using deterministic formulary session policy."""

        adjusted: list[dict[str, Any]] = []
        service_type = _resolved_service_type(session_context)
        if (
            service_type == "U65"
            and not session_context.get("pharmacyNpi")
            and not _requires_user_pharmacy(session_context)
        ):
            default_npi = _u65_default_pharmacy_npi()
            if default_npi:
                session_context["pharmacyNpi"] = default_npi
                session_context["coverageDefaultPharmacyNpi"] = True
                session_context.pop("pharmacyUserConfirmed", None)

        pending_plan_name = _pending_plan_name(session_context)
        plan_is_resolved = bool(session_context.get("planCode") and service_type in {"U65", "O65"})
        needs_plan_resolution = bool(
            pending_plan_name
            and not plan_is_resolved
            and not _has_plan_selection_history(session_context)
        )
        for call in calls:
            if (
                needs_plan_resolution
                and call.get("tool") == "get_plans"
            ):
                continue
            if (
                needs_plan_resolution
                and call.get("tool")
                in {"search_drugs", "find_pharmacy", "check_drug_coverage", "validate_coverage_readiness"}
            ):
                continue
            if call.get("tool") == "find_pharmacy":
                args = call.get("args") if isinstance(call.get("args"), dict) else {}
                if not _requires_user_pharmacy(session_context):
                    continue
                if not (args.get("zipCode") or session_context.get("pendingPharmacyZipCode")):
                    continue
            if _tool_requires_service_type(call) and not _resolved_service_type(session_context):
                continue
            if call.get("tool") == "find_pharmacy" and str(
                session_context.get("serviceType") or ""
            ).upper() == "O65":
                continue
            if _is_stale_coverage_call(call, session_context):
                continue
            adjusted.append(_normalize_get_plans_lookup_call(call))

        pending_drug_names = _pending_drug_names(session_context)
        if needs_plan_resolution and not _has_tool_call(adjusted, "get_plans"):
            plan_args = {
                "year": str(session_context.get("year") or get_settings().default_year or date.today().year),
                "planName": plan_lookup_name(pending_plan_name),
            }
            if service_type in {"U65", "O65"}:
                plan_args["serviceType"] = service_type
            adjusted.insert(0, {"tool": "get_plans", "args": plan_args})

        if service_type in {"U65", "O65"} and not session_context.get("drugId"):
            for pending_drug_name in reversed(pending_drug_names):
                if (
                    not _has_search_call(adjusted, pending_drug_name)
                    and not _has_search_result(pending_drug_name, tool_results)
                    and not _has_search_history(session_context, pending_drug_name)
                ):
                    adjusted.insert(
                        0,
                        {
                            "tool": "search_drugs",
                            "args": {"name": pending_drug_name, "serviceType": service_type},
                        },
                    )

        if (
            service_type == "U65"
            and not session_context.get("pharmacyNpi")
            and _requires_user_pharmacy(session_context)
            and session_context.get("pendingPharmacyZipCode")
            and not _has_tool_call(adjusted, "find_pharmacy")
            and not _pending_pharmacy_names_have_history(session_context)
        ):
            for find_pharmacy_args in _pending_find_pharmacy_args(session_context):
                adjusted.append(
                    {
                        "tool": "find_pharmacy",
                        "args": find_pharmacy_args,
                    }
                )

        for coverage_call in _coverage_calls_from_context(session_context, tool_results):
            if not _has_equivalent_call(adjusted, coverage_call) and not _has_coverage_result(
                tool_results,
                coverage_call.get("args") or {},
            ):
                adjusted.append(coverage_call)

        return [
            call
            for call in adjusted
            if not _coverage_call_has_unresolved_dependencies(
                call,
                session_context=session_context,
                tool_results=tool_results,
                same_round_calls=adjusted,
            )
        ]

    def plain_context_json(
        self,
        *,
        message: str,
        session_context: dict[str, Any],
        memory: dict[str, Any],
        retrieved_context: list[dict[str, Any]],
        tool_results: list[dict[str, Any]],
    ) -> str:
        return json_dumps(
            {
                "user_message": message,
                "session_context": session_context,
                "memory": memory,
                "retrieved_context": retrieved_context,
                "tool_results": self.compact_tool_results(tool_results),
                "agent_contract_version": self.contract_version,
            }
        )

    def compact_tool_results(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        compacted: list[dict[str, Any]] = []
        for envelope in results:
            if not isinstance(envelope, dict):
                continue
            item: dict[str, Any] = {
                "tool": envelope.get("tool"),
                "args": envelope.get("args"),
                "success": envelope.get("success"),
            }
            if envelope.get("error"):
                item["error"] = envelope.get("error")
            result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
            item["result"] = self._compact_result_payload(result)
            compacted.append(item)
        return compacted

    def merge_tool_results_into_context(
        self,
        session_context: dict[str, Any],
        results: list[dict[str, Any]],
    ) -> None:
        values_by_key: dict[str, list[Any]] = {}

        def remember(key: str, value: Any) -> None:
            if value in (None, ""):
                return
            normalized_key = "year" if key == "planYear" else key
            bucket = values_by_key.setdefault(normalized_key, [])
            if value not in bucket:
                bucket.append(value)

        for envelope in results:
            args = envelope.get("args") if isinstance(envelope.get("args"), dict) else {}
            result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
            agent = result.get("agent") if isinstance(result.get("agent"), dict) else {}
            skip_search_drug_scalar_context = (
                envelope.get("tool") == "search_drugs"
                and len(_pending_drug_names(session_context)) > 1
            )
            if envelope.get("tool") == "search_drugs":
                _remember_searched_drug_name(session_context, str(args.get("name") or result.get("query") or ""))

            for source in (
                args,
                result,
                dict_or_empty(agent.get("contextUpdates")),
                dict_or_empty(result.get("sessionContextUpdates")),
            ):
                for key in _CONTEXT_UPDATE_KEYS:
                    if skip_search_drug_scalar_context and key in {"drugId", "drugName", "drugDescription"}:
                        continue
                    remember(key, source.get(key))

            auto_resolved_drug = _auto_resolve_search_result(args, result, session_context)
            if auto_resolved_drug:
                if _remember_resolved_drug_selection(
                    session_context,
                    query=str(args.get("name") or result.get("query") or ""),
                    selection=auto_resolved_drug,
                ):
                    continue
                for key in _CONTEXT_UPDATE_KEYS:
                    remember(key, auto_resolved_drug.get(key))
            else:
                context_updates = dict_or_empty(agent.get("contextUpdates"))
                if context_updates.get("drugId"):
                    _remember_resolved_drug_selection(
                        session_context,
                        query=str(args.get("name") or result.get("query") or ""),
                        selection=context_updates,
                    )

            if result.get("genericEquivalent"):
                session_context["genericEquivalent"] = result["genericEquivalent"]
            if result.get("brandEquivalent"):
                session_context["brandEquivalent"] = result["brandEquivalent"]
            if result.get("coverageDisplay"):
                remember("lastCoverageDisplay", result.get("coverageDisplay"))

        for key, values in values_by_key.items():
            if len(values) == 1:
                session_context[key] = values[0]
            elif values:
                session_context[_plural_context_key(key)] = values

    def response_options_from_tool_results(
        self,
        results: list[dict[str, Any]],
        session_context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        context = session_context or {}
        selection_tool = (
            _latest_selection_required_tool(results, context)
            if session_context is not None
            else None
        )
        has_selection_required_result = any(_result_requires_selection(envelope) for envelope in results)
        if session_context is not None and has_selection_required_result and not selection_tool:
            return []
        options: list[dict[str, Any]] = []
        seen: set[str] = set()
        for envelope in results:
            tool = envelope.get("tool")
            if selection_tool and (
                tool != selection_tool or not _result_requires_selection(envelope)
                or _selection_requirement_satisfied(envelope, context)
            ):
                continue
            result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
            agent = result.get("agent") if isinstance(result.get("agent"), dict) else {}
            for source in (agent.get("responseOptions"), result.get("responseOptions")):
                if not isinstance(source, list):
                    continue
                for option in source:
                    if not isinstance(option, dict):
                        continue
                    key = f"{tool}:{option.get('value')}:{option.get('label')}"
                    if key in seen:
                        continue
                    seen.add(key)
                    decorated = dict(option)
                    decorated.setdefault("sourceTool", tool)
                    options.append(decorated)
        return options

    def merge_response_options(
        self,
        session_context: dict[str, Any],
        options: list[dict[str, Any]],
    ) -> None:
        history = session_context.get("optionHistory")
        if not isinstance(history, dict):
            history = {}

        for option in options:
            if not isinstance(option, dict):
                continue
            tool = str(option.get("sourceTool") or option.get("tool") or "unknown")
            if not tool or tool == "unknown":
                metadata = option.get("metadata") if isinstance(option.get("metadata"), dict) else {}
                for metadata_key, source_tool in _OPTION_TOOL_METADATA_KEYS:
                    if metadata.get(metadata_key):
                        tool = source_tool
                        break
            bucket = history.get(tool)
            if not isinstance(bucket, list):
                bucket = []

            key = f"{option.get('value')}:{option.get('label')}"
            existing_keys = {
                f"{item.get('value')}:{item.get('label')}"
                for item in bucket
                if isinstance(item, dict)
            }
            if key not in existing_keys:
                bucket.append(option)
            history[tool] = bucket

        session_context["optionHistory"] = history

    def ui_state_from_tool_results(self, results: list[dict[str, Any]]) -> str | None:
        for envelope in reversed(results):
            result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
            agent = result.get("agent") if isinstance(result.get("agent"), dict) else {}
            if agent.get("selectionRequired") or agent.get("status") == "selection_required":
                return "SELECTION_REQUIRED"
            if agent.get("status") == "final_answer_ready":
                return "COVERAGE_RESULT"
        return None

    def citations_from_retrieval(
        self,
        retrieved_context: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return [
            {"source": item.get("source"), "citation": item.get("citation"), "score": item.get("score")}
            for item in retrieved_context
            if isinstance(item, dict)
        ]

    def fallback_answer(
        self,
        plan_history: list[dict[str, Any]],
        tool_results: list[dict[str, Any]],
    ) -> str:
        for plan in reversed(plan_history):
            clarification = plan.get("clarification")
            if (
                isinstance(clarification, dict)
                and clarification.get("needed")
                and clarification.get("question")
            ):
                return str(clarification["question"])
        if tool_results:
            return "I found formulary information and need one more detail to finish the answer."
        return (
            "I can help with drug formulary coverage. Please share the drug name, "
            "plan name, and year you want to check."
        )

    def latest_tool_value(self, key: str, tool_results: list[dict[str, Any]]) -> Any:
        for envelope in reversed(tool_results):
            for source in _tool_result_sources(envelope):
                value = source.get(key) if isinstance(source, dict) else None
                if value not in (None, ""):
                    return value
        return None

    def latest_tool_path(
        self,
        tool_name: str,
        path: list[str],
        tool_results: list[dict[str, Any]],
    ) -> Any:
        for envelope in reversed(tool_results):
            if envelope.get("tool") != tool_name:
                continue
            for source in _tool_result_sources(envelope):
                value = get_path(source, path)
                if value not in (None, ""):
                    return value
        return None

    def _compact_result_payload(self, result: dict[str, Any]) -> dict[str, Any]:
        compact = {key: result[key] for key in _TOOL_RESULT_KEEP_KEYS if key in result}
        for key in _TOOL_RESULT_LIST_KEYS:
            value = result.get(key)
            if isinstance(value, list):
                compact[key] = value

        agent = compact.get("agent")
        if isinstance(agent, dict) and isinstance(agent.get("responseOptions"), list):
            compact["agent"] = dict(agent)
        return compact


def _tool_result_sources(envelope: dict[str, Any]) -> list[dict[str, Any]]:
    result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
    agent = result.get("agent") if isinstance(result.get("agent"), dict) else {}
    return [
        dict_or_empty(agent.get("contextUpdates")),
        dict_or_empty(result.get("sessionContextUpdates")),
        result,
        envelope.get("args") if isinstance(envelope.get("args"), dict) else {},
    ]


def _latest_selection_required_tool(
    results: list[dict[str, Any]],
    session_context: dict[str, Any] | None = None,
) -> str | None:
    context = session_context or {}
    selection_tools = {
        str(envelope.get("tool") or "").strip()
        for envelope in results
        if _result_requires_selection(envelope)
        and not _selection_requirement_satisfied(envelope, context)
    }
    if "get_plans" in selection_tools:
        return "get_plans"
    if "search_drugs" in selection_tools and "find_pharmacy" in selection_tools:
        return "search_drugs" if context.get("_turnRequestedDrugNames") else "find_pharmacy"
    for tool in ("search_drugs", "find_pharmacy"):
        if tool in selection_tools:
            return tool
    for envelope in reversed(results):
        if _result_requires_selection(envelope) and not _selection_requirement_satisfied(envelope, context):
            tool = str(envelope.get("tool") or "").strip()
            if tool:
                return tool
    return None


def _result_requires_selection(envelope: dict[str, Any]) -> bool:
    result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
    agent = result.get("agent") if isinstance(result.get("agent"), dict) else {}
    return bool(agent.get("selectionRequired") or agent.get("status") == "selection_required")


def _selection_requirement_satisfied(
    envelope: dict[str, Any],
    session_context: dict[str, Any],
) -> bool:
    tool = str(envelope.get("tool") or "").strip()
    if tool == "get_plans":
        return bool(session_context.get("planCode"))
    if tool == "search_drugs":
        args = envelope.get("args") if isinstance(envelope.get("args"), dict) else {}
        result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
        query = str(args.get("name") or result.get("query") or "").strip()
        if query and _pending_drug_name_confirmed(query, session_context):
            return True
        return bool(len(_pending_drug_names(session_context)) <= 1 and _confirmed_drug_ids(session_context))
    if tool == "find_pharmacy":
        return bool(_confirmed_pharmacy_npis(session_context))
    return False


def _normalize_text(text: str) -> str:
    with_decimal_tokens = re.sub(
        r"(?<=\d)\.(?=\d)",
        "decimalpoint",
        text.lower(),
    )
    normalized = re.sub(r"[^a-z0-9]+", " ", with_decimal_tokens)
    normalized = normalized.replace("decimalpoint", ".")
    return " ".join(normalized.split())


def _normalize_plan_name_context(session_context: dict[str, Any]) -> None:
    plan_name = _context_plan_name(session_context)
    if not plan_name:
        return
    session_context["planName"] = plan_name
    session_context["pendingPlanName"] = plan_name


def _context_plan_name(session_context: dict[str, Any]) -> str | None:
    for key in ("planName", "plan_name", "planDescription", "plan"):
        value = str(session_context.get(key) or "").strip()
        if value:
            return value
    extra = session_context.get("extra")
    if isinstance(extra, dict):
        for key in ("planName", "plan_name", "planDescription", "plan"):
            value = str(extra.get(key) or "").strip()
            if value:
                return value
    return None


def _pending_plan_name(session_context: dict[str, Any]) -> str | None:
    value = str(session_context.get("pendingPlanName") or session_context.get("planName") or "").strip()
    return value or None


def plan_lookup_name(plan_name: str | None) -> str:
    value = " ".join(str(plan_name or "").split())
    if not value:
        return ""
    return re.sub(r"\s+plan$", "", value, flags=re.IGNORECASE).strip() or value


def _normalize_get_plans_lookup_call(call: dict[str, Any]) -> dict[str, Any]:
    if call.get("tool") != "get_plans":
        return call
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    if not args.get("planName"):
        return call
    adjusted = dict(call)
    adjusted["args"] = {**args, "planName": plan_lookup_name(str(args.get("planName") or ""))}
    return adjusted


def _plan_names_match(left: str, right: str) -> bool:
    normalized_left = _normalize_text(left)
    normalized_right = _normalize_text(right)
    return bool(
        normalized_left
        and normalized_right
        and (normalized_left in normalized_right or normalized_right in normalized_left)
    )


def _resolved_service_type(session_context: dict[str, Any]) -> str:
    service_type = str(session_context.get("serviceType") or "").strip().upper()
    return service_type if service_type in {"U65", "O65"} else ""


def _tool_requires_service_type(call: dict[str, Any]) -> bool:
    tool_name = str(call.get("tool") or "")
    if tool_name not in {"search_drugs", "find_pharmacy", "check_drug_coverage", "validate_coverage_readiness"}:
        return False
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    return str(args.get("serviceType") or "").strip().upper() not in {"U65", "O65"}


def _is_pharmacy_change_request(normalized_message: str) -> bool:
    return any(phrase in normalized_message for phrase in _PHARMACY_CHANGE_PHRASES)


def _is_pricing_request(normalized_message: str) -> bool:
    return any(term in normalized_message for term in _PRICING_INTENT_TERMS)


def _extract_requested_drug_names(normalized_message: str) -> list[str]:
    return [spec["name"] for spec in _extract_requested_drug_specs(normalized_message)]


def _extract_requested_drug_specs(normalized_message: str) -> list[dict[str, Any]]:
    if _looks_like_option_selection(normalized_message):
        return []
    if not _looks_like_formulary_entity_request(normalized_message):
        return []

    for pattern in _REQUESTED_DRUG_PATTERNS:
        match = re.search(pattern, normalized_message)
        if not match:
            continue
        drug_specs = _split_requested_drug_specs(match.group("drug"))
        if drug_specs:
            return drug_specs
    return []


def _looks_like_formulary_entity_request(normalized_message: str) -> bool:
    return bool(
        any(term in normalized_message for term in _COVERAGE_INTENT_TERMS)
        or any(term in normalized_message for term in _PRICING_INTENT_TERMS)
        or normalized_message.startswith("what about ")
        or normalized_message.startswith("i meant ")
        or " plan for " in normalized_message
        or " pay for " in normalized_message
        or "lowest price" in normalized_message
    )


def _looks_like_option_selection(normalized_message: str) -> bool:
    return bool(
        re.search(r"\boption\s+\d+\b", normalized_message)
        or re.search(r"\b(?:first|second|third|fourth|fifth|last)\s+one\b", normalized_message)
    )


def _apply_option_selection(normalized_message: str, session_context: dict[str, Any]) -> None:
    if _apply_multi_pharmacy_selection(normalized_message, session_context):
        return

    option = _selected_option(normalized_message, session_context)
    if not option:
        return

    source_tool = _option_source_tool(option)
    metadata = option.get("metadata") if isinstance(option.get("metadata"), dict) else {}
    value = str(option.get("value") or "").strip()

    if source_tool == "search_drugs":
        drug_id = value or str(metadata.get("drugId") or "").strip()
        if not drug_id:
            return
        session_context["_turnSelectionSourceTool"] = "search_drugs"
        session_context["_turnSelectionValue"] = drug_id
        selection = {
            "drugId": drug_id,
            "drugName": metadata.get("drugName") or option.get("label"),
            "drugDescription": metadata.get("drugDescription") or option.get("label"),
        }
        if _remember_resolved_drug_selection(
            session_context,
            query="",
            selection=selection,
        ):
            session_context.pop("previousDrugId", None)
            return
        session_context["drugId"] = drug_id
        session_context["drugName"] = metadata.get("drugName") or option.get("label")
        if metadata.get("drugDescription"):
            session_context["drugDescription"] = metadata["drugDescription"]
        session_context["drugUserConfirmed"] = True
        session_context.pop("previousDrugId", None)

    elif source_tool == "find_pharmacy":
        pharmacy_npi = value or str(metadata.get("pharmacyNpi") or "").strip()
        if not pharmacy_npi:
            return
        session_context["_turnSelectionSourceTool"] = "find_pharmacy"
        session_context["_turnSelectionValue"] = pharmacy_npi
        session_context["pharmacyNpi"] = pharmacy_npi
        session_context["pharmacyName"] = metadata.get("name") or metadata.get("pharmacyName") or option.get("label")
        if metadata.get("zip"):
            session_context["zipCode"] = metadata["zip"]
            session_context["lastPharmacyZip"] = metadata["zip"]
        session_context["pharmacyUserConfirmed"] = True
        for key in (
            "coverageDefaultPharmacyNpi",
            "pharmacyChangeRequested",
            "pendingPharmacyChange",
            "previousPharmacyNpi",
        ):
            session_context.pop(key, None)

    elif source_tool == "get_plans":
        plan_code = value or str(metadata.get("planCode") or "").strip()
        if not plan_code:
            return
        session_context["_turnSelectionSourceTool"] = "get_plans"
        session_context["_turnSelectionValue"] = plan_code
        session_context["planCode"] = plan_code
        if metadata.get("planDescription"):
            session_context["planDescription"] = metadata["planDescription"]
            session_context["planName"] = metadata["planDescription"]
            session_context["pendingPlanName"] = metadata["planDescription"]
        if metadata.get("serviceType"):
            session_context["serviceType"] = metadata["serviceType"]
        if metadata.get("planYear"):
            session_context["year"] = metadata["planYear"]
        session_context["planUserConfirmed"] = True
        session_context.pop("previousPlanCode", None)


def _selected_option(normalized_message: str, session_context: dict[str, Any]) -> dict[str, Any] | None:
    options = _current_selection_options(session_context)
    if not options:
        return None

    ordinal = _selection_ordinal(normalized_message)
    if ordinal is not None:
        if 0 <= ordinal < len(options):
            return options[ordinal]
        by_value = [
            option
            for option in options
            if isinstance(option, dict) and str(option.get("value") or "") == str(ordinal + 1)
        ]
        if len(by_value) == 1:
            return by_value[0]

    matches = [
        option
        for option in options
        if isinstance(option, dict) and _option_label_matches(normalized_message, option)
    ]
    return matches[0] if len(matches) == 1 else None


def _current_selection_options(session_context: dict[str, Any]) -> list[dict[str, Any]]:
    options = session_context.get("lastResponseOptions")
    if isinstance(options, list) and options:
        return [option for option in options if isinstance(option, dict)]

    history = session_context.get("optionHistory")
    if not isinstance(history, dict):
        return []
    buckets = [
        bucket
        for bucket in history.values()
        if isinstance(bucket, list) and bucket
    ]
    if len(buckets) != 1:
        return []
    return [option for option in buckets[0] if isinstance(option, dict)]


def _selection_ordinal(normalized_message: str) -> int | None:
    match = re.search(r"\boption\s+(\d{1,3})\b", normalized_message)
    if match:
        return int(match.group(1)) - 1
    ordinals = {
        "first": 0,
        "second": 1,
        "third": 2,
        "fourth": 3,
        "fifth": 4,
    }
    for word, index in ordinals.items():
        if re.search(rf"\b{word}\s+one\b", normalized_message):
            return index
    return None


def _option_label_matches(normalized_message: str, option: dict[str, Any]) -> bool:
    metadata = option.get("metadata") if isinstance(option.get("metadata"), dict) else {}
    searchable = _normalize_text(
        " ".join(
            str(value)
            for value in (
                option.get("label"),
                metadata.get("name"),
                metadata.get("pharmacyName"),
                metadata.get("drugName"),
                metadata.get("drugDescription"),
                metadata.get("planDescription"),
                metadata.get("address"),
            )
            if value
        )
    )
    value = _normalize_text(str(option.get("value") or ""))
    if normalized_message and normalized_message == value:
        return True

    terms = [
        term
        for term in normalized_message.split()
        if term
        and term
        not in {
            "use",
            "select",
            "choose",
            "pick",
            "the",
            "one",
            "option",
            "please",
            "for",
            "at",
            "on",
        }
    ]
    return bool(terms and searchable and all(term in searchable for term in terms))


def _option_source_tool(option: dict[str, Any]) -> str:
    source = str(option.get("sourceTool") or option.get("tool") or "").strip()
    if source:
        return source
    metadata = option.get("metadata") if isinstance(option.get("metadata"), dict) else {}
    if metadata.get("drugId"):
        return "search_drugs"
    if metadata.get("pharmacyNpi"):
        return "find_pharmacy"
    if metadata.get("planCode"):
        return "get_plans"
    return ""


def _apply_multi_pharmacy_selection(normalized_message: str, session_context: dict[str, Any]) -> bool:
    pharmacy_names = _extract_pharmacy_names(normalized_message)
    if len(pharmacy_names) < 2:
        return False

    history = session_context.get("optionHistory")
    options = history.get("find_pharmacy") if isinstance(history, dict) else None
    if not isinstance(options, list):
        return False

    selected_options = []
    for pharmacy_name in pharmacy_names:
        normalized_name = _normalize_text(pharmacy_name)
        matches = [
            option
            for option in options
            if isinstance(option, dict)
            and normalized_name
            and _option_label_matches(normalized_name, option)
        ]
        if len(matches) != 1:
            return False
        selected_options.append(matches[0])

    npis = []
    names = []
    for option in selected_options:
        metadata = option.get("metadata") if isinstance(option.get("metadata"), dict) else {}
        npi = str(option.get("value") or metadata.get("pharmacyNpi") or "").strip()
        if not npi:
            return False
        npis.append(npi)
        names.append(str(metadata.get("name") or metadata.get("pharmacyName") or option.get("label") or ""))

    session_context["comparedPharmacyNpis"] = list(dict.fromkeys(npis))
    session_context["comparedPharmacyNames"] = [name for name in dict.fromkeys(names) if name]
    session_context["_turnSelectionSourceTool"] = "find_pharmacy"
    session_context["_turnSelectionValue"] = ",".join(session_context["comparedPharmacyNpis"])
    session_context.pop("pharmacyNpi", None)
    session_context.pop("pharmacyName", None)
    session_context.pop("coverageDefaultPharmacyNpi", None)
    session_context["pharmacyUserConfirmed"] = True
    return True


def _split_requested_drug_names(value: str) -> list[str]:
    return [spec["name"] for spec in _split_requested_drug_specs(value)]


def _split_requested_drug_specs(value: str) -> list[dict[str, Any]]:
    truncated = re.split(
        r"\b(?:at|near|using|under|on|plan|zipcode|zip\s+code|zip|within|different\s+pharmacy|another\s+pharmacy|new\s+pharmacy)\b",
        value,
        maxsplit=1,
    )[0]
    truncated = re.sub(
        r"\b(?:with|for\s+20\d{2}|and\s+the\s+zip|and\s+zipcode|and\s+zip)\b.*$",
        "",
        truncated,
    )
    parts = re.split(r"\s*(?:,|&|\band\b|\bplus\b)\s*", truncated)
    specs = []
    seen = set()
    for part in parts:
        name = _clean_requested_drug_name(part)
        if not name or name in seen:
            continue
        seen.add(name)
        spec = {"name": name}
        strengths = _extract_strength_hints(part)
        form_hints = _extract_form_hints(part)
        if strengths:
            spec["strengthHints"] = strengths
        if form_hints:
            spec["formHints"] = form_hints
        specs.append(spec)
    return specs


def _clean_requested_drug_name(value: str) -> str | None:
    value = re.sub(_STRENGTH_RE, " ", value)
    cleaned = re.sub(
        r"\b(?:also|any|drug|drugs|form|forms|if|is|are|it|that|this|medication|medications|medicine|coverage|covered|cost|costs|price|prices|tier|formulary|require|requires|required|requirement|requirements|prior|authorization|pa|quantity|qty|ql|limit|step|therapy|st|for|from|of|my|the|tablet|tablets|capsule|capsules|oral|injectable|injection|solution)\b",
        " ",
        value,
    )
    cleaned = " ".join(cleaned.split())
    return cleaned or None


def _extract_plan_name(normalized_message: str) -> str | None:
    for pattern in _PLAN_NAME_PATTERNS:
        match = re.search(pattern, normalized_message)
        if not match:
            continue
        value = " ".join(match.group("plan").split())
        value = re.sub(r"\bfor\s+20\d{2}\b.*$", "", value).strip()
        value = re.sub(r"\s+for\s+.+$", "", value).strip()
        value = re.sub(
            r"\b(?:check|lookup|look\s+up|find|search|coverage|covered|price|cost|pricing)\b.*$",
            "",
            value,
        ).strip()
        value = re.sub(r"^(?:(?:my|new|plan)\s+)+", "", value).strip()
        if value:
            return value
    return None


def _extract_strength_hints(value: str) -> list[str]:
    return list(
        dict.fromkeys(
            _normalize_strength_hint(match.group(0))
            for match in re.finditer(_STRENGTH_RE, value)
        )
    )


def _normalize_strength_hint(value: str) -> str:
    return " ".join(value.lower().replace("gm", "g").split())


def _extract_form_hints(value: str) -> list[str]:
    normalized = _normalize_text(value)
    hints = [
        hint
        for hint in _DRUG_FORM_HINTS
        if re.search(rf"\b{re.escape(hint)}\b", normalized)
    ]
    return list(dict.fromkeys(hints))


def _dose_hints_by_drug(specs: list[dict[str, Any]]) -> dict[str, dict[str, list[str]]]:
    hints = {}
    for spec in specs:
        name = str(spec.get("name") or "").strip()
        strength_hints = _string_values(spec.get("strengthHints"))
        form_hints = _string_values(spec.get("formHints"))
        if name and (strength_hints or form_hints):
            hints[name] = {
                **({"strengthHints": strength_hints} if strength_hints else {}),
                **({"formHints": form_hints} if form_hints else {}),
            }
    return hints


def _extract_pharmacy_names(normalized_message: str) -> list[str]:
    names = []
    for hint, display in _PHARMACY_NAME_HINTS.items():
        if re.search(rf"\b{re.escape(hint)}\b", normalized_message):
            names.append(display)
    return list(dict.fromkeys(names))


def _extract_zip_code(normalized_message: str) -> str | None:
    match = re.search(r"\b\d{5}\b", normalized_message)
    return match.group(0) if match else None


def _extract_radius(normalized_message: str) -> int | None:
    match = re.search(r"\b(\d{1,2})\s*(?:mile|miles|mi)\b", normalized_message)
    if not match:
        return None
    radius = int(match.group(1))
    return radius if 1 <= radius <= 100 else None


def _matches_current_drug(requested_drug_name: str, session_context: dict[str, Any]) -> bool:
    requested = _normalize_text(requested_drug_name)
    if not requested:
        return False
    for key in ("drugName", "drugDescription"):
        current = _normalize_text(str(session_context.get(key) or ""))
        if current and (requested in current or current in requested):
            return True
    return False


def _remember_resolved_drug_selection(
    session_context: dict[str, Any],
    *,
    query: str,
    selection: dict[str, Any],
) -> bool:
    pending_names = _pending_drug_names(session_context)
    if len(pending_names) <= 1:
        return False

    drug_id = str(selection.get("drugId") or "").strip()
    if not drug_id:
        return False

    pending_key = _pending_drug_key_for_selection(
        pending_names,
        query=query,
        selection=selection,
    )
    if not pending_key:
        return False

    resolved = session_context.get("resolvedDrugSelections")
    if not isinstance(resolved, dict):
        resolved = {}
    resolved[pending_key] = {
        "drugId": drug_id,
        "drugName": selection.get("drugName"),
        "drugDescription": selection.get("drugDescription") or selection.get("drugName"),
    }
    session_context["resolvedDrugSelections"] = resolved

    ordered = [
        resolved.get(_normalize_text(name))
        for name in pending_names
    ]
    for key in ("drugId", "drugName", "drugDescription"):
        session_context.pop(key, None)

    if not all(isinstance(item, dict) and item.get("drugId") for item in ordered):
        session_context.pop("comparedDrugIds", None)
        session_context.pop("comparedDrugNames", None)
        session_context.pop("comparedDrugDescriptions", None)
        session_context.pop("drugUserConfirmed", None)
        return True

    session_context["comparedDrugIds"] = [str(item["drugId"]) for item in ordered if isinstance(item, dict)]
    session_context["comparedDrugNames"] = [
        str(item.get("drugName") or "")
        for item in ordered
        if isinstance(item, dict) and item.get("drugName")
    ]
    session_context["comparedDrugDescriptions"] = [
        str(item.get("drugDescription") or "")
        for item in ordered
        if isinstance(item, dict) and item.get("drugDescription")
    ]
    session_context["drugUserConfirmed"] = True
    return True


def _pending_drug_key_for_selection(
    pending_names: list[str],
    *,
    query: str,
    selection: dict[str, Any],
) -> str | None:
    normalized_query = _normalize_text(query)
    for pending_name in pending_names:
        pending_key = _normalize_text(pending_name)
        if pending_key and normalized_query and (
            pending_key in normalized_query or normalized_query in pending_key
        ):
            return pending_key

    searchable = _normalize_text(
        " ".join(
            str(value)
            for value in (
                selection.get("drugName"),
                selection.get("drugDescription"),
                selection.get("groupName"),
            )
            if value
        )
    )
    matches = [
        _normalize_text(pending_name)
        for pending_name in pending_names
        if _normalize_text(pending_name)
        and searchable
        and (
            _normalize_text(pending_name) in searchable
            or searchable in _normalize_text(pending_name)
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _has_unresolved_requested_drug_selection(session_context: dict[str, Any]) -> bool:
    pending_names = _pending_drug_names(session_context)
    if len(pending_names) <= 1:
        return False
    resolved_ids = _confirmed_drug_ids(session_context)
    if len(resolved_ids) >= len(pending_names):
        return False
    return any(
        not _pending_drug_name_confirmed(pending_name, session_context)
        for pending_name in pending_names
    )


def _pending_drug_name_confirmed(pending_name: str, session_context: dict[str, Any]) -> bool:
    pending = _normalize_text(pending_name)
    if not pending:
        return False

    resolved = session_context.get("resolvedDrugSelections")
    if isinstance(resolved, dict) and isinstance(resolved.get(pending), dict):
        return bool(resolved[pending].get("drugId"))

    if not _confirmed_drug_ids(session_context):
        return False

    scalar_values = [
        str(session_context.get("drugName") or ""),
        str(session_context.get("drugDescription") or ""),
    ]
    list_values = [
        *(_string_values(session_context.get("comparedDrugNames"))),
        *(_string_values(session_context.get("comparedDrugDescriptions"))),
    ]
    for value in scalar_values + list_values:
        normalized_value = _normalize_text(value)
        if normalized_value and (pending in normalized_value or normalized_value in pending):
            return True
    return False


def _drop_stale_option_history(
    session_context: dict[str, Any],
    source_tools: tuple[str, ...],
) -> None:
    history = session_context.get("optionHistory")
    if not isinstance(history, dict):
        return
    updated = {
        key: value
        for key, value in history.items()
        if key not in source_tools
    }
    if updated:
        session_context["optionHistory"] = updated
    else:
        session_context.pop("optionHistory", None)


def _is_stale_coverage_call(
    call: dict[str, Any],
    session_context: dict[str, Any],
) -> bool:
    if call.get("tool") != "check_drug_coverage":
        return False
    args = call.get("args") if isinstance(call.get("args"), dict) else {}

    if session_context.get("pharmacyChangeRequested"):
        proposed_npi = str(args.get("pharmacyNpi") or "")
        previous_npi = str(session_context.get("previousPharmacyNpi") or "")
        if not proposed_npi or (previous_npi and proposed_npi == previous_npi):
            return True

    pending_drug_name = str(session_context.get("pendingDrugName") or "").strip()
    previous_drug_id = str(session_context.get("previousDrugId") or "")
    proposed_drug_id = str(args.get("drugId") or "")
    if pending_drug_name and previous_drug_id and proposed_drug_id == previous_drug_id:
        return True

    return False


def _auto_resolve_search_result(
    args: dict[str, Any],
    result: dict[str, Any],
    session_context: dict[str, Any],
) -> dict[str, Any]:
    drugs = result.get("drugs")
    if not isinstance(drugs, list) or len(drugs) <= 1:
        return {}

    hint = _dose_hint_for_query(str(args.get("name") or result.get("query") or ""), session_context)
    if not hint:
        return {}

    matches = [
        drug
        for drug in drugs
        if isinstance(drug, dict) and _drug_matches_hint(drug, hint)
    ]
    if len(matches) != 1:
        return {}

    selected = matches[0]
    return {
        "drugId": selected.get("drugId"),
        "drugName": selected.get("drugName"),
        "drugDescription": selected.get("drugDescription"),
    }


def _dose_hint_for_query(query: str, session_context: dict[str, Any]) -> dict[str, Any]:
    hints = session_context.get("pendingDrugDoseHints")
    if not isinstance(hints, dict):
        return {}

    normalized_query = _normalize_text(query)
    for name, hint in hints.items():
        normalized_name = _normalize_text(str(name))
        if not normalized_name or not isinstance(hint, dict):
            continue
        if normalized_name in normalized_query or normalized_query in normalized_name:
            return hint
    return {}


def _drug_matches_hint(drug: dict[str, Any], hint: dict[str, Any]) -> bool:
    searchable_raw = " ".join(
        str(value)
        for value in (
            drug.get("drugName"),
            drug.get("drugDescription"),
            drug.get("doseForm"),
            drug.get("groupName"),
        )
        if value
    )
    searchable = _normalize_text(searchable_raw)
    strength_hints = _string_values(hint.get("strengthHints"))
    form_hints = _string_values(hint.get("formHints"))
    if strength_hints and not all(_strength_hint_matches(item, searchable_raw) for item in strength_hints):
        return False
    if form_hints and not all(_form_hint_matches(item, searchable) for item in form_hints):
        return False
    return bool(strength_hints or form_hints)


def _form_hint_matches(hint: str, searchable: str) -> bool:
    normalized_hint = _normalize_text(hint)
    if normalized_hint in searchable:
        return True
    if normalized_hint == "xr":
        return "extended release" in searchable
    if normalized_hint == "er":
        return "extended release" in searchable
    return False


def _strength_hint_matches(hint: str, searchable_raw: str) -> bool:
    normalized_hint = _normalize_strength_hint(hint)
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([a-z%]+)", normalized_hint)
    searchable = searchable_raw.lower()
    if not match:
        return _normalize_text(normalized_hint) in _normalize_text(searchable)
    amount, unit = match.groups()
    return bool(re.search(rf"(?<![\d.]){re.escape(amount)}\s*{re.escape(unit)}\b", searchable))


def _coverage_call_has_unresolved_dependencies(
    call: dict[str, Any],
    *,
    session_context: dict[str, Any],
    tool_results: list[dict[str, Any]],
    same_round_calls: list[dict[str, Any]],
) -> bool:
    if call.get("tool") != "check_drug_coverage":
        return False

    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    service_type = str(args.get("serviceType") or session_context.get("serviceType") or "").upper()
    drug_id = str(args.get("drugId") or "")
    plan_code = str(args.get("planCode") or "")
    year = str(args.get("year") or "")
    pharmacy_npi = str(args.get("pharmacyNpi") or "")

    if not drug_id or not plan_code or not year or service_type not in {"U65", "O65"}:
        return True

    if _has_unresolved_requested_drug_selection(session_context):
        return True

    if _has_tool_call(same_round_calls, "search_drugs") and not _is_known_drug_id(
        drug_id,
        session_context,
        tool_results=tool_results,
    ):
        return True

    if _pending_drug_names(session_context) and not _is_known_drug_id(
        drug_id,
        session_context,
        tool_results=tool_results,
    ):
        return True

    if service_type != "U65":
        return False

    if not pharmacy_npi:
        return True

    if _has_tool_call(same_round_calls, "find_pharmacy") and not session_context.get("pharmacyNpi"):
        return True

    if not _is_known_pharmacy_npi(pharmacy_npi, session_context):
        return True

    return False


def _requires_user_pharmacy(session_context: dict[str, Any]) -> bool:
    intent = str(session_context.get("requestIntent") or "")
    if intent in _PRICING_INTENTS:
        return True
    if session_context.get("pharmacyChangeRequested"):
        return True
    if intent == "coverage" and (
        session_context.get("pendingPharmacyZipCode") or session_context.get("pendingPharmacyNames")
    ):
        return True
    return intent not in _COVERAGE_DETAIL_INTENTS


def _u65_default_pharmacy_npi() -> str:
    return str(get_settings().u65_fallback_pharmacy_npi or "").strip()


def _coverage_calls_from_context(
    session_context: dict[str, Any],
    tool_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    service_type = _resolved_service_type(session_context)
    if service_type not in {"U65", "O65"}:
        return []

    plan_code = str(session_context.get("planCode") or "").strip()
    year = str(session_context.get("year") or session_context.get("planYear") or "").strip()
    if not plan_code or not year:
        return []

    drug_ids = _confirmed_drug_ids(session_context)
    if not drug_ids:
        return []
    if _has_unresolved_requested_drug_selection(session_context):
        return []

    if any(
        envelope.get("tool") in {"search_drugs", "get_plans", "find_pharmacy"}
        and not envelope.get("success")
        for envelope in tool_results
        if isinstance(envelope, dict)
    ):
        return []

    calls: list[dict[str, Any]] = []
    pharmacy_npis = _confirmed_pharmacy_npis(session_context) if service_type == "U65" else [""]
    if service_type == "U65" and not pharmacy_npis:
        return []

    for drug_id in drug_ids:
        for pharmacy_npi in pharmacy_npis:
            args = {
                "drugId": drug_id,
                "planCode": plan_code,
                "year": year,
                "serviceType": service_type,
            }
            if service_type == "U65":
                args["pharmacyNpi"] = pharmacy_npi
            calls.append({"tool": "check_drug_coverage", "args": args})
    return calls


def _confirmed_drug_ids(session_context: dict[str, Any]) -> list[str]:
    values = _string_values(session_context.get("comparedDrugIds"))
    if values:
        return values
    value = str(session_context.get("drugId") or "").strip()
    return [value] if value else []


def _confirmed_pharmacy_npis(session_context: dict[str, Any]) -> list[str]:
    values = _string_values(session_context.get("comparedPharmacyNpis"))
    if values and str(session_context.get("requestIntent") or "") in _PRICING_INTENTS:
        return values
    value = str(session_context.get("pharmacyNpi") or "").strip()
    return [value] if value else []


def _string_values(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _has_equivalent_call(calls: list[dict[str, Any]], proposed: dict[str, Any]) -> bool:
    proposed_tool = proposed.get("tool")
    proposed_args = proposed.get("args") if isinstance(proposed.get("args"), dict) else {}
    return any(
        call.get("tool") == proposed_tool
        and (call.get("args") if isinstance(call.get("args"), dict) else {}) == proposed_args
        for call in calls
    )


def _has_coverage_result(tool_results: list[dict[str, Any]], args: dict[str, Any]) -> bool:
    for envelope in tool_results:
        if not isinstance(envelope, dict) or envelope.get("tool") != "check_drug_coverage":
            continue
        result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
        if (
            str(result.get("drugId") or "") == str(args.get("drugId") or "")
            and str(result.get("planCode") or "") == str(args.get("planCode") or "")
            and str(result.get("planYear") or result.get("year") or "") == str(args.get("year") or "")
            and str(result.get("serviceType") or "").upper() == str(args.get("serviceType") or "").upper()
        ):
            result_npi = str(result.get("pharmacyNpi") or "")
            arg_npi = str(args.get("pharmacyNpi") or "")
            if not arg_npi or result_npi == arg_npi:
                return True
    return False


def _has_tool_call(calls: list[dict[str, Any]], tool_name: str) -> bool:
    return any(call.get("tool") == tool_name for call in calls)


def _has_search_call(calls: list[dict[str, Any]], drug_name: str) -> bool:
    normalized_drug = _normalize_text(drug_name)
    for call in calls:
        if call.get("tool") != "search_drugs":
            continue
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        call_name = _normalize_text(str(args.get("name") or ""))
        if call_name and (normalized_drug in call_name or call_name in normalized_drug):
            return True
    return False


def _has_search_result(drug_name: str, tool_results: list[dict[str, Any]]) -> bool:
    normalized_drug = _normalize_text(drug_name)
    for envelope in tool_results:
        if not isinstance(envelope, dict) or envelope.get("tool") != "search_drugs":
            continue
        args = envelope.get("args") if isinstance(envelope.get("args"), dict) else {}
        if normalized_drug in _normalize_text(str(args.get("name") or "")):
            return True
    return False


def _has_search_history(session_context: dict[str, Any], drug_name: str) -> bool:
    normalized_drug = _normalize_text(drug_name)
    searched_names = _string_values(session_context.get("searchedDrugNames"))
    if any(
        normalized_drug
        and (normalized_drug in _normalize_text(name) or _normalize_text(name) in normalized_drug)
        for name in searched_names
    ):
        return True

    history = session_context.get("optionHistory")
    options = history.get("search_drugs") if isinstance(history, dict) else None
    if not isinstance(options, list):
        return False
    for option in options:
        if not isinstance(option, dict):
            continue
        metadata = option.get("metadata") if isinstance(option.get("metadata"), dict) else {}
        searchable = " ".join(
            str(value)
            for value in (
                option.get("label"),
                metadata.get("drugName"),
                metadata.get("drugDescription"),
                metadata.get("groupName"),
            )
            if value
        )
        normalized_option = _normalize_text(searchable)
        if normalized_option and (
            normalized_drug in normalized_option or normalized_option in normalized_drug
        ):
            return True
    return False


def _remember_searched_drug_name(session_context: dict[str, Any], drug_name: str) -> None:
    normalized = " ".join(str(drug_name or "").split())
    if not normalized:
        return
    values = _string_values(session_context.get("searchedDrugNames"))
    if normalized not in values:
        values.append(normalized)
    session_context["searchedDrugNames"] = values


def _pending_drug_names(session_context: dict[str, Any]) -> list[str]:
    value = session_context.get("pendingDrugNames")
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    value = str(session_context.get("pendingDrugName") or "").strip()
    return [value] if value else []


def _pending_find_pharmacy_args(session_context: dict[str, Any]) -> list[dict[str, Any]]:
    zip_code = str(session_context.get("pendingPharmacyZipCode") or "")
    if not zip_code:
        return []
    base = {
        "zipCode": zip_code,
        "radius": int(session_context.get("pendingPharmacyRadius") or 5),
    }
    names = session_context.get("pendingPharmacyNames")
    if isinstance(names, list) and names:
        return [
            {**base, "pharmacyName": str(name)}
            for name in names
            if str(name).strip()
        ]
    name = str(session_context.get("pendingPharmacyName") or "").strip()
    if name:
        return [{**base, "pharmacyName": name}]
    return [base]


def _pending_pharmacy_names_have_history(session_context: dict[str, Any]) -> bool:
    names = _pending_pharmacy_names(session_context)
    if not names:
        return False
    history = session_context.get("optionHistory")
    options = history.get("find_pharmacy") if isinstance(history, dict) else None
    if not isinstance(options, list):
        return False

    unmatched = {_normalize_text(name) for name in names if _normalize_text(name)}
    for option in options:
        if not isinstance(option, dict):
            continue
        metadata = option.get("metadata") if isinstance(option.get("metadata"), dict) else {}
        searchable = _normalize_text(
            " ".join(
                str(value)
                for value in (option.get("label"), metadata.get("name"))
                if value
            )
        )
        for name in list(unmatched):
            if name in searchable:
                unmatched.discard(name)
    return not unmatched


def _has_plan_selection_history(session_context: dict[str, Any]) -> bool:
    history = session_context.get("optionHistory")
    if isinstance(history, dict) and history.get("get_plans"):
        return True
    options = session_context.get("lastResponseOptions")
    if not isinstance(options, list):
        return False
    return any(
        isinstance(option, dict)
        and str(option.get("sourceTool") or option.get("tool") or "") == "get_plans"
        for option in options
    )


def _pending_pharmacy_names(session_context: dict[str, Any]) -> list[str]:
    value = session_context.get("pendingPharmacyNames")
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    value = str(session_context.get("pendingPharmacyName") or "").strip()
    return [value] if value else []


def _is_known_drug_id(
    drug_id: str,
    session_context: dict[str, Any],
    *,
    tool_results: list[dict[str, Any]] | None = None,
) -> bool:
    if drug_id in _tool_context_values(tool_results or [], "search_drugs", "drugId"):
        return True
    return drug_id in _known_values(
        session_context,
        scalar_keys=("drugId",),
        list_keys=("comparedDrugIds",),
    )


def _is_known_pharmacy_npi(pharmacy_npi: str, session_context: dict[str, Any]) -> bool:
    if not pharmacy_npi:
        return False
    return pharmacy_npi in _known_values(
        session_context,
        scalar_keys=("pharmacyNpi",),
        list_keys=("comparedPharmacyNpis",),
    )


def _known_values(
    session_context: dict[str, Any],
    *,
    scalar_keys: tuple[str, ...],
    list_keys: tuple[str, ...],
) -> set[str]:
    values: set[str] = set()
    for key in scalar_keys:
        value = session_context.get(key)
        if value not in (None, ""):
            values.add(str(value))
    for key in list_keys:
        value = session_context.get(key)
        if isinstance(value, list):
            values.update(str(item) for item in value if item not in (None, ""))

    return values


def _tool_context_values(
    tool_results: list[dict[str, Any]],
    tool_name: str,
    key: str,
) -> set[str]:
    values: set[str] = set()
    for envelope in tool_results:
        if not isinstance(envelope, dict) or envelope.get("tool") != tool_name:
            continue
        result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
        agent = result.get("agent") if isinstance(result.get("agent"), dict) else {}
        for source in (
            dict_or_empty(agent.get("contextUpdates")),
            dict_or_empty(result.get("sessionContextUpdates")),
            result,
        ):
            value = source.get(key) if isinstance(source, dict) else None
            if value not in (None, ""):
                values.add(str(value))
    return values


def _tool_result_values(
    tool_results: list[dict[str, Any]],
    tool_name: str,
    key: str,
) -> set[str]:
    values: set[str] = set()
    for envelope in tool_results:
        if not isinstance(envelope, dict) or envelope.get("tool") != tool_name:
            continue
        result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
        for source in _tool_result_sources(envelope):
            value = source.get(key) if isinstance(source, dict) else None
            if value not in (None, ""):
                values.add(str(value))
        for list_key in _TOOL_RESULT_LIST_KEYS:
            items = result.get(list_key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                value = item.get(key)
                if value not in (None, ""):
                    values.add(str(value))
        for option in result.get("responseOptions") or []:
            if not isinstance(option, dict):
                continue
            metadata = option.get("metadata") if isinstance(option.get("metadata"), dict) else {}
            value = metadata.get(key) or option.get("value")
            if value not in (None, ""):
                values.add(str(value))
    return values


def _plural_context_key(key: str) -> str:
    overrides = {
        "drugId": "comparedDrugIds",
        "drugName": "comparedDrugNames",
        "drugDescription": "comparedDrugDescriptions",
        "planCode": "comparedPlanCodes",
        "planDescription": "comparedPlanDescriptions",
        "pharmacyNpi": "comparedPharmacyNpis",
        "pharmacyName": "comparedPharmacyNames",
        "lastCoverageDisplay": "comparedCoverageDisplays",
    }
    return overrides.get(key, f"compared{key[:1].upper()}{key[1:]}s")
