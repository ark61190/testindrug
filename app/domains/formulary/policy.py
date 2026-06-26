"""Formulary-specific context and MCP result policy."""

from __future__ import annotations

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


class FormularyDomainPolicy:
    """Domain behavior used by the generic DSPy/MCP runtime loop."""

    contract_version = AGENT_CONTRACT_VERSION

    def prepare_session_context(self, session_context: dict[str, Any]) -> dict[str, Any]:
        prepared = dict(session_context)
        if not prepared.get("year"):
            prepared["year"] = get_settings().default_year or str(date.today().year)
        return prepared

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

            for source in (
                args,
                result,
                dict_or_empty(agent.get("contextUpdates")),
                dict_or_empty(result.get("sessionContextUpdates")),
            ):
                for key in _CONTEXT_UPDATE_KEYS:
                    remember(key, source.get(key))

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
    ) -> list[dict[str, Any]]:
        options: list[dict[str, Any]] = []
        seen: set[str] = set()
        for envelope in results:
            tool = envelope.get("tool")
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
            "I can help with drug formulary coverage. Please share the plan type, drug, "
            "plan, and year you want to check."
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

