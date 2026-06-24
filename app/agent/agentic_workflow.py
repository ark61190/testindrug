"""DSPy-owned agentic workflow for formulary chat turns.

This replaces the legacy deterministic workflow with a small loop:

1. Build a context payload.
2. Classify intent with DSPy.
3. Ask DSPy to plan MCP tool calls from capability metadata.
4. Execute approved MCP calls through ToolRegistry.
5. Ask DSPy to generate the final grounded response and UI metadata.

The code validates JSON shape and tool names, but it does not encode the
formulary conversation as a Python step machine.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from datetime import date
from typing import Any

from app.config import get_settings
from app.dspy_programs.modules import (
    ContextBuilderProgram,
    IntentParser,
    ResponseSynthesizer,
    ToolExecutionPlanner,
    ToolPlanner,
)
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class DSPyAgenticWorkflow:
    """Small agentic workflow with DSPy as the reasoning owner."""

    def __init__(
        self,
        *,
        registry: ToolRegistry | None = None,
        intent_parser: IntentParser | None = None,
        context_builder: ContextBuilderProgram | None = None,
        tool_planner: ToolPlanner | None = None,
        execution_planner: ToolExecutionPlanner | None = None,
        response_synthesizer: ResponseSynthesizer | None = None,
        max_tool_rounds: int | None = None,
    ) -> None:
        settings = get_settings()
        self.settings = settings
        self.max_tool_rounds = max_tool_rounds or settings.agentic_max_tool_rounds
        self.use_context_builder = settings.dspy_context_builder_enabled
        self.use_execution_planner = settings.dspy_execution_planner_enabled
        self.cache_capabilities = settings.dspy_capability_cache_enabled
        self.registry = registry or ToolRegistry()
        self.intent_parser = intent_parser or IntentParser()
        self.context_builder = (
            context_builder
            if context_builder is not None
            else ContextBuilderProgram()
            if self.use_context_builder
            else None
        )
        self.tool_planner = tool_planner or ToolPlanner()
        self.execution_planner = (
            execution_planner
            if execution_planner is not None
            else ToolExecutionPlanner()
            if self.use_execution_planner
            else None
        )
        self.response_synthesizer = response_synthesizer or ResponseSynthesizer()
        self._capabilities_json_cache: str | None = None
        self._tool_names_cache: set[str] | None = None

    def invoke(self, initial_state: dict[str, Any]) -> dict[str, Any]:
        workflow_started = time.perf_counter()
        performance: dict[str, int] = {}
        message = str(initial_state.get("question") or "").strip()
        session_context = dict(initial_state.get("session_context") or {})
        if not session_context.get("year"):
            session_context["year"] = self.settings.default_year or str(date.today().year)

        memory = initial_state.get("memory") or {}
        retrieved_context = initial_state.get("retrieved_context") or []
        stage_started = time.perf_counter()
        context_json = self._build_context_json(
            message=message,
            session_context=session_context,
            memory=memory,
            retrieved_context=retrieved_context,
            tool_results=[],
        )
        _add_elapsed_ms(performance, "context_ms", stage_started)

        stage_started = time.perf_counter()
        intent_prediction = self.intent_parser.forward(
            user_message=message,
            session_context=context_json,
        )
        _add_elapsed_ms(performance, "dspy_intent_ms", stage_started)
        intent = str(getattr(intent_prediction, "intent", "general") or "general")
        intent_reasoning = str(
            getattr(intent_prediction, "rationale", "")
            or getattr(intent_prediction, "reasoning", "")
            or ""
        )

        tool_results: list[dict[str, Any]] = []
        selected_calls: list[dict[str, Any]] = []
        tool_errors: list[str] = []
        plan_history: list[dict[str, Any]] = []
        seen_call_keys: set[str] = set()

        for round_index in range(self.max_tool_rounds):
            if round_index > 0 or tool_results:
                stage_started = time.perf_counter()
                context_json = self._build_context_json(
                    message=message,
                    session_context=session_context,
                    memory=memory,
                    retrieved_context=retrieved_context,
                    tool_results=tool_results,
                )
                _add_elapsed_ms(performance, "context_ms", stage_started)
            stage_started = time.perf_counter()
            plan_prediction = self.tool_planner.forward(
                intent=intent,
                context_json=context_json,
                capabilities_json=self._capabilities_json(),
            )
            _add_elapsed_ms(performance, "dspy_tool_planning_ms", stage_started)
            tool_plan_json = str(getattr(plan_prediction, "tool_plan_json", "") or "{}")

            executable_plan_json = tool_plan_json
            if self.use_execution_planner and self.execution_planner is not None:
                stage_started = time.perf_counter()
                execution_prediction = self.execution_planner.forward(
                    tool_plan_json=tool_plan_json,
                    tool_results_json=_json_dumps(_compact_tool_results(tool_results)),
                )
                executable_plan_json = str(
                    getattr(execution_prediction, "executable_plan_json", "") or tool_plan_json
                )
                _add_elapsed_ms(performance, "dspy_execution_planning_ms", stage_started)

            plan_doc = _parse_json_object(executable_plan_json) or _parse_json_object(tool_plan_json) or {}
            plan_history.append(plan_doc)
            calls = self._extract_calls(
                plan_doc,
                session_context=session_context,
                tool_results=tool_results,
            )
            new_calls = []
            for call in calls:
                key = _call_key(call)
                if key in seen_call_keys:
                    continue
                seen_call_keys.add(key)
                new_calls.append(call)

            if not new_calls:
                break

            selected_calls.extend(new_calls)
            stage_started = time.perf_counter()
            round_results = self.registry.invoke_many(new_calls)
            _add_elapsed_ms(performance, "mcp_tool_execution_ms", stage_started)
            tool_results.extend(round_results)
            tool_errors.extend(
                str(result.get("error"))
                for result in round_results
                if not result.get("success") and result.get("error")
            )
            _merge_tool_results_into_context(session_context, round_results)

            if _plan_done(plan_doc) or _requires_user_input(plan_doc):
                break

            logger.info(
                "[agentic_workflow] round=%d intent=%s calls=%s",
                round_index + 1,
                intent,
                [call.get("tool") for call in new_calls],
            )

        stage_started = time.perf_counter()
        context_json = self._build_context_json(
            message=message,
            session_context=session_context,
            memory=memory,
            retrieved_context=retrieved_context,
            tool_results=tool_results,
        )
        _add_elapsed_ms(performance, "context_ms", stage_started)
        stage_started = time.perf_counter()
        response_prediction = self.response_synthesizer.forward(
            user_message=message,
            context_json=context_json,
            tool_results_json=_json_dumps(_compact_tool_results(tool_results)),
            citations_json=_json_dumps(_citations_from_retrieval(retrieved_context)),
        )
        _add_elapsed_ms(performance, "dspy_response_ms", stage_started)
        answer = str(getattr(response_prediction, "answer", "") or "").strip()
        metadata = _parse_json_object(str(getattr(response_prediction, "response_metadata_json", "") or "{}")) or {}

        session_context.update(_dict_or_empty(metadata.get("session_context_updates")))
        suggested_next_steps = metadata.get("suggested_next_steps") or []
        if isinstance(suggested_next_steps, str):
            suggested_next_steps_text = suggested_next_steps
        else:
            suggested_next_steps_text = ", ".join(str(item) for item in suggested_next_steps if item)

        if not answer:
            answer = _fallback_answer(plan_history, tool_results)

        response_options = _list_of_dicts(metadata.get("response_options"))
        if not response_options:
            response_options = _response_options_from_tool_results(tool_results)
        ui_state = str(metadata.get("ui_state") or _ui_state_from_tool_results(tool_results) or "AGENTIC")
        if response_options:
            session_context["lastResponseOptions"] = response_options
            _merge_option_history(session_context, response_options)
        else:
            session_context.pop("lastResponseOptions", None)
        if selected_calls:
            session_context["lastToolNames"] = [
                call.get("tool") for call in selected_calls if call.get("tool")
            ][-8:]
        performance["total_ms"] = _elapsed_ms(workflow_started)
        logger.debug("[agentic_workflow] performance=%s", performance)

        return {
            "question": message,
            "session_context": session_context,
            "intent": intent,
            "intent_reasoning": intent_reasoning,
            "selected_tool_calls": selected_calls,
            "tool_results": tool_results,
            "tool_errors": tool_errors,
            "answer": answer,
            "suggested_next_steps": suggested_next_steps_text,
            "response_options": response_options,
            "ui_state": ui_state,
            "conversation_step": ui_state,
            "steps_executed": [
                "dspy_intent",
                "dspy_context" if self.use_context_builder else "context_assembly",
                "dspy_tool_planning",
                "dspy_execution_planning" if self.use_execution_planner else "validated_tool_plan",
                "mcp_tool_execution",
                "dspy_response",
            ],
            "tool_plan_history": plan_history,
            "performance": performance,
            "error": None,
        }

    def _build_context_json(
        self,
        *,
        message: str,
        session_context: dict[str, Any],
        memory: dict[str, Any],
        retrieved_context: list[dict[str, Any]],
        tool_results: list[dict[str, Any]],
    ) -> str:
        if not self.use_context_builder:
            return _plain_context_json(
                message=message,
                session_context=session_context,
                memory=memory,
                retrieved_context=retrieved_context,
                tool_results=tool_results,
            )
        try:
            if self.context_builder is None:
                raise RuntimeError("DSPy context builder is enabled but not configured.")
            built = self.context_builder.forward(
                user_message=message,
                session_context=_json_dumps(session_context),
                conversation_memory=_json_dumps(memory.get("conversation", [])),
                semantic_memory=_json_dumps(_dict_or_empty(memory.get("semantic"))),
                retrieved_context=_json_dumps(retrieved_context),
            )
            context_json = str(getattr(built, "context_json", "") or "")
            parsed_context = _parse_json_object(context_json)
            if parsed_context:
                parsed_context["tool_results"] = _compact_tool_results(tool_results)
                parsed_context["agent_contract_version"] = "formulary-agent-result-v2"
                return _json_dumps(parsed_context)
        except Exception as exc:
            logger.debug("DSPy context builder fallback: %s", exc)

        return _plain_context_json(
            message=message,
            session_context=session_context,
            memory=memory,
            retrieved_context=retrieved_context,
            tool_results=tool_results,
        )

    def _capabilities_json(self) -> str:
        if self.cache_capabilities and self._capabilities_json_cache:
            return self._capabilities_json_cache

        capabilities_json = _json_dumps(
            {
                "agent_contract_version": "formulary-agent-result-v2",
                "tools": self.registry.list_definitions(),
                "capabilities": [asdict(capability) for capability in self.registry.capabilities()],
            }
        )
        if self.cache_capabilities:
            self._capabilities_json_cache = capabilities_json
        return capabilities_json

    def _extract_calls(
        self,
        plan_doc: dict[str, Any],
        *,
        session_context: dict[str, Any],
        tool_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        raw_calls = (
            plan_doc.get("calls")
            or plan_doc.get("tool_calls")
            or plan_doc.get("tools")
            or []
        )
        if isinstance(raw_calls, dict):
            raw_calls = [raw_calls]
        if not isinstance(raw_calls, list):
            return []

        available = self._available_tool_names()
        calls: list[dict[str, Any]] = []
        for raw in raw_calls:
            if not isinstance(raw, dict):
                continue
            tool_name = str(raw.get("tool") or raw.get("name") or "").strip()
            if not tool_name or tool_name not in available:
                continue
            args = raw.get("args") if "args" in raw else raw.get("arguments", {})
            if not isinstance(args, dict):
                args = {}
            resolved_args = _resolve_argument_placeholders(
                args,
                session_context=session_context,
                tool_results=tool_results,
            )
            calls.append({"tool": tool_name, "args": resolved_args})
        return calls

    def _available_tool_names(self) -> set[str]:
        if self.cache_capabilities and self._tool_names_cache is not None:
            return self._tool_names_cache
        names = set(self.registry.names())
        if self.cache_capabilities:
            self._tool_names_cache = names
        return names


_AGENTIC_WORKFLOW: DSPyAgenticWorkflow | None = None


def get_agentic_workflow() -> DSPyAgenticWorkflow:
    global _AGENTIC_WORKFLOW
    if _AGENTIC_WORKFLOW is None:
        _AGENTIC_WORKFLOW = DSPyAgenticWorkflow()
    return _AGENTIC_WORKFLOW


def _json_dumps(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _add_elapsed_ms(metrics: dict[str, int], key: str, started: float) -> None:
    metrics[key] = metrics.get(key, 0) + _elapsed_ms(started)


def _plain_context_json(
    *,
    message: str,
    session_context: dict[str, Any],
    memory: dict[str, Any],
    retrieved_context: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
) -> str:
    return _json_dumps(
        {
            "user_message": message,
            "session_context": session_context,
            "memory": memory,
            "retrieved_context": retrieved_context,
            "tool_results": _compact_tool_results(tool_results),
            "agent_contract_version": "formulary-agent-result-v2",
        }
    )


def _resolve_argument_placeholders(
    value: Any,
    *,
    session_context: dict[str, Any],
    tool_results: list[dict[str, Any]],
) -> Any:
    if isinstance(value, dict):
        return {
            key: _resolve_argument_placeholders(
                item,
                session_context=session_context,
                tool_results=tool_results,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _resolve_argument_placeholders(
                item,
                session_context=session_context,
                tool_results=tool_results,
            )
            for item in value
        ]
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        resolved = _resolve_reference(
            value[2:-1].strip(),
            session_context=session_context,
            tool_results=tool_results,
        )
        return value if resolved is None else resolved
    return value


def _resolve_reference(
    reference: str,
    *,
    session_context: dict[str, Any],
    tool_results: list[dict[str, Any]],
) -> Any:
    if not reference:
        return None
    parts = reference.split(".")
    if parts[0] in {"session", "context", "session_context"}:
        return _get_path(session_context, parts[1:])
    if len(parts) == 1:
        value = _get_path(session_context, parts)
        if value is not None:
            return value
        return _latest_tool_value(parts[0], tool_results)
    return _latest_tool_path(parts[0], parts[1:], tool_results)


def _latest_tool_value(key: str, tool_results: list[dict[str, Any]]) -> Any:
    for envelope in reversed(tool_results):
        for source in _tool_result_sources(envelope):
            value = source.get(key) if isinstance(source, dict) else None
            if value not in (None, ""):
                return value
    return None


def _latest_tool_path(tool_name: str, path: list[str], tool_results: list[dict[str, Any]]) -> Any:
    for envelope in reversed(tool_results):
        if envelope.get("tool") != tool_name:
            continue
        for source in _tool_result_sources(envelope):
            value = _get_path(source, path)
            if value not in (None, ""):
                return value
    return None


def _tool_result_sources(envelope: dict[str, Any]) -> list[dict[str, Any]]:
    result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
    agent = result.get("agent") if isinstance(result.get("agent"), dict) else {}
    return [
        _dict_or_empty(agent.get("contextUpdates")),
        _dict_or_empty(result.get("sessionContextUpdates")),
        result,
        envelope.get("args") if isinstance(envelope.get("args"), dict) else {},
    ]


def _get_path(value: Any, path: list[str]) -> Any:
    current = value
    for part in path:
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list) and part.isdigit():
            index = int(part)
            if index >= len(current):
                return None
            current = current[index]
        else:
            return None
    return current


def _parse_json_object(text: str) -> dict[str, Any] | None:
    value = _parse_json(text)
    return value if isinstance(value, dict) else None


def _parse_json(text: str) -> Any:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = min([idx for idx in (text.find("{"), text.find("[")) if idx >= 0], default=-1)
    if start < 0:
        return None
    for end in range(len(text), start, -1):
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            continue
    return None


def _call_key(call: dict[str, Any]) -> str:
    return f"{call.get('tool')}:{json.dumps(call.get('args', {}), default=str, ensure_ascii=False, sort_keys=True)}"


def _plan_done(plan_doc: dict[str, Any]) -> bool:
    return bool(plan_doc.get("done") or plan_doc.get("final"))


def _requires_user_input(plan_doc: dict[str, Any]) -> bool:
    clarification = plan_doc.get("clarification")
    if isinstance(clarification, dict) and clarification.get("needed"):
        return True
    return False


def _dict_or_empty(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list_of_dicts(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _compact_tool_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
        item["result"] = _compact_result_payload(result)
        compacted.append(item)
    return compacted


def _compact_result_payload(result: dict[str, Any]) -> dict[str, Any]:
    keep_keys = {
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
    compact = {key: result[key] for key in keep_keys if key in result}
    for key in ("responseOptions", "drugs", "plans", "pharmacies"):
        value = result.get(key)
        if isinstance(value, list):
            compact[key] = value

    agent = compact.get("agent")
    if isinstance(agent, dict) and isinstance(agent.get("responseOptions"), list):
        compact["agent"] = dict(agent)
    return compact


def _response_options_from_tool_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def _merge_option_history(ctx: dict[str, Any], options: list[dict[str, Any]]) -> None:
    history = ctx.get("optionHistory")
    if not isinstance(history, dict):
        history = {}

    for option in options:
        if not isinstance(option, dict):
            continue
        tool = str(option.get("sourceTool") or option.get("tool") or "unknown")
        if not tool or tool == "unknown":
            metadata = option.get("metadata") if isinstance(option.get("metadata"), dict) else {}
            if metadata.get("drugId"):
                tool = "search_drugs"
            elif metadata.get("planCode"):
                tool = "get_plans"
            elif metadata.get("pharmacyNpi"):
                tool = "find_pharmacy"
        bucket = history.get(tool)
        if not isinstance(bucket, list):
            bucket = []

        key = f"{option.get('value')}:{option.get('label')}"
        existing_keys = {f"{item.get('value')}:{item.get('label')}" for item in bucket if isinstance(item, dict)}
        if key not in existing_keys:
            bucket.append(option)
        history[tool] = bucket

    ctx["optionHistory"] = history


def _ui_state_from_tool_results(results: list[dict[str, Any]]) -> str | None:
    for envelope in reversed(results):
        result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
        agent = result.get("agent") if isinstance(result.get("agent"), dict) else {}
        if agent.get("selectionRequired") or agent.get("status") == "selection_required":
            return "SELECTION_REQUIRED"
        if agent.get("status") == "final_answer_ready":
            return "COVERAGE_RESULT"
    return None


def _merge_tool_results_into_context(ctx: dict[str, Any], results: list[dict[str, Any]]) -> None:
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
            _dict_or_empty(agent.get("contextUpdates")),
            _dict_or_empty(result.get("sessionContextUpdates")),
        ):
            for key in (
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
            ):
                remember(key, source.get(key))

        if result.get("genericEquivalent"):
            ctx["genericEquivalent"] = result["genericEquivalent"]
        if result.get("brandEquivalent"):
            ctx["brandEquivalent"] = result["brandEquivalent"]
        if result.get("coverageDisplay"):
            remember("lastCoverageDisplay", result.get("coverageDisplay"))

    for key, values in values_by_key.items():
        if len(values) == 1:
            ctx[key] = values[0]
        elif values:
            ctx[_plural_context_key(key)] = values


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


def _citations_from_retrieval(retrieved_context: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"source": item.get("source"), "citation": item.get("citation"), "score": item.get("score")}
        for item in retrieved_context
        if isinstance(item, dict)
    ]


def _fallback_answer(plan_history: list[dict[str, Any]], tool_results: list[dict[str, Any]]) -> str:
    for plan in reversed(plan_history):
        clarification = plan.get("clarification")
        if isinstance(clarification, dict) and clarification.get("needed") and clarification.get("question"):
            return str(clarification["question"])
    if tool_results:
        return "I found formulary information and need one more detail to finish the answer."
    return "I can help with drug formulary coverage. Please share the plan type, drug, plan, and year you want to check."
