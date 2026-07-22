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
from typing import Any

from app.config import get_settings
from app.domains.formulary.policy import FormularyDomainPolicy
from app.dspy_programs.modules import (
    ContextBuilderProgram,
    IntentParser,
    ResponseSynthesizer,
    ToolExecutionPlanner,
    ToolPlanner,
)
from app.framework.agent_contracts import AgentDomainPolicy, AgentTurn, ResponseDraft, ToolLoopResult
from app.framework.json_utils import dict_or_empty, get_path, json_dumps, list_of_dicts, parse_json_object
from app.framework.mcp import ToolRegistry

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
        domain_policy: AgentDomainPolicy | None = None,
        max_tool_rounds: int | None = None,
    ) -> None:
        settings = get_settings()
        self.settings = settings
        self.max_tool_rounds = max_tool_rounds or settings.agentic_max_tool_rounds
        self.use_context_builder = settings.dspy_context_builder_enabled
        self.use_execution_planner = settings.dspy_execution_planner_enabled
        self.cache_capabilities = settings.dspy_capability_cache_enabled
        self.registry = registry or ToolRegistry()
        self.domain_policy = domain_policy or FormularyDomainPolicy()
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
        turn = self._prepare_turn(initial_state)

        context_json = self._build_context_json_timed(turn, performance)
        intent, intent_reasoning = self._parse_intent(turn, context_json, performance)
        tool_loop = self._run_tool_loop(turn, intent, context_json, performance)

        context_json = self._build_context_json_timed(turn, performance)
        response = self._synthesize_response(
            turn,
            context_json,
            tool_loop.plan_history,
            performance,
        )
        self._apply_response_metadata(turn, response, tool_loop.selected_calls)

        performance["total_ms"] = _elapsed_ms(workflow_started)
        logger.debug("[agentic_workflow] performance=%s", performance)

        return self._final_state(
            turn=turn,
            intent=intent,
            intent_reasoning=intent_reasoning,
            tool_loop=tool_loop,
            response=response,
            performance=performance,
        )

    def _prepare_turn(self, initial_state: dict[str, Any]) -> AgentTurn:
        message = str(initial_state.get("question") or "").strip()
        session_context = self.domain_policy.prepare_session_context(
            dict(initial_state.get("session_context") or {})
        )
        turn_context_preparer = getattr(self.domain_policy, "prepare_turn_context", None)
        if callable(turn_context_preparer):
            session_context = turn_context_preparer(
                message=message,
                session_context=session_context,
            )

        return AgentTurn(
            message=message,
            session_context=session_context,
            memory=initial_state.get("memory") or {},
            retrieved_context=initial_state.get("retrieved_context") or [],
            correlation_id=(
                str(initial_state.get("_correlation_id"))
                if initial_state.get("_correlation_id")
                else None
            ),
        )

    def _build_context_json_timed(self, turn: AgentTurn, performance: dict[str, int]) -> str:
        """
        Build the context payload used by downstream DSPy calls.

        Called before intent parsing, before later tool-planning rounds, and
        before final response synthesis so each DSPy stage sees current state.
        """
        stage_started = time.perf_counter()
        context_json = self._build_context_json(
            message=turn.message,
            session_context=turn.session_context,
            memory=turn.memory,
            retrieved_context=turn.retrieved_context,
            tool_results=turn.tool_results,
        )
        _add_elapsed_ms(performance, "context_ms", stage_started)
        return context_json

    def _parse_intent(
        self,
        turn: AgentTurn,
        context_json: str,
        performance: dict[str, int],
    ) -> tuple[str, str]:
        """
        Run the DSPy intent parser for the current user turn.

        Called once after context assembly and before any MCP tool planning so
        the planner can receive a compact intent label plus rationale.
        """
        stage_started = time.perf_counter()
        prediction = self.intent_parser.forward(
            user_message=turn.message,
            session_context=context_json,
        )
        _add_elapsed_ms(performance, "dspy_intent_ms", stage_started)

        intent = str(getattr(prediction, "intent", "general") or "general")
        reasoning = str(
            getattr(prediction, "rationale", "")
            or getattr(prediction, "reasoning", "")
            or ""
        )
        return intent, reasoning

    def _run_tool_loop(
        self,
        turn: AgentTurn,
        intent: str,
        initial_context_json: str,
        performance: dict[str, int],
    ) -> ToolLoopResult:
        loop = ToolLoopResult()
        context_json = initial_context_json
        seen_call_keys: set[str] = set()

        for round_index in range(self.max_tool_rounds):
            if round_index > 0 or turn.tool_results:
                context_json = self._build_context_json_timed(turn, performance)

            plan_doc = self._plan_tools(intent, context_json, turn.tool_results, performance)
            loop.plan_history.append(plan_doc)

            calls = self._extract_calls(
                plan_doc,
                session_context=turn.session_context,
                tool_results=turn.tool_results,
            )
            new_calls = _dedupe_calls(calls, seen_call_keys)
            if not new_calls:
                break

            self._execute_tool_calls(turn, new_calls, loop, performance)

            if _plan_done(plan_doc) or _requires_user_input(plan_doc):
                break

            logger.info(
                "[agentic_workflow] round=%d intent=%s calls=%s",
                round_index + 1,
                intent,
                [call.get("tool") for call in new_calls],
            )

        return loop

    def _plan_tools(
        self,
        intent: str,
        context_json: str,
        tool_results: list[dict[str, Any]],
        performance: dict[str, int],
    ) -> dict[str, Any]:
        """
        Ask DSPy for the next MCP tool plan.

        Called once per tool-loop round. The returned JSON is parsed and then
        validated by Python before any tool call is allowed to execute.
        """
        stage_started = time.perf_counter()
        prediction = self.tool_planner.forward(
            intent=intent,
            context_json=context_json,
            capabilities_json=self._capabilities_json(),
        )
        _add_elapsed_ms(performance, "dspy_tool_planning_ms", stage_started)

        tool_plan_json = str(getattr(prediction, "tool_plan_json", "") or "{}")
        executable_plan_json = self._refine_execution_plan(
            tool_plan_json,
            tool_results,
            performance,
        )
        return parse_json_object(executable_plan_json) or parse_json_object(tool_plan_json) or {}

    def _refine_execution_plan(
        self,
        tool_plan_json: str,
        tool_results: list[dict[str, Any]],
        performance: dict[str, int],
    ) -> str:
        """
        Optionally ask DSPy to resolve dependencies in a proposed tool plan.

        Called immediately after `_plan_tools` when execution planning is
        enabled. If disabled, the original tool-plan JSON is returned unchanged.
        """
        if not self.use_execution_planner or self.execution_planner is None:
            return tool_plan_json

        stage_started = time.perf_counter()
        prediction = self.execution_planner.forward(
            tool_plan_json=tool_plan_json,
            tool_results_json=json_dumps(self.domain_policy.compact_tool_results(tool_results)),
        )
        _add_elapsed_ms(performance, "dspy_execution_planning_ms", stage_started)
        return str(getattr(prediction, "executable_plan_json", "") or tool_plan_json)

    def _execute_tool_calls(
        self,
        turn: AgentTurn,
        calls: list[dict[str, Any]],
        loop: ToolLoopResult,
        performance: dict[str, int],
    ) -> None:
        loop.selected_calls.extend(calls)

        stage_started = time.perf_counter()
        round_results = self._invoke_many_tools(calls, correlation_id=turn.correlation_id)
        _add_elapsed_ms(performance, "mcp_tool_execution_ms", stage_started)

        turn.tool_results.extend(round_results)
        loop.tool_errors.extend(
            str(result.get("error"))
            for result in round_results
            if not result.get("success") and result.get("error")
        )
        self.domain_policy.merge_tool_results_into_context(turn.session_context, round_results)

    def _invoke_many_tools(
        self,
        calls: list[dict[str, Any]],
        *,
        correlation_id: str | None,
    ) -> list[dict[str, Any]]:
        try:
            return self.registry.invoke_many(calls, correlation_id=correlation_id)
        except TypeError:
            return self.registry.invoke_many(calls)

    def _synthesize_response(
        self,
        turn: AgentTurn,
        context_json: str,
        plan_history: list[dict[str, Any]],
        performance: dict[str, int],
    ) -> ResponseDraft:
        """
        Run the DSPy response synthesizer to produce the final answer.

        Called after the tool loop stops, using the latest context and compacted
        MCP outputs. Python fills fallback text/options if the DSPy output is
        missing required response pieces.
        """
        stage_started = time.perf_counter()
        prediction = self.response_synthesizer.forward(
            user_message=turn.message,
            context_json=context_json,
            tool_results_json=json_dumps(
                self.domain_policy.compact_tool_results(turn.tool_results)
            ),
            citations_json=json_dumps(
                self.domain_policy.citations_from_retrieval(turn.retrieved_context)
            ),
        )
        _add_elapsed_ms(performance, "dspy_response_ms", stage_started)

        metadata = (
            parse_json_object(str(getattr(prediction, "response_metadata_json", "") or "{}"))
            or {}
        )
        answer = str(getattr(prediction, "answer", "") or "").strip()
        if not answer:
            answer = self.domain_policy.fallback_answer(plan_history, turn.tool_results)

        response_options = list_of_dicts(metadata.get("response_options"))
        if not response_options:
            response_options = self.domain_policy.response_options_from_tool_results(
                turn.tool_results
            )

        return ResponseDraft(
            answer=answer,
            suggested_next_steps=_suggested_next_steps_text(metadata.get("suggested_next_steps")),
            response_options=response_options,
            ui_state=str(
                metadata.get("ui_state")
                or self.domain_policy.ui_state_from_tool_results(turn.tool_results)
                or "AGENTIC"
            ),
            metadata=metadata,
        )

    def _apply_response_metadata(
        self,
        turn: AgentTurn,
        response: ResponseDraft,
        selected_calls: list[dict[str, Any]],
    ) -> None:
        turn.session_context.update(
            dict_or_empty(response.metadata.get("session_context_updates"))
        )

        if response.response_options:
            turn.session_context["lastResponseOptions"] = response.response_options
            self.domain_policy.merge_response_options(
                turn.session_context,
                response.response_options,
            )
        else:
            turn.session_context.pop("lastResponseOptions", None)

        if selected_calls:
            turn.session_context["lastToolNames"] = [
                call.get("tool") for call in selected_calls if call.get("tool")
            ][-8:]

    def _final_state(
        self,
        *,
        turn: AgentTurn,
        intent: str,
        intent_reasoning: str,
        tool_loop: ToolLoopResult,
        response: ResponseDraft,
        performance: dict[str, int],
    ) -> dict[str, Any]:
        return {
            "question": turn.message,
            "session_context": turn.session_context,
            "intent": intent,
            "intent_reasoning": intent_reasoning,
            "selected_tool_calls": tool_loop.selected_calls,
            "tool_results": turn.tool_results,
            "tool_errors": tool_loop.tool_errors,
            "answer": response.answer,
            "suggested_next_steps": response.suggested_next_steps,
            "response_options": response.response_options,
            "ui_state": response.ui_state,
            "conversation_step": response.ui_state,
            "steps_executed": self._steps_executed(),
            "tool_plan_history": tool_loop.plan_history,
            "performance": performance,
            "error": None,
        }

    def _steps_executed(self) -> list[str]:
        return [
            "dspy_intent",
            "dspy_context" if self.use_context_builder else "context_assembly",
            "dspy_tool_planning",
            "dspy_execution_planning" if self.use_execution_planner else "validated_tool_plan",
            "mcp_tool_execution",
            "dspy_response",
        ]

    def _build_context_json(
        self,
        *,
        message: str,
        session_context: dict[str, Any],
        memory: dict[str, Any],
        retrieved_context: list[dict[str, Any]],
        tool_results: list[dict[str, Any]],
    ) -> str:
        """
        Assemble the JSON context passed into DSPy modules.

        Called through `_build_context_json_timed`. By default Python builds the
        context deterministically; when enabled, `ContextBuilderProgram.forward`
        compresses memory/retrieval/session inputs before Python appends current
        tool results and contract metadata.
        """
        if not self.use_context_builder:
            return self.domain_policy.plain_context_json(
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
                session_context=json_dumps(session_context),
                conversation_memory=json_dumps(memory.get("conversation", [])),
                semantic_memory=json_dumps(dict_or_empty(memory.get("semantic"))),
                retrieved_context=json_dumps(retrieved_context),
            )
            context_json = str(getattr(built, "context_json", "") or "")
            parsed_context = parse_json_object(context_json)
            if parsed_context:
                parsed_context["tool_results"] = self.domain_policy.compact_tool_results(
                    tool_results
                )
                parsed_context["agent_contract_version"] = self.domain_policy.contract_version
                return json_dumps(parsed_context)
        except Exception as exc:
            logger.debug("DSPy context builder fallback: %s", exc)

        return self.domain_policy.plain_context_json(
            message=message,
            session_context=session_context,
            memory=memory,
            retrieved_context=retrieved_context,
            tool_results=tool_results,
        )

    def _capabilities_json(self) -> str:
        """
        Serialize discovered MCP capabilities for the DSPy tool planner.

        Called by `_plan_tools` on each planning round. The payload may be
        cached per workflow instance because tool schemas are usually stable
        during a request/session.
        """
        if self.cache_capabilities and self._capabilities_json_cache:
            return self._capabilities_json_cache

        capabilities_json = json_dumps(
            {
                "agent_contract_version": self.domain_policy.contract_version,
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
                domain_policy=self.domain_policy,
            )
            calls.append({"tool": tool_name, "args": resolved_args})
        call_adjuster = getattr(self.domain_policy, "adjust_tool_calls", None)
        if callable(call_adjuster):
            return call_adjuster(
                calls,
                session_context=session_context,
                tool_results=tool_results,
            )
        return calls

    def _available_tool_names(self) -> set[str]:
        if self.cache_capabilities and self._tool_names_cache is not None:
            return self._tool_names_cache
        names = set(self.registry.names())
        if self.cache_capabilities:
            self._tool_names_cache = names
        return names


_AGENTIC_WORKFLOW: Any | None = None
_DSPY_AGENTIC_WORKFLOW: DSPyAgenticWorkflow | None = None


def get_dspy_agentic_workflow() -> DSPyAgenticWorkflow:
    """Return the raw DSPy loop for tests and targeted diagnostics."""

    global _DSPY_AGENTIC_WORKFLOW
    if _DSPY_AGENTIC_WORKFLOW is None:
        _DSPY_AGENTIC_WORKFLOW = DSPyAgenticWorkflow()
    return _DSPY_AGENTIC_WORKFLOW


def get_agentic_workflow() -> Any:
    """Return the production LangGraph-controlled drug coverage workflow."""

    global _AGENTIC_WORKFLOW
    if _AGENTIC_WORKFLOW is None:
        from app.drug_agent.graph.builder import DrugCoverageGraphWorkflow

        _AGENTIC_WORKFLOW = DrugCoverageGraphWorkflow(
            inner_workflow=get_dspy_agentic_workflow(),
        )
    return _AGENTIC_WORKFLOW


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _add_elapsed_ms(metrics: dict[str, int], key: str, started: float) -> None:
    metrics[key] = metrics.get(key, 0) + _elapsed_ms(started)


def _dedupe_calls(calls: list[dict[str, Any]], seen_call_keys: set[str]) -> list[dict[str, Any]]:
    new_calls: list[dict[str, Any]] = []
    for call in calls:
        key = _call_key(call)
        if key in seen_call_keys:
            continue
        seen_call_keys.add(key)
        new_calls.append(call)
    return new_calls


def _suggested_next_steps_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ", ".join(str(item) for item in value if item)
    return ""


def _resolve_argument_placeholders(
    value: Any,
    *,
    session_context: dict[str, Any],
    tool_results: list[dict[str, Any]],
    domain_policy: AgentDomainPolicy,
) -> Any:
    if isinstance(value, dict):
        return {
            key: _resolve_argument_placeholders(
                item,
                session_context=session_context,
                tool_results=tool_results,
                domain_policy=domain_policy,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _resolve_argument_placeholders(
                item,
                session_context=session_context,
                tool_results=tool_results,
                domain_policy=domain_policy,
            )
            for item in value
        ]
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        resolved = _resolve_reference(
            value[2:-1].strip(),
            session_context=session_context,
            tool_results=tool_results,
            domain_policy=domain_policy,
        )
        return value if resolved is None else resolved
    return value


def _resolve_reference(
    reference: str,
    *,
    session_context: dict[str, Any],
    tool_results: list[dict[str, Any]],
    domain_policy: AgentDomainPolicy,
) -> Any:
    if not reference:
        return None
    parts = reference.split(".")
    if parts[0] in {"session", "context", "session_context"}:
        return get_path(session_context, parts[1:])
    if len(parts) == 1:
        value = get_path(session_context, parts)
        if value is not None:
            return value
        return domain_policy.latest_tool_value(parts[0], tool_results)
    return domain_policy.latest_tool_path(parts[0], parts[1:], tool_results)


def _call_key(call: dict[str, Any]) -> str:
    args_json = json.dumps(
        call.get("args", {}),
        default=str,
        ensure_ascii=False,
        sort_keys=True,
    )
    return f"{call.get('tool')}:{args_json}"


def _plan_done(plan_doc: dict[str, Any]) -> bool:
    return bool(plan_doc.get("done") or plan_doc.get("final"))


def _requires_user_input(plan_doc: dict[str, Any]) -> bool:
    clarification = plan_doc.get("clarification")
    if isinstance(clarification, dict) and clarification.get("needed"):
        return True
    return False
