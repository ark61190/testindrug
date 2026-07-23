"""LangGraph-controlled drug coverage subagent workflow."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agent.agentic_workflow import DSPyAgenticWorkflow
from app.config import get_settings
from app.domains.formulary.policy import FormularyDomainPolicy, plan_lookup_name
from app.drug_agent.graph.routes import route_after_policy, route_after_validation
from app.drug_agent.graph.state import DrugAgentState
from app.drug_agent.observability.tracing import record_graph_step
from app.drug_agent.policies.invalidation import apply_dependency_invalidation
from app.drug_agent.policies.pricing import is_o65_pricing_unsupported, o65_pricing_message
from app.drug_agent.policies.validation import coverage_result_matches_context
from app.framework.mcp import ToolRegistry

logger = logging.getLogger(__name__)

_SERVICE_TYPES = {"U65", "O65"}
_COVERAGE_TERMS = (
    "covered",
    "coverage",
    "formulary",
    "tier",
    "tier level",
    "prior auth",
    "prior authorization",
    "preauth",
    "authorization required",
    "need authorization",
    "needs authorization",
    "step therapy",
    "quantity limit",
    "quantity limits",
    "restriction",
    "restrictions",
)
_DETAIL_INTENTS = {"coverage", "prior_authorization", "step_therapy", "quantity_limit", "tier"}
_PRICING_INTENTS = {"pricing", "coverage_and_pricing"}
_PRICING_TERMS = (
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
_PHARMACY_TERMS = ("pharmacy", "pharmacies", "cvs", "walgreens", "walmart", "publix", "costco", "kroger")


class DrugCoverageGraphWorkflow:
    """
    Production wrapper around the existing DSPy/MCP loop.

    LangGraph owns deterministic flow control, session normalization, plan-name
    resolution, blocking policies, and result validation. The inner DSPy
    workflow still handles bounded interpretation, tool planning, and grounded
    response synthesis.
    """

    def __init__(
        self,
        *,
        inner_workflow: Any | None = None,
        registry: ToolRegistry | None = None,
        domain_policy: FormularyDomainPolicy | None = None,
        checkpointer: Any | None = None,
    ) -> None:
        self.inner_workflow = inner_workflow or DSPyAgenticWorkflow(
            registry=registry,
            domain_policy=domain_policy,
        )
        self.registry = registry or getattr(self.inner_workflow, "registry", None) or ToolRegistry()
        self.domain_policy = (
            domain_policy
            or getattr(self.inner_workflow, "domain_policy", None)
            or FormularyDomainPolicy()
        )
        graph_builder = self._build_graph()
        self.graph = (
            graph_builder.compile(checkpointer=checkpointer)
            if checkpointer is not None
            else graph_builder.compile()
        )

    def invoke(self, initial_state: dict[str, Any]) -> dict[str, Any]:
        state = self._initial_graph_state(initial_state)
        session_id = str(
            state.get("session_id")
            or state.get("trace_id")
            or state.get("session_context", {}).get("_session_id")
            or "drug-agent-session"
        )
        final = self.graph.invoke(
            state,
            config={"configurable": {"thread_id": session_id}},
        )
        return dict(final.get("final_state") or self._state_to_final_state(final))

    def _build_graph(self):
        workflow = StateGraph(DrugAgentState)
        workflow.add_node("load_session_state", self.load_session_state)
        workflow.add_node("interpret_request", self.interpret_request)
        workflow.add_node("resolve_pending_clarification", self.resolve_pending_clarification)
        workflow.add_node("apply_state_update", self.apply_state_update)
        workflow.add_node("resolve_plan", self.resolve_plan)
        workflow.add_node("validate_plan", self.validate_plan)
        workflow.add_node("validate_request_policy", self.validate_request_policy)
        workflow.add_node("resolve_drug", self.resolve_drug)
        workflow.add_node("resolve_multiple_drugs", self.resolve_multiple_drugs)
        workflow.add_node("resolve_pharmacy", self.resolve_pharmacy)
        workflow.add_node("call_coverage", self.call_coverage)
        workflow.add_node("validate_tool_results", self.validate_tool_results)
        workflow.add_node("generate_response", self.generate_response)
        workflow.add_node("handle_error", self.handle_error)
        workflow.add_node("save_checkpoint", self.save_checkpoint)

        workflow.add_edge(START, "load_session_state")
        workflow.add_edge("load_session_state", "interpret_request")
        workflow.add_edge("interpret_request", "resolve_pending_clarification")
        workflow.add_edge("resolve_pending_clarification", "apply_state_update")
        workflow.add_edge("apply_state_update", "resolve_plan")
        workflow.add_edge("resolve_plan", "validate_plan")
        workflow.add_edge("validate_plan", "validate_request_policy")
        workflow.add_conditional_edges(
            "validate_request_policy",
            route_after_policy,
            {
                "continue": "resolve_drug",
                "respond": "generate_response",
                "error": "handle_error",
            },
        )
        workflow.add_edge("resolve_drug", "resolve_multiple_drugs")
        workflow.add_edge("resolve_multiple_drugs", "resolve_pharmacy")
        workflow.add_edge("resolve_pharmacy", "call_coverage")
        workflow.add_edge("call_coverage", "validate_tool_results")
        workflow.add_conditional_edges(
            "validate_tool_results",
            route_after_validation,
            {
                "respond": "generate_response",
                "error": "handle_error",
            },
        )
        workflow.add_edge("handle_error", "generate_response")
        workflow.add_edge("generate_response", "save_checkpoint")
        workflow.add_edge("save_checkpoint", END)
        return workflow

    def _initial_graph_state(self, initial_state: dict[str, Any]) -> DrugAgentState:
        context = dict(initial_state.get("session_context") or {})
        session_id = str(initial_state.get("session_id") or context.get("_session_id") or "")
        trace_id = str(initial_state.get("_correlation_id") or initial_state.get("trace_id") or session_id or "")

        if initial_state.get("plan_name"):
            context["planName"] = initial_state["plan_name"]
            context["pendingPlanName"] = initial_state["plan_name"]
        if initial_state.get("benefit_year"):
            context["year"] = str(initial_state["benefit_year"])

        return {
            "session_id": session_id or trace_id or "drug-agent-session",
            "user_id": str(initial_state.get("user_id") or ""),
            "messages": list(initial_state.get("messages") or []),
            "current_request": str(initial_state.get("question") or initial_state.get("user_message") or ""),
            "plan_name": str(initial_state.get("plan_name") or context.get("planName") or ""),
            "benefit_year": int(initial_state.get("benefit_year") or _int_or_default(context.get("year"))),
            "initial_state": dict(initial_state),
            "session_context": context,
            "memory": dict(initial_state.get("memory") or {}),
            "retrieved_context": list(initial_state.get("retrieved_context") or []),
            "tool_results": list(initial_state.get("tool_results") or []),
            "selected_tool_calls": list(initial_state.get("selected_tool_calls") or []),
            "response_options": list(initial_state.get("response_options") or []),
            "changed_fields": {},
            "inherited_fields": {},
            "cleared_fields": [],
            "resolved_references": {},
            "coverage_results": [],
            "graph_steps": [],
            "trace_id": trace_id or session_id or "drug-agent-trace",
        }

    def load_session_state(self, state: DrugAgentState) -> dict[str, Any]:
        context = self.domain_policy.prepare_session_context(dict(state.get("session_context") or {}))
        previous_context = dict(context)

        plan_name = str(state.get("plan_name") or "").strip()
        changed_fields: dict[str, Any] = {}
        if plan_name and _plan_name_changed(plan_name, previous_context):
            context["planName"] = plan_name
            context["pendingPlanName"] = plan_name
            changed_fields["plan_name"] = plan_name
        elif plan_name:
            context["planName"] = plan_name
            context["pendingPlanName"] = plan_name

        year = state.get("benefit_year") or _int_or_default(context.get("year"))
        if year and str(context.get("year") or "") != str(year):
            context["year"] = str(year)
            changed_fields["benefit_year"] = year

        return {
            "session_context": context,
            "changed_fields": changed_fields,
            "graph_steps": record_graph_step(state, "load_session_state"),
        }

    def interpret_request(self, state: DrugAgentState) -> dict[str, Any]:
        message = str(state.get("current_request") or "")
        context = self.domain_policy.prepare_turn_context(
            message=message,
            session_context=dict(state.get("session_context") or {}),
        )
        changed_fields = dict(state.get("changed_fields") or {})
        _remember_context_changes(changed_fields, state.get("session_context") or {}, context)

        classified_intent = _classify_intent(message)
        intent = _effective_turn_intent(classified_intent, context)
        request_type = _classify_request_type(message, context)
        if context.get("_turnSelectionSourceTool") and request_type == "new_request":
            request_type = "clarification_answer"
        context["requestIntent"] = intent
        context["requestType"] = request_type
        drug_names = _drug_names_from_context(context)
        service_type = _resolved_service_type(context)

        return {
            "session_context": context,
            "changed_fields": changed_fields,
            "intent": intent,
            "request_type": request_type,
            "drug_names": drug_names,
            "service_type": service_type or state.get("service_type"),
            "zipcode": context.get("pendingPharmacyZipCode") or context.get("zipCode"),
            "pharmacy_name": context.get("pendingPharmacyName") or context.get("pharmacyName"),
            "pharmacy_radius": _int_or_none(context.get("pendingPharmacyRadius") or context.get("radius")),
            "pharmacy_npi": context.get("pharmacyNpi"),
            "graph_steps": record_graph_step(
                state,
                "interpret_request",
                attributes={"intent": intent, "request_type": request_type},
            ),
        }

    def resolve_pending_clarification(self, state: DrugAgentState) -> dict[str, Any]:
        context = dict(state.get("session_context") or {})
        pending = context.get("pending_clarification") or context.get("pendingClarification")
        message = str(state.get("current_request") or "").strip()
        updates: dict[str, Any] = {}

        if isinstance(pending, dict) and pending.get("field") and message:
            field = str(pending["field"])
            value = _extract_clarification_value(field, message)
            if value:
                context[field] = value
                updates["resolved_references"] = {field: value}
                context.pop("pending_clarification", None)
                context.pop("pendingClarification", None)
                changed_fields = dict(state.get("changed_fields") or {})
                changed_fields[field] = value
                updates["changed_fields"] = changed_fields

        updates["session_context"] = context
        updates["graph_steps"] = record_graph_step(state, "resolve_pending_clarification")
        return updates

    def apply_state_update(self, state: DrugAgentState) -> dict[str, Any]:
        context = dict(state.get("session_context") or {})
        cleared = apply_dependency_invalidation(context, dict(state.get("changed_fields") or {}))
        return {
            "session_context": context,
            "cleared_fields": list(state.get("cleared_fields") or []) + cleared,
            "graph_steps": record_graph_step(
                state,
                "apply_state_update",
                attributes={"cleared": cleared},
            ),
        }

    def resolve_plan(self, state: DrugAgentState) -> dict[str, Any]:
        if state.get("error_code") or state.get("requires_user_input"):
            return {"graph_steps": record_graph_step(state, "resolve_plan")}
        if _request_can_defer_plan_collection(state):
            return {
                "graph_steps": record_graph_step(
                    state,
                    "resolve_plan",
                    attributes={"status": "not_required"},
                )
            }

        context = dict(state.get("session_context") or {})
        if _plan_is_resolved(context):
            return {
                "plan_code": str(context.get("planCode") or ""),
                "service_type": _resolved_service_type(context),
                "graph_steps": record_graph_step(state, "resolve_plan", attributes={"status": "already_resolved"}),
            }

        plan_name = str(context.get("pendingPlanName") or context.get("planName") or state.get("plan_name") or "").strip()
        if not plan_name:
            service_type = _resolved_service_type(context)
            if service_type:
                return {
                    "service_type": service_type,
                    "graph_steps": record_graph_step(
                        state,
                        "resolve_plan",
                        attributes={"status": "service_type_only"},
                    ),
                }
            return _clarification_update(
                state,
                context,
                field="plan_name",
                question="What plan name should I use for this formulary check?",
                step_name="resolve_plan",
            )

        year = str(context.get("year") or state.get("benefit_year") or get_settings().default_year or date.today().year)
        call = {"tool": "get_plans", "args": {"year": year, "planName": plan_lookup_name(plan_name)}}
        tool_results = self._invoke_many_tools([call], correlation_id=state.get("trace_id"))
        merged_tool_results = list(state.get("tool_results") or []) + tool_results
        self.domain_policy.merge_tool_results_into_context(context, tool_results)

        plan_result = tool_results[0] if tool_results else {}
        result_payload = plan_result.get("result") if isinstance(plan_result.get("result"), dict) else {}
        if not plan_result.get("success"):
            return {
                "session_context": context,
                "tool_results": merged_tool_results,
                "selected_tool_calls": list(state.get("selected_tool_calls") or []) + [call],
                "error_code": "plan_lookup_failed",
                "error_message": str(plan_result.get("error") or "Plan lookup failed."),
                "graph_steps": record_graph_step(state, "resolve_plan", attributes={"status": "failed"}),
            }
        if not result_payload.get("found"):
            return _clarification_update(
                state,
                context,
                field="plan_name",
                question=f"I could not find a plan matching '{plan_name}'. What plan name should I use?",
                step_name="resolve_plan",
                tool_results=merged_tool_results,
            )

        agent = result_payload.get("agent") if isinstance(result_payload.get("agent"), dict) else {}
        if agent.get("selectionRequired") or agent.get("status") == "selection_required":
            options = self.domain_policy.response_options_from_tool_results(tool_results, context)
            if options:
                context["lastResponseOptions"] = options
                self.domain_policy.merge_response_options(context, options)
            return {
                "session_context": context,
                "tool_results": merged_tool_results,
                "selected_tool_calls": list(state.get("selected_tool_calls") or []) + [call],
                "response_options": options,
                "requires_user_input": True,
                "clarification_field": "plan_code",
                "clarification_question": "I found more than one matching plan. Which plan should I use?",
                "answer": "I found more than one matching plan. Which plan should I use?",
                "graph_steps": record_graph_step(state, "resolve_plan", attributes={"status": "selection_required"}),
            }

        service_type = _resolved_service_type(context)
        context_updates = agent.get("contextUpdates") if isinstance(agent.get("contextUpdates"), dict) else {}
        if context_updates.get("planUserConfirmed") is True:
            context["planUserConfirmed"] = True
        return {
            "session_context": context,
            "tool_results": merged_tool_results,
            "selected_tool_calls": list(state.get("selected_tool_calls") or []) + [call],
            "plan_code": str(context.get("planCode") or ""),
            "service_type": service_type,
            "graph_steps": record_graph_step(
                state,
                "resolve_plan",
                attributes={"status": "resolved", "service_type": service_type},
            ),
        }

    def validate_plan(self, state: DrugAgentState) -> dict[str, Any]:
        context = dict(state.get("session_context") or {})
        if state.get("error_code") or state.get("requires_user_input"):
            return {"graph_steps": record_graph_step(state, "validate_plan")}
        if _request_can_defer_plan_collection(state):
            return {"graph_steps": record_graph_step(state, "validate_plan", attributes={"status": "not_required"})}
        if _resolved_service_type(context) or context.get("planCode"):
            return {
                "service_type": _resolved_service_type(context),
                "plan_code": str(context.get("planCode") or ""),
                "graph_steps": record_graph_step(state, "validate_plan", attributes={"status": "ok"}),
            }
        return _clarification_update(
            state,
            context,
            field="plan_name",
            question="Please share the plan name so I can check the correct formulary.",
            step_name="validate_plan",
        )

    def validate_request_policy(self, state: DrugAgentState) -> dict[str, Any]:
        context = dict(state.get("session_context") or {})
        service_type = _resolved_service_type(context) or str(state.get("service_type") or "").upper()
        intent = str(state.get("intent") or "general")
        if is_o65_pricing_unsupported(intent, service_type):
            answer = o65_pricing_message(state.get("drug_names") or _drug_names_from_context(context))
            return {
                "answer": answer,
                "error_code": "unsupported_o65_pricing",
                "error_message": answer,
                "service_type": service_type,
                "session_context": context,
                "graph_steps": record_graph_step(
                    state,
                    "validate_request_policy",
                    attributes={"status": "unsupported_o65_pricing"},
                ),
            }
        return {
            "service_type": service_type,
            "graph_steps": record_graph_step(state, "validate_request_policy", attributes={"status": "ok"}),
        }

    def resolve_drug(self, state: DrugAgentState) -> dict[str, Any]:
        if state.get("error_code") or state.get("requires_user_input"):
            return {"graph_steps": record_graph_step(state, "resolve_drug")}
        context = dict(state.get("session_context") or {})
        drug_names = state.get("drug_names") or _drug_names_from_context(context)
        if drug_names or context.get("drugId") or _request_can_defer_drug_collection(state):
            return {
                "drug_names": drug_names,
                "graph_steps": record_graph_step(
                    state,
                    "resolve_drug",
                    attributes={"drug_count": len(drug_names)},
                ),
            }
        return _clarification_update(
            state,
            context,
            field="drug_name",
            question="Which drug should I check?",
            step_name="resolve_drug",
        )

    def resolve_multiple_drugs(self, state: DrugAgentState) -> dict[str, Any]:
        drug_names = state.get("drug_names") or []
        return {
            "graph_steps": record_graph_step(
                state,
                "resolve_multiple_drugs",
                attributes={"drug_count": len(drug_names)},
            )
        }

    def resolve_pharmacy(self, state: DrugAgentState) -> dict[str, Any]:
        if state.get("error_code") or state.get("requires_user_input"):
            return {"graph_steps": record_graph_step(state, "resolve_pharmacy")}
        context = dict(state.get("session_context") or {})
        service_type = _resolved_service_type(context)
        if service_type != "U65":
            return {"graph_steps": record_graph_step(state, "resolve_pharmacy", attributes={"status": "not_required"})}

        has_pharmacy = bool(context.get("pharmacyNpi"))
        has_pending_lookup = bool(context.get("pendingPharmacyZipCode") or context.get("pendingPharmacyNames"))
        has_drug_to_resolve = bool((state.get("drug_names") or _drug_names_from_context(context)) and not context.get("drugId"))
        requires_user_pharmacy = _requires_u65_user_pharmacy(state, context)
        default_pharmacy_npi = _u65_default_coverage_pharmacy_npi()
        if not has_pharmacy and not requires_user_pharmacy and default_pharmacy_npi:
            context["pharmacyNpi"] = default_pharmacy_npi
            context["coverageDefaultPharmacyNpi"] = True
            context.pop("pharmacyUserConfirmed", None)
            return {
                "session_context": context,
                "pharmacy_npi": default_pharmacy_npi,
                "graph_steps": record_graph_step(
                    state,
                    "resolve_pharmacy",
                    attributes={"status": "default_for_coverage"},
                ),
            }
        if has_pharmacy or has_pending_lookup or has_drug_to_resolve:
            return {
                "zipcode": context.get("pendingPharmacyZipCode") or context.get("zipCode"),
                "pharmacy_name": context.get("pendingPharmacyName") or context.get("pharmacyName"),
                "pharmacy_npi": context.get("pharmacyNpi"),
                "graph_steps": record_graph_step(
                    state,
                    "resolve_pharmacy",
                    attributes={"status": "defer_to_mcp_loop" if not has_pharmacy else "resolved"},
                ),
            }

        return _clarification_update(
            state,
            context,
            field="zipcode",
            question="What is the 5-digit ZIP code for the pharmacy where you fill your prescriptions?",
            step_name="resolve_pharmacy",
        )

    def call_coverage(self, state: DrugAgentState) -> dict[str, Any]:
        if state.get("error_code") or state.get("requires_user_input") or state.get("answer"):
            return {"graph_steps": record_graph_step(state, "call_coverage")}

        initial_state = dict(state.get("initial_state") or {})
        initial_state["question"] = state.get("current_request") or initial_state.get("question") or ""
        initial_state["session_context"] = dict(state.get("session_context") or {})
        initial_state["memory"] = dict(state.get("memory") or {})
        initial_state["retrieved_context"] = list(state.get("retrieved_context") or [])
        if state.get("trace_id"):
            initial_state["_correlation_id"] = state["trace_id"]

        try:
            final_state = dict(self.inner_workflow.invoke(initial_state))
        except Exception as exc:
            logger.exception("Inner DSPy workflow failed")
            return {
                "error_code": "inner_workflow_failed",
                "error_message": f"{type(exc).__name__}: {exc}",
                "graph_steps": record_graph_step(state, "call_coverage", attributes={"status": "failed"}),
            }

        graph_steps = record_graph_step(
            state,
            "call_coverage",
            attributes={"tool_count": len(final_state.get("tool_results") or [])},
        )
        prior_tool_results = list(state.get("tool_results") or [])
        inner_tool_results = list(final_state.get("tool_results") or [])
        prior_tool_calls = list(state.get("selected_tool_calls") or [])
        inner_tool_calls = list(final_state.get("selected_tool_calls") or [])
        combined_tool_results = prior_tool_results + inner_tool_results
        combined_tool_calls = prior_tool_calls + inner_tool_calls
        final_state["tool_results"] = combined_tool_results
        final_state["selected_tool_calls"] = combined_tool_calls
        final_state["intent"] = state.get("intent") or final_state.get("intent")
        final_state["request_type"] = state.get("request_type") or final_state.get("request_type")
        final_state["service_type"] = state.get("service_type") or _resolved_service_type(final_state.get("session_context") or {})
        if _needs_u65_pricing_zip(final_state):
            question = "What is the 5-digit ZIP code for the pharmacy where you fill your prescriptions?"
            final_state.update(
                {
                    "answer": question,
                    "requires_user_input": True,
                    "clarification_field": "zipcode",
                    "clarification_question": question,
                    "response_options": [],
                    "ui_state": "NEEDS_INPUT",
                    "conversation_step": "NEEDS_INPUT",
                }
            )
        return {
            "final_state": final_state,
            "session_context": dict(final_state.get("session_context") or state.get("session_context") or {}),
            "tool_results": combined_tool_results,
            "selected_tool_calls": combined_tool_calls,
            "response_options": list(final_state.get("response_options") or []),
            "coverage_results": _coverage_results(combined_tool_results),
            "answer": str(final_state.get("answer") or ""),
            "graph_steps": graph_steps,
        }

    def validate_tool_results(self, state: DrugAgentState) -> dict[str, Any]:
        if state.get("error_code") or not state.get("tool_results"):
            return {"graph_steps": record_graph_step(state, "validate_tool_results")}

        context = dict(state.get("session_context") or {})
        invalid = []
        for envelope in state.get("tool_results") or []:
            if not isinstance(envelope, dict) or envelope.get("tool") != "check_drug_coverage":
                continue
            payload = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
            if not coverage_result_matches_context(payload, context):
                invalid.append(envelope)
        if invalid:
            return {
                "error_code": "tool_result_context_mismatch",
                "error_message": "Coverage result did not match the resolved plan or service type.",
                "graph_steps": record_graph_step(
                    state,
                    "validate_tool_results",
                    attributes={"status": "context_mismatch"},
                ),
            }
        return {
            "graph_steps": record_graph_step(state, "validate_tool_results", attributes={"status": "ok"}),
        }

    def handle_error(self, state: DrugAgentState) -> dict[str, Any]:
        code = str(state.get("error_code") or "drug_agent_error")
        message = str(state.get("error_message") or "I could not complete this formulary check.")
        answer = state.get("answer") or (
            message if code == "unsupported_o65_pricing" else "I could not complete this formulary check. Please try again with the drug and plan name."
        )
        return {
            "answer": answer,
            "graph_steps": record_graph_step(state, "handle_error", attributes={"error_code": code}),
        }

    def generate_response(self, state: DrugAgentState) -> dict[str, Any]:
        final_state = dict(state.get("final_state") or {})
        if state.get("error_code") or not final_state:
            final_state = self._state_to_final_state(state)
        else:
            final_state["steps_executed"] = list(state.get("graph_steps") or []) + list(
                final_state.get("steps_executed") or []
            )
            final_state["intent"] = state.get("intent") or final_state.get("intent")
            final_state["request_type"] = state.get("request_type") or final_state.get("request_type")
            final_state["service_type"] = state.get("service_type") or _resolved_service_type(state.get("session_context") or {})
            final_state["coverage_results"] = list(
                state.get("coverage_results") or final_state.get("coverage_results") or []
            )
            final_state.setdefault("error_code", state.get("error_code"))
            final_state.setdefault("requires_user_input", bool(state.get("requires_user_input")))
            final_state.setdefault("clarification_field", state.get("clarification_field"))
            final_state.setdefault("clarification_question", state.get("clarification_question"))

        return {
            "final_state": final_state,
            "graph_steps": record_graph_step(state, "generate_response"),
        }

    def save_checkpoint(self, state: DrugAgentState) -> dict[str, Any]:
        final_state = dict(state.get("final_state") or self._state_to_final_state(state))
        final_state["steps_executed"] = list(state.get("graph_steps") or []) + [
            "save_checkpoint",
        ]
        return {
            "final_state": final_state,
            "graph_steps": record_graph_step(state, "save_checkpoint"),
        }

    def _state_to_final_state(self, state: DrugAgentState) -> dict[str, Any]:
        context = dict(state.get("session_context") or {})
        error_code = state.get("error_code")
        requires_input = bool(state.get("requires_user_input"))
        ui_state = "ERROR" if error_code and error_code != "unsupported_o65_pricing" else "AGENTIC"
        if requires_input:
            ui_state = "SELECTION_REQUIRED" if state.get("response_options") else "NEEDS_INPUT"
        if error_code == "unsupported_o65_pricing":
            ui_state = "UNSUPPORTED"

        answer = str(
            state.get("answer")
            or state.get("clarification_question")
            or "I can help with formulary coverage. Please share the drug name, plan name, and year."
        )
        return {
            "question": state.get("current_request") or "",
            "session_context": context,
            "intent": state.get("intent") or "general",
            "request_type": state.get("request_type") or "new_request",
            "service_type": state.get("service_type") or _resolved_service_type(context),
            "selected_tool_calls": list(state.get("selected_tool_calls") or []),
            "tool_results": list(state.get("tool_results") or []),
            "tool_errors": [str(state.get("error_message"))] if state.get("error_message") and error_code != "unsupported_o65_pricing" else [],
            "answer": answer,
            "suggested_next_steps": "",
            "response_options": list(state.get("response_options") or []),
            "ui_state": ui_state,
            "conversation_step": ui_state,
            "steps_executed": list(state.get("graph_steps") or []),
            "requires_user_input": requires_input,
            "clarification_field": state.get("clarification_field"),
            "clarification_question": state.get("clarification_question"),
            "coverage_results": list(state.get("coverage_results") or []),
            "performance": {},
            "error_code": error_code,
            "error": state.get("error_message") if error_code else None,
        }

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


def _clarification_update(
    state: DrugAgentState,
    context: dict[str, Any],
    *,
    field: str,
    question: str,
    step_name: str,
    tool_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    context["pending_clarification"] = {"field": field, "question": question}
    return {
        "session_context": context,
        "tool_results": tool_results if tool_results is not None else list(state.get("tool_results") or []),
        "requires_user_input": True,
        "clarification_field": field,
        "clarification_question": question,
        "answer": question,
        "graph_steps": record_graph_step(state, step_name, attributes={"needs": field}),
    }


def _classify_intent(message: str) -> str:
    normalized = _normalize(message)
    has_price = any(term in normalized for term in _PRICING_TERMS)
    has_coverage = any(term in normalized for term in _COVERAGE_TERMS)
    if has_price and has_coverage:
        return "coverage_and_pricing"
    if has_price:
        return "pricing"
    if _is_explain_request(normalized):
        return "explain_term"
    if has_coverage and _asks_coverage_status(normalized) and _asks_coverage_detail(normalized):
        return "coverage"
    if any(term in normalized for term in ("prior auth", "prior authorization", "preauth", "authorization required", "need authorization", "needs authorization")) or re.search(r"\bpa\b", normalized):
        return "prior_authorization"
    if any(term in normalized for term in ("step therapy", "step edit")) or re.search(r"\bst\b", normalized):
        return "step_therapy"
    if any(term in normalized for term in ("quantity limit", "quantity limits", "qty limit", "ql")):
        return "quantity_limit"
    if any(term in normalized for term in ("tier", "drug level")):
        return "tier"
    if " plan for " in normalized:
        return "coverage"
    if normalized.startswith(("i meant ", "what about ")):
        return "coverage"
    if has_coverage:
        return "coverage"
    return "coverage" if _looks_like_drug_question(normalized) else "general"


def _classify_request_type(message: str, context: dict[str, Any]) -> str:
    normalized = _normalize(message)
    if context.get("_turnSelectionSourceTool"):
        return "clarification_answer"
    if context.get("pending_clarification") or context.get("pendingClarification"):
        return "clarification_answer"
    if any(term in normalized for term in ("different pharmacy", "another pharmacy", "new pharmacy", "change pharmacy")):
        return "modify_existing_request"
    if any(term in normalized for term in ("also", "too", "and", "another drug")) and (
        context.get("drugId") or context.get("pendingDrugName")
    ):
        return "extend_existing_request"
    if any(term in normalized for term in ("actually", "instead", "correction", "i meant")):
        return "correction"
    return "new_request"


def _effective_turn_intent(classified_intent: str, context: dict[str, Any]) -> str:
    previous_intent = str(context.get("requestIntent") or "")
    if (
        classified_intent == "general"
        and previous_intent in (_DETAIL_INTENTS | _PRICING_INTENTS | {"coverage"})
        and (
            context.get("_turnSelectionSourceTool")
            or context.get("pending_clarification")
            or context.get("pendingClarification")
        )
    ):
        return previous_intent
    return classified_intent


def _extract_clarification_value(field: str, message: str) -> Any:
    normalized = message.strip()
    if field in {"zipcode", "zipCode", "pendingPharmacyZipCode"}:
        match = re.search(r"\b\d{5}\b", normalized)
        return match.group(0) if match else None
    if field in {"plan_name", "planName", "pendingPlanName", "drug_name"}:
        return normalized
    return normalized


def _remember_context_changes(
    changed_fields: dict[str, Any],
    before: dict[str, Any],
    after: dict[str, Any],
) -> None:
    if _string_list(before.get("pendingDrugNames")) != _string_list(after.get("pendingDrugNames")):
        if after.get("pendingDrugNames"):
            changed_fields["drug_names"] = after["pendingDrugNames"]
    if str(before.get("pendingPharmacyZipCode") or before.get("zipCode") or "") != str(
        after.get("pendingPharmacyZipCode") or after.get("zipCode") or ""
    ):
        if after.get("pendingPharmacyZipCode") or after.get("zipCode"):
            changed_fields["zipcode"] = after.get("pendingPharmacyZipCode") or after.get("zipCode")
    if str(before.get("pendingPharmacyName") or before.get("pharmacyName") or "") != str(
        after.get("pendingPharmacyName") or after.get("pharmacyName") or ""
    ):
        if after.get("pendingPharmacyName") or after.get("pharmacyName"):
            changed_fields["pharmacy_name"] = after.get("pendingPharmacyName") or after.get("pharmacyName")


def _drug_names_from_context(context: dict[str, Any]) -> list[str]:
    names = context.get("pendingDrugNames")
    if isinstance(names, list):
        return [str(name) for name in names if str(name).strip()]
    name = str(context.get("pendingDrugName") or "").strip()
    return [name] if name else []


def _coverage_results(tool_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for envelope in tool_results:
        if isinstance(envelope, dict) and envelope.get("tool") == "check_drug_coverage":
            result = envelope.get("result")
            if isinstance(result, dict):
                results.append(result)
    return results


def _request_can_defer_drug_collection(state: DrugAgentState) -> bool:
    intent = str(state.get("intent") or "")
    message = _normalize(str(state.get("current_request") or ""))
    if intent in {"general", "explain_term"} and not any(term in message for term in _PHARMACY_TERMS):
        return True
    return bool(any(term in message for term in _PHARMACY_TERMS) and (state.get("session_context") or {}).get("drugId"))


def _request_can_defer_plan_collection(state: DrugAgentState) -> bool:
    intent = str(state.get("intent") or "")
    message = _normalize(str(state.get("current_request") or ""))
    return intent in {"general", "explain_term"} and not _looks_like_drug_question(message)


def _is_explain_request(normalized: str) -> bool:
    return bool(
        re.search(r"\b(?:what\s+does|what\s+is|explain)\b", normalized)
        and re.search(r"\b(?:mean|prior\s+authorization|prior\s+auth|step\s+therapy|quantity\s+limit|tier|formulary)\b", normalized)
        and not any(term in normalized for term in _PRICING_TERMS)
    )


def _asks_coverage_status(normalized: str) -> bool:
    return bool(
        re.search(r"\b(?:covered|coverage|formulary)\b", normalized)
        or re.search(r"\bon\s+(?:my\s+)?formulary\b", normalized)
    )


def _asks_coverage_detail(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(?:tier|prior\s+auth|prior\s+authorization|preauth|step\s+therapy|quantity\s+limits?|restrictions?)\b",
            normalized,
        )
    )


def _plan_is_resolved(context: dict[str, Any]) -> bool:
    return bool(context.get("planCode") and _resolved_service_type(context) in _SERVICE_TYPES)


def _resolved_service_type(context: dict[str, Any]) -> str:
    service_type = str(context.get("serviceType") or "").upper().strip()
    return service_type if service_type in _SERVICE_TYPES else ""


def _plan_name_changed(plan_name: str, context: dict[str, Any]) -> bool:
    normalized = _normalize(plan_name)
    current_names = [
        str(context.get("planName") or ""),
        str(context.get("pendingPlanName") or ""),
        str(context.get("planDescription") or ""),
    ]
    return not any(_names_match(normalized, _normalize(name)) for name in current_names if name)


def _names_match(left: str, right: str) -> bool:
    return bool(left and right and (left in right or right in left))


def _normalize(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def _looks_like_drug_question(normalized: str) -> bool:
    return bool(re.search(r"\b(?:is|are|check|lookup|look up|find|search)\b", normalized))


def _requires_u65_user_pharmacy(state: DrugAgentState, context: dict[str, Any]) -> bool:
    intent = str(state.get("intent") or context.get("requestIntent") or "")
    if intent in _PRICING_INTENTS:
        return True
    if context.get("pharmacyChangeRequested"):
        return True
    if intent == "coverage" and (
        context.get("pendingPharmacyZipCode") or context.get("pendingPharmacyNames")
    ):
        return True
    return intent not in _DETAIL_INTENTS


def _needs_u65_pricing_zip(final_state: dict[str, Any]) -> bool:
    context = final_state.get("session_context") if isinstance(final_state.get("session_context"), dict) else {}
    intent = str(final_state.get("intent") or context.get("requestIntent") or "")
    if intent not in _PRICING_INTENTS and not context.get("pharmacyChangeRequested"):
        return False
    if _resolved_service_type(context) != "U65":
        return False
    if context.get("pharmacyNpi") or context.get("comparedPharmacyNpis"):
        return False
    if context.get("pendingPharmacyZipCode"):
        return False
    if final_state.get("requires_user_input") and final_state.get("clarification_field") == "drug_id":
        return False
    response_options = final_state.get("response_options")
    if isinstance(response_options, list) and response_options and str(final_state.get("ui_state") or "").upper() == "SELECTION_REQUIRED":
        return False
    return bool(context.get("drugId") or context.get("comparedDrugIds"))


def _u65_default_coverage_pharmacy_npi() -> str:
    return str(get_settings().u65_fallback_pharmacy_npi or "").strip()


def _int_or_default(value: Any) -> int:
    parsed = _int_or_none(value)
    if parsed is not None:
        return parsed
    default_year = get_settings().default_year
    parsed_default = _int_or_none(default_year)
    return parsed_default or date.today().year


def _int_or_none(value: Any) -> int | None:
    try:
        if value in (None, ""):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]
