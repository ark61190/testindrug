"""Single callable entrypoint for the main orchestrator."""

from __future__ import annotations

from typing import Any

from app.drug_agent.api.models import DrugAgentRequest, DrugAgentResponse
from app.drug_agent.api.session_context_store import (
    load_session_context,
    save_session_context,
)
from app.drug_agent.graph.builder import DrugCoverageGraphWorkflow
from app.drug_agent.policies.response import answer_for_final_state, public_coverage_results
from app.mcp_client import MCPClient
from app.tools.registry import ToolRegistry

_DRUG_COVERAGE_WORKFLOW: DrugCoverageGraphWorkflow | None = None


def get_drug_coverage_graph_workflow(
    *,
    mcp_server_url: str | None = None,
) -> DrugCoverageGraphWorkflow:
    if mcp_server_url:
        client = MCPClient(base_url=mcp_server_url, use_kong=False)
        registry = ToolRegistry.from_client(client)
        return DrugCoverageGraphWorkflow(registry=registry)

    global _DRUG_COVERAGE_WORKFLOW
    if _DRUG_COVERAGE_WORKFLOW is None:
        _DRUG_COVERAGE_WORKFLOW = DrugCoverageGraphWorkflow()
    return _DRUG_COVERAGE_WORKFLOW


async def handle_drug_coverage_request(
    *,
    session_id: str,
    user_id: str | None = None,
    user_message: str,
    plan_name: str | None = None,
    benefit_year: int | None = None,
    mcp_server_url: str | None = None,
) -> DrugAgentResponse:
    request = DrugAgentRequest(
        session_id=session_id,
        user_id=user_id,
        user_message=user_message,
        plan_name=plan_name,
        benefit_year=benefit_year,
        mcp_server_url=mcp_server_url,
    )
    context = load_session_context(request.session_id)
    context["_session_id"] = request.session_id
    if request.user_id:
        context["_user_id"] = request.user_id
    if request.plan_name:
        context["planName"] = request.plan_name
        context["pendingPlanName"] = request.plan_name
    if request.benefit_year:
        context["year"] = str(request.benefit_year)

    final_state = get_drug_coverage_graph_workflow(
        mcp_server_url=request.mcp_server_url,
    ).invoke(
        {
            "session_id": request.session_id,
            "user_id": request.user_id,
            "question": request.user_message,
            "plan_name": request.plan_name,
            "benefit_year": request.benefit_year,
            "session_context": context,
            "messages": context.get("messages") if isinstance(context.get("messages"), list) else [],
        }
    )
    final_context = dict(final_state.get("session_context") or context)
    final_context["_session_id"] = request.session_id
    if request.user_id:
        final_context["_user_id"] = request.user_id
    save_session_context(request.session_id, final_context)
    final_state["session_context"] = final_context
    return response_from_final_state(final_state, trace_id=request.session_id)


def response_from_final_state(final_state: dict[str, Any], *, trace_id: str) -> DrugAgentResponse:
    error_code = final_state.get("error_code")
    response_options = final_state.get("response_options")
    requires_input = bool(final_state.get("requires_user_input") or _has_selection_options(final_state))
    if error_code == "unsupported_o65_pricing":
        status = "unsupported"
    elif error_code:
        status = "error"
    elif requires_input:
        status = "needs_input"
    else:
        status = "ok"
    if requires_input:
        clarification_field = (
            final_state.get("clarification_field")
            or _clarification_field_from_options(response_options)
        )
        clarification_question = (
            final_state.get("clarification_question")
            or _clarification_question_for_field(clarification_field)
        )
    else:
        clarification_field = final_state.get("clarification_field")
        clarification_question = final_state.get("clarification_question")

    return DrugAgentResponse(
        status=status,
        answer=_answer_with_clarification(final_state, clarification_question),
        request_type=str(final_state.get("request_type") or "new_request"),
        intent=final_state.get("intent"),
        service_type=final_state.get("service_type")
        or (final_state.get("session_context") or {}).get("serviceType"),
        requires_user_input=requires_input,
        clarification_field=clarification_field,
        clarification_question=clarification_question,
        results=public_coverage_results(final_state),
        error_code=error_code,
        trace_id=str(final_state.get("_trace_id") or trace_id),
    )


def _has_selection_options(final_state: dict[str, Any]) -> bool:
    options = final_state.get("response_options")
    return (
        isinstance(options, list)
        and bool(options)
        and str(final_state.get("ui_state") or "").upper() == "SELECTION_REQUIRED"
    )


def _clarification_field_from_options(options: Any) -> str | None:
    if not isinstance(options, list):
        return None
    source_tools = {
        str(option.get("sourceTool") or "")
        for option in options
        if isinstance(option, dict)
    }
    if "search_drugs" in source_tools:
        return "drug_id"
    if "find_pharmacy" in source_tools:
        return "pharmacy_npi"
    if "get_plans" in source_tools:
        return "plan_code"
    return None


def _clarification_question_for_field(field: str | None) -> str | None:
    if field == "drug_id":
        return "Which exact drug strength or form should I use?"
    if field == "pharmacy_npi":
        return "Which pharmacy should I use?"
    if field == "plan_code":
        return "Which plan should I use?"
    return None


def _answer_with_clarification(
    final_state: dict[str, Any],
    clarification_question: str | None,
) -> str:
    answer = answer_for_final_state(final_state)
    if clarification_question and clarification_question not in answer:
        return f"{answer}\n{clarification_question}" if answer else clarification_question
    return answer or clarification_question or ""
