"""Single callable entrypoint for the main orchestrator."""

from __future__ import annotations

from typing import Any

from app.drug_agent.api.models import DrugAgentRequest, DrugAgentResponse
from app.drug_agent.api.session_context_store import (
    load_session_context,
    save_session_context,
)
from app.drug_agent.graph.builder import DrugCoverageGraphWorkflow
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
    session_context: dict[str, Any] | None = None,
    mcp_server_url: str | None = None,
) -> DrugAgentResponse:
    request = DrugAgentRequest(
        session_id=session_id,
        user_id=user_id,
        user_message=user_message,
        plan_name=plan_name,
        benefit_year=benefit_year,
        session_context=session_context or {},
        mcp_server_url=mcp_server_url,
    )
    context = load_session_context(request.session_id)
    context.update(dict(request.session_context))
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
    requires_input = bool(final_state.get("requires_user_input"))
    if error_code == "unsupported_o65_pricing":
        status = "unsupported"
    elif error_code:
        status = "error"
    elif requires_input:
        status = "needs_input"
    else:
        status = "ok"

    return DrugAgentResponse(
        status=status,
        answer=str(final_state.get("answer") or ""),
        request_type=str(final_state.get("request_type") or "new_request"),
        intent=final_state.get("intent"),
        service_type=final_state.get("service_type")
        or (final_state.get("session_context") or {}).get("serviceType"),
        requires_user_input=requires_input,
        clarification_field=final_state.get("clarification_field"),
        clarification_question=final_state.get("clarification_question"),
        results=list(final_state.get("coverage_results") or []),
        error_code=error_code,
        trace_id=str(final_state.get("_trace_id") or trace_id),
    )
