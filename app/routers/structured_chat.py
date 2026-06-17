"""Structured chat endpoint for parent orchestrators and API clients."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from app.agent.orchestrator import AgentOrchestrator, AgentTurnRequest
from app.routers import chat as chat_runtime
from app.schemas import ChatRequest, ChatResponse, ToolCallRecord

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Chat"])


@router.post("/chat", response_model=ChatResponse, summary="Run a structured formulary agent turn")
def structured_chat(request: ChatRequest) -> ChatResponse:
    try:
        session_ctx = request.session_context.model_dump(exclude_none=True)
        session_ctx.update(session_ctx.pop("extra", {}))
        state = _blank_state(request.question, session_ctx)
        final_state = AgentOrchestrator(workflow=chat_runtime.compiled_workflow).handle_turn(
            AgentTurnRequest(
                message=request.question,
                initial_state=state,
                session_id=session_ctx.get("_session_id"),
            )
        ).final_state
    except Exception as exc:
        logger.error("Structured chat error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Agent workflow error: {exc}") from exc

    raw_steps = final_state.get("suggested_next_steps", "")
    next_steps = [s.strip() for s in raw_steps.split(",") if s.strip()] if raw_steps else []
    return ChatResponse(
        question=request.question,
        intent=final_state.get("intent", ""),
        intent_reasoning=final_state.get("intent_reasoning", ""),
        tools_called=[
            ToolCallRecord(
                tool=r.get("tool", ""),
                args=r.get("args", {}),
                result=r.get("result", {}),
                success=r.get("success", False),
                error=r.get("error"),
            )
            for r in final_state.get("tool_results", [])
        ],
        answer=final_state.get("answer", ""),
        suggested_next_steps=next_steps,
        updated_session_context=final_state.get("session_context", {}),
        steps_executed=final_state.get("steps_executed", []),
        errors=final_state.get("tool_errors", []),
    )


def _blank_state(question: str, session_context: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [],
        "question": question,
        "session_context": session_context,
        "conversation_step": chat_runtime.STEP_START,
        "pending_pharmacy_list": [],
        "pending_drug_list": [],
        "pending_plan_list": [],
        "generic_equivalent_drug_id": None,
        "generic_equivalent_drug_name": None,
        "brand_equivalent_drug_id": None,
        "brand_equivalent_drug_name": None,
        "original_drug_is_branded": False,
        "alternative_already_checked": False,
        "is_multi_drug_session": False,
        "pending_multi_drug_entries": [],
        "intent": "",
        "intent_reasoning": "",
        "selected_tool_calls": [],
        "tool_results": [],
        "tool_errors": [],
        "answer": "",
        "suggested_next_steps": "",
        "response_options": [],
        "steps_executed": [],
        "error": None,
    }

