"""Structured chat endpoint for parent orchestrators and API clients."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from app.agent.orchestrator import AgentOrchestrator, AgentTurnRequest
from app.framework.session_state import build_initial_state
from app.schemas import ChatRequest, ChatResponse, ToolCallRecord

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Chat"])


@router.post("/chat", response_model=ChatResponse, summary="Run a structured formulary agent turn")
def structured_chat(request: ChatRequest) -> ChatResponse:
    try:
        session_ctx = request.session_context.model_dump(exclude_none=True)
        session_ctx.update(session_ctx.pop("extra", {}))
        state = build_initial_state(request.question, session_ctx)
        final_state = AgentOrchestrator().handle_turn(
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
