"""
Chat endpoints — mirrors ChatOrchestratorController API shape exactly.

  GET    /prime-drug-rest-api/druglookup/chat/start  → greeting + U65/O65 buttons
  POST   /prime-drug-rest-api/druglookup/chat        → {message, session_context}
                                                     → {reply, options, step, session_context}
  GET    /prime-drug-rest-api/druglookup/chat/history → full conversation history
  DELETE /prime-drug-rest-api/druglookup/chat/reset  → wipes server-side session

Server-side session keyed by X-Session-Id header.
Client echoes session_context on every POST so state survives server restarts.
"""

import logging
import uuid
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from app.agent.orchestrator import AgentOrchestrator, AgentTurnRequest

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Chat"])

BASE = "/prime-drug-rest-api/druglookup/chat"
AGENTIC_UI_STATE = "AGENTIC"
PLAN_TYPE_OPTIONS = [
    {"label": "Individual / Under-65 (U65)", "value": "U65"},
    {"label": "Medicare / Over-65 (O65)", "value": "O65"},
]

# ── In-memory session store  {session_id: full_session_dict} ─────────────────
_sessions: dict[str, dict[str, Any]] = {}

# ── Conversation history store {session_id: [{role, content}]} ───────────────
_history: dict[str, list[dict[str, str]]] = {}

# ── Pydantic models ───────────────────────────────────────────────────────────

class SimpleRequest(BaseModel):
    message: str
    # UI echoes back session_context from the last response so server state
    # can be restored after a restart without losing conversation context.
    session_context: dict[str, Any] = Field(default_factory=dict)


class SimpleResponse(BaseModel):
    reply: str
    options: list[dict[str, Any]]
    step: str
    session_id: str
    session_context: dict[str, Any] = Field(default_factory=dict)
    tools_called: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


# ── Session helpers ───────────────────────────────────────────────────────────

def _get_or_create_session(
    session_id: str | None,
    seed_ctx: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return (session_id, session_dict). Creates/seeds if unknown."""
    if session_id and session_id in _sessions:
        return session_id, _sessions[session_id]

    new_id: str = session_id or str(uuid.uuid4())
    session: dict[str, Any] = {}

    if seed_ctx:
        # Restore context fields the client echoed back
        for key, value in seed_ctx.items():
            if value not in (None, ""):
                session[key] = value

    _sessions[new_id] = session
    _history.setdefault(new_id, [])
    return new_id, session


def _persist_state(session: dict[str, Any], final_state: dict[str, Any]) -> None:
    """Write all tracked fields from final_state back into the session store."""
    ctx = final_state.get("session_context", {})
    if isinstance(ctx, dict):
        for key, value in ctx.items():
            if value not in (None, ""):
                session[key] = value
    response_options = final_state.get("response_options")
    if isinstance(response_options, list) and response_options:
        session["lastResponseOptions"] = response_options
    elif final_state.get("ui_state") != "SELECTION_REQUIRED":
        session.pop("lastResponseOptions", None)
    selected_calls = final_state.get("selected_tool_calls")
    if isinstance(selected_calls, list) and selected_calls:
        session["lastToolNames"] = [
            call.get("tool")
            for call in selected_calls
            if isinstance(call, dict) and call.get("tool")
        ][-8:]
    if final_state.get("ui_state"):
        session["ui_state"] = final_state["ui_state"]


def _build_initial_state(message: str, session: dict[str, Any]) -> dict[str, Any]:
    """Construct the initial agentic state from the server-side session."""
    ctx: dict[str, Any] = {key: value for key, value in session.items() if key != "ui_state"}
    return {
        "messages": [],
        "question": message,
        "session_context": ctx,
        "ui_state": session.get("ui_state", AGENTIC_UI_STATE),
        "selected_tool_calls": [],
        "tool_results": [],
        "tool_errors": [],
        "answer": "",
        "suggested_next_steps": "",
        "response_options": [],
        "steps_executed": [],
        "error": None,
    }


def _ui_step(final_state: dict[str, Any]) -> str:
    return str(
        final_state.get("ui_state")
        or final_state.get("conversation_step")
        or AGENTIC_UI_STATE
    )


def _session_ctx_for_client(session: dict[str, Any]) -> dict[str, Any]:
    """Return a flat dict the client should echo back on the next request."""
    return dict(session)


def _append_history(session_id: str, role: str, content: str) -> None:
    _history.setdefault(session_id, []).append({"role": role, "content": content})


def _run_agent_turn(message: str, session_id: str, session: dict[str, Any]) -> dict[str, Any]:
    initial_state = _build_initial_state(message, session)
    return AgentOrchestrator().handle_turn(
        AgentTurnRequest(
            message=message,
            initial_state=initial_state,
            session_id=session_id,
        )
    ).final_state


def _tool_summary(final_state: dict[str, Any]) -> list[dict[str, Any]]:
    tool_results = final_state.get("tool_results", [])
    if not isinstance(tool_results, list):
        return []
    return [
        {"tool": result.get("tool"), "success": result.get("success"), "error": result.get("error")}
        for result in tool_results
        if isinstance(result, dict)
    ]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get(BASE + "/start", summary="Start or resume a conversation")
def chat_start(x_session_id: str | None = Header(None)) -> SimpleResponse:
    """Return greeting and U65/O65 buttons. Always creates a fresh session."""
    session_id, _session = _get_or_create_session(None)  # always fresh on /start
    _history[session_id] = []
    reply = (
        "👋 Welcome! I can help you look up drug coverage.\n\n"
        "First, **what type of plan do you have?**"
    )
    _append_history(session_id, "assistant", reply)
    return SimpleResponse(
        reply=reply,
        options=PLAN_TYPE_OPTIONS,
        step="PLAN_TYPE_SELECTION",
        session_id=session_id,
        session_context={},
    )


@router.post(BASE, summary="Send a message to the formulary AI agent")
def chat(body: SimpleRequest, x_session_id: str | None = Header(None)) -> SimpleResponse:
    session_id, session = _get_or_create_session(x_session_id, seed_ctx=body.session_context)
    _append_history(session_id, "user", body.message)

    try:
        final_state = _run_agent_turn(body.message, session_id, session)
    except Exception as exc:
        logger.exception("Workflow error")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")

    # Persist updated state into server-side session
    _persist_state(session, final_state)
    _sessions[session_id] = session

    reply = final_state.get("answer") or "(No response)"
    _append_history(session_id, "assistant", reply)

    return SimpleResponse(
        reply=reply,
        options=final_state.get("response_options") or [],
        step=_ui_step(final_state),
        session_id=session_id,
        session_context=_session_ctx_for_client(session),
        tools_called=_tool_summary(final_state),
        errors=final_state.get("tool_errors", []),
    )


@router.get(BASE + "/history", summary="Full conversation history for current session")
def chat_history(x_session_id: str | None = Header(None)):
    hist = _history.get(x_session_id or "", [])
    return {"history": hist, "session_id": x_session_id}


@router.delete(BASE + "/reset", summary="Reset the session")
def chat_reset(x_session_id: str | None = Header(None)):
    if x_session_id:
        _sessions.pop(x_session_id, None)
        _history.pop(x_session_id, None)
    return {"status": "reset"}
