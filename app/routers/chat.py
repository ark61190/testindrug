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
import traceback
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from app.agent.orchestrator import AgentOrchestrator, AgentTurnRequest
from app.graph.workflow import (
    compiled_workflow,
    STEP_START, STEP_PHARMACY_SEARCH, STEP_PHARMACY_PENDING,
    STEP_DRUG_SELECTED, STEP_DRUG_PENDING, STEP_PLAN_PENDING,
    STEP_COVERAGE_SHOWN, STEP_AWAITING_GENERIC,
    PLAN_TYPE_OPTIONS,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Chat"])

BASE = "/prime-drug-rest-api/druglookup/chat"

# ── All keys persisted in the server-side session store ──────────────────────
_SESSION_KEYS = (
    "serviceType", "drugId", "drugName", "planCode", "planDescription",
    "year", "pharmacyNpi",
)
_EXTRA_STATE_KEYS = (
    "conversation_step",
    "pending_pharmacy_list", "pending_drug_list", "pending_plan_list",
    "generic_equivalent_drug_id", "generic_equivalent_drug_name",
    "brand_equivalent_drug_id",   "brand_equivalent_drug_name",
    "original_drug_is_branded",   "alternative_already_checked",
    # Multi-drug session tracking
    "is_multi_drug_session",      "pending_multi_drug_entries",
)
# Partial pharmacy extraction fields — persisted across turns so the user can
# answer "ZIP?" and "radius?" in separate messages without losing context.
_PHARMACY_PARTIAL_KEYS = (
    "_pending_zipcode",
    "_pending_radius",
)

# Plan hint extracted from the user's initial message — persisted so it survives
# across turns (e.g. user states plan in message 1, selects drug in message 2).
_PLAN_HINT_KEY = "_plan_hint"

# ── In-memory session store  {session_id: full_session_dict} ─────────────────
_sessions: dict[str, dict[str, Any]] = {}

# ── Conversation history store {session_id: [{role, content}]} ───────────────
_history: dict[str, list[dict[str, str]]] = {}

# ── Map internal step → UI step name (used by step-progress bar) ─────────────
_STEP_TO_UI = {
    STEP_START:            "PLAN_TYPE_SELECTION",
    STEP_PHARMACY_SEARCH:  "PHARMACY_SELECTED",
    STEP_PHARMACY_PENDING: "PHARMACY_SELECTED",
    STEP_DRUG_SELECTED:    "DRUG_SELECTED",
    STEP_DRUG_PENDING:     "DRUG_SELECTED",
    STEP_PLAN_PENDING:     "PLAN_SELECTED",
    STEP_COVERAGE_SHOWN:   "COVERAGE_SHOWN",
    STEP_AWAITING_GENERIC: "COVERAGE_SHOWN",
}


# ── Pydantic models ───────────────────────────────────────────────────────────

class SimpleRequest(BaseModel):
    message: str
    # UI echoes back session_context from the last response so server state
    # can be restored after a restart without losing conversation context.
    session_context: dict[str, Any] = {}


class SimpleResponse(BaseModel):
    reply: str
    options: list[dict[str, str]]
    step: str
    session_id: str
    session_context: dict[str, Any] = {}
    tools_called: list[dict[str, Any]] = []
    errors: list[str] = []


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
        for k in _SESSION_KEYS:
            if seed_ctx.get(k):
                session[k] = seed_ctx[k]
        # Restore extra workflow state if present
        for k in _EXTRA_STATE_KEYS:
            if k in seed_ctx:
                session[k] = seed_ctx[k]
        # Restore plan hint if present
        if seed_ctx.get(_PLAN_HINT_KEY):
            session[_PLAN_HINT_KEY] = seed_ctx[_PLAN_HINT_KEY]

    _sessions[new_id] = session
    _history.setdefault(new_id, [])
    return new_id, session


def _persist_state(session: dict[str, Any], final_state: dict[str, Any]) -> None:
    """Write all tracked fields from final_state back into the session store."""
    ctx = final_state.get("session_context", {})
    for k in _SESSION_KEYS:
        if ctx.get(k):
            session[k] = ctx[k]
    for k in _EXTRA_STATE_KEYS:
        if k in final_state and final_state[k] is not None:
            session[k] = final_state[k]
    # Persist partial pharmacy extraction so the next turn can restore them
    for k in _PHARMACY_PARTIAL_KEYS:
        if ctx.get(k):
            session[k] = ctx[k]
        else:
            # Clear from session once the tool fires (ctx.pop removed them)
            session.pop(k, None)
    # Persist plan hint so it survives multi-turn flows (e.g. user states plan
    # in message 1 then selects a drug from the list in message 2)
    if ctx.get(_PLAN_HINT_KEY):
        session[_PLAN_HINT_KEY] = ctx[_PLAN_HINT_KEY]
    else:
        session.pop(_PLAN_HINT_KEY, None)
    # Always persist conversation_step
    if final_state.get("conversation_step"):
        session["conversation_step"] = final_state["conversation_step"]

def _build_initial_state(message: str, session: dict[str, Any]) -> dict[str, Any]:
    """Construct the full initial AgentState dict from the server-side session."""
    ctx: dict[str, Any] = {k: session[k] for k in _SESSION_KEYS if k in session}
    # Carry partial pharmacy extraction into session_context so workflow can merge them
    for k in _PHARMACY_PARTIAL_KEYS:
        if k in session:
            ctx[k] = session[k]
    # Carry plan hint so normalize_results can auto-select the plan on any turn
    if _PLAN_HINT_KEY in session:
        ctx[_PLAN_HINT_KEY] = session[_PLAN_HINT_KEY]
    return {
        "messages":                    [],
        "question":                    message,
        "session_context":             ctx,
        "conversation_step":           session.get("conversation_step", STEP_START),
        "pending_pharmacy_list":        session.get("pending_pharmacy_list", []),
        "pending_drug_list":            session.get("pending_drug_list", []),
        "pending_plan_list":            session.get("pending_plan_list", []),
        "generic_equivalent_drug_id":   session.get("generic_equivalent_drug_id"),
        "generic_equivalent_drug_name": session.get("generic_equivalent_drug_name"),
        "brand_equivalent_drug_id":     session.get("brand_equivalent_drug_id"),
        "brand_equivalent_drug_name":   session.get("brand_equivalent_drug_name"),
        "original_drug_is_branded":     session.get("original_drug_is_branded", False),
        "alternative_already_checked":  session.get("alternative_already_checked", False),
        "is_multi_drug_session":        session.get("is_multi_drug_session", False),
        "pending_multi_drug_entries":   session.get("pending_multi_drug_entries", []),
        "intent":                      "",
        "intent_reasoning":            "",
        "selected_tool_calls":         [],
        "tool_results":                [],
        "tool_errors":                 [],
        "answer":                      "",
        "suggested_next_steps":        "",
        "response_options":            [],
        "steps_executed":              [],
        "error":                       None,
    }


def _ui_step(final_state: dict[str, Any]) -> str:
    step = final_state.get("conversation_step", STEP_START)
    return _STEP_TO_UI.get(step, "PLAN_TYPE_SELECTION")

def _session_ctx_for_client(session: dict[str, Any]) -> dict[str, Any]:
    """Return a flat dict the client should echo back on the next request."""
    out: dict[str, Any] = {}
    for k in _SESSION_KEYS:
        if k in session:
            out[k] = session[k]
    for k in _EXTRA_STATE_KEYS:
        if k in session:
            out[k] = session[k]
    # Include partial pharmacy keys so they survive client-echoed restores too
    for k in _PHARMACY_PARTIAL_KEYS:
        if k in session:
            out[k] = session[k]
    # Include plan hint so it survives client-echoed restores
    if _PLAN_HINT_KEY in session:
        out[_PLAN_HINT_KEY] = session[_PLAN_HINT_KEY]
    return out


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
    _history[session_id].append({"role": "assistant", "content": reply})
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
    _history.setdefault(session_id, [])
    _history[session_id].append({"role": "user", "content": body.message})

    try:
        initial_state = _build_initial_state(body.message, session)
        final_state = AgentOrchestrator(workflow=compiled_workflow).handle_turn(
            AgentTurnRequest(
                message=body.message,
                initial_state=initial_state,
                session_id=session_id,
            )
        ).final_state
    except Exception as exc:
        logger.error("Workflow error: %s\n%s", exc, traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")

    # Persist updated state into server-side session
    _persist_state(session, final_state)
    _sessions[session_id] = session

    reply = final_state.get("answer") or "(No response)"
    _history[session_id].append({"role": "assistant", "content": reply})

    options       = final_state.get("response_options") or []
    tool_results  = final_state.get("tool_results", [])
    tools_summary = [
        {"tool": r.get("tool"), "success": r.get("success"), "error": r.get("error")}
        for r in tool_results
    ]

    return SimpleResponse(
        reply=reply,
        options=options,
        step=_ui_step(final_state),
        session_id=session_id,
        session_context=_session_ctx_for_client(session),
        tools_called=tools_summary,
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
