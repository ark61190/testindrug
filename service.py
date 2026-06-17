"""
service.py — Prime Drug Formulary AI Agent

Top-level FastAPI + LangGraph application.

Architecture mirrors the provider-finder reference implementation:
  - LangGraph StateGraph with LangChain messages (add_messages reducer)
  - DSPy modules for intent classification, tool routing, and answer composition
  - AWS Bedrock (ChatBedrockConverse) as the LLM backend
  - ToolRegistry wraps the Java MCP server tools
  - POST /chat   → full agent turn
  - GET  /health → liveness check

Run with:
    python run.py
or directly:
    uvicorn service:app --reload --port 8000
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.bedrock_client import check_bedrock_health
from app.config import get_settings
from app.dspy_bedrock import configure_dspy
from app.tools.registry import ToolRegistry
from app.graph.workflow import compiled_workflow, STEP_START, _t

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CORS origins
# ---------------------------------------------------------------------------

origins = [
    "http://bc1b20460p-001:8080",  # production chat UI host
]

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class SessionContext(BaseModel):
    """Caller-supplied session state — grows with each turn."""

    serviceType: str | None = None
    drugId: str | None = None
    drugName: str | None = None
    planCode: str | None = None
    planDescription: str | None = None
    year: str | None = None
    pharmacyNpi: str | None = None
    extra: dict[str, Any] = {}


class ChatRequest(BaseModel):
    question: str
    session_context: SessionContext = SessionContext()


class ChatMessage(BaseModel):
    """Simplified request body used by the chat UI: {message: '...'}"""
    message: str


class ChatResponse(BaseModel):
    question: str
    intent: str
    intent_reasoning: str
    tools_called: list[dict[str, Any]]
    answer: str
    suggested_next_steps: list[str]
    updated_session_context: dict[str, Any]
    steps_executed: list[str]
    errors: list[str]


# ---------------------------------------------------------------------------
# FastAPI lifespan — DSPy + tool registry setup on startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Configure DSPy and bootstrap the tool registry from the live MCP server.

    Tools are discovered dynamically from:
      Direct : http://bclrsalappd1003:8080/prime-drug-rest-api/mcp/tools/list
      Kong   : https://apidev.bcbsal.org/prime-drug/mcp/tools/list  (USE_KONG=true)

    No hand-coded tool wrappers needed — any tool exposed by the MCP server
    is automatically available to the LLM and DSPy pipeline.
    """
    logger.info("Starting up Prime Drug Formulary AI Agent")
    configure_dspy()
    registry = ToolRegistry()
    registry.bootstrap()   # discovers all tools from MCP server /tools/list
    logger.info("MCP tools available: %s", registry.names())
    yield
    logger.info("Shutting down Prime Drug Formulary AI Agent")


app = FastAPI(
    title="Prime Drug Formulary AI Agent",
    description=(
        "LangChain + DSPy + AWS Bedrock agent for BCBS Alabama "
        "drug formulary lookups. Wraps the existing Java MCP server tool suite."
    ),
    version="3.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",  # all localhost ports
    allow_credentials=False,   # must be False when using wildcard/regex origins
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Session-Id", "Authorization"],
    expose_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["Health"], summary="Liveness check")
def health():
    settings = get_settings()
    bedrock_status = check_bedrock_health()
    return {
        "status": "UP",
        "service": "Prime Drug Formulary AI Agent",
        "version": "2.0.0",
        "bedrock": bedrock_status,
        "mcp_base_url": settings.mcp_base_url,
    }


@app.get("/tools/list", tags=["Tools"], summary="List all available tools")
def list_tools():
    registry = ToolRegistry()
    defs = registry.list_definitions()
    return {"tools": defs, "total": len(defs)}


@app.post("/tools/call", tags=["Tools"], summary="Invoke a tool directly")
def call_tool(body: dict[str, Any]):
    registry = ToolRegistry()
    name = body.get("name", "")
    arguments = body.get("arguments", {})
    try:
        result = registry.execute(name, arguments)
        return {"tool": name, "success": True, "result": result}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        logger.error("Tool execution error: %s", exc)
        return {"tool": name, "success": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# In-memory session store
#
# Each session stores the full pipeline state snapshot so that
# conversation_step, pending lists, and session_context all survive across
# HTTP turns.  LangChain BaseMessage objects are excluded (non-serialisable)
# and rebuilt fresh each turn from `messages: []`.
# ---------------------------------------------------------------------------
_sessions: dict[str, dict[str, Any]] = {}

# Fields from AgentState that must be carried across turns so the
# deterministic state machine can resume in the correct step.
_PERSISTENT_STATE_KEYS = (
    "session_context",
    "conversation_step",
    "pending_pharmacy_list",
    "pending_drug_list",
    "pending_plan_list",
    "generic_equivalent_drug_id",
    "generic_equivalent_drug_name",
    "brand_equivalent_drug_id",
    "brand_equivalent_drug_name",
    "original_drug_is_branded",
    "alternative_already_checked",
    "is_multi_drug_session",
    "pending_multi_drug_entries",
)


def _blank_graph_state(question: str = "") -> dict[str, Any]:
    """Return a fully-initialised AgentState dict for a brand-new turn."""
    return {
        "messages":                   [],
        "question":                   question,
        "session_context":            {},
        "conversation_step":          STEP_START,
        "pending_pharmacy_list":      [],
        "pending_drug_list":          [],
        "pending_plan_list":          [],
        "generic_equivalent_drug_id":   None,
        "generic_equivalent_drug_name": None,
        "brand_equivalent_drug_id":     None,
        "brand_equivalent_drug_name":   None,
        "original_drug_is_branded":     False,
        "alternative_already_checked":  False,
        "is_multi_drug_session":        False,
        "pending_multi_drug_entries":   [],
        "intent":                     "",
        "intent_reasoning":           "",
        "selected_tool_calls":        [],
        "tool_results":               [],
        "tool_errors":                [],
        "answer":                     "",
        "suggested_next_steps":       "",
        "response_options":           [],
        "steps_executed":             [],
        "error":                      None,
    }


@app.get(
    "/prime-drug-rest-api/druglookup/chat/start",
    tags=["Chat"],
    summary="Start a new chat session (used by chat UI)",
)
def chat_start():
    """Create a new session and return a greeting + initial options."""
    session_id = str(uuid.uuid4())
    _sessions[session_id] = _blank_graph_state()
    return {
        "session_id": session_id,
        "session_context": {"_session_id": session_id},
        "reply": _t("welcome"),
        "step": STEP_START,
        "options": [
            {"label": "Individual / Under-65 (U65)", "value": "U65"},
            {"label": "Medicare / Over-65 (O65)", "value": "O65"},
        ],
    }


@app.delete(
    "/prime-drug-rest-api/druglookup/chat/reset",
    tags=["Chat"],
    summary="Reset / end a chat session (used by chat UI)",
)
def chat_reset(x_session_id: str | None = Header(None)):
    """Clear session data."""
    if x_session_id and x_session_id in _sessions:
        del _sessions[x_session_id]
    return {"status": "ok"}


@app.post(
    "/prime-drug-rest-api/druglookup/chat",
    tags=["Chat"],
    summary="Send a chat message (used by chat UI)",
)
def chat_ui(body: ChatMessage, x_session_id: str | None = Header(None)):
    """
    Chat UI endpoint — uses the deterministic LangGraph state machine
    (app/graph/workflow.py) so conversation_step drives every routing
    decision.  No LLM selects the plan type or which tool to call.

    Session state (conversation_step, pending lists, session_context …)
    is persisted in _sessions across HTTP turns so the graph always
    resumes from the correct step.
    """
    # ── Restore persisted state from the previous turn ────────────────────
    saved = _sessions.get(x_session_id or "", {})
    graph_state = _blank_graph_state(question=body.message)

    # Overlay every persistent field that was saved last turn
    for key in _PERSISTENT_STATE_KEYS:
        if key in saved:
            graph_state[key] = saved[key]

    graph_state["question"] = body.message   # always set fresh question

    logger.info(
        "******** USER QUERY: %r  step=%s  serviceType=%s",
        body.message,
        graph_state["conversation_step"],
        graph_state["session_context"].get("serviceType", "<none>"),
    )

    # ── Run the deterministic workflow ────────────────────────────────────
    try:
        final_state: dict[str, Any] = compiled_workflow.invoke(graph_state)
    except Exception as exc:
        logger.error("Workflow error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Agent workflow error: {exc}")

    # ── Persist the updated state for the next turn ───────────────────────
    new_saved: dict[str, Any] = {}
    for key in _PERSISTENT_STATE_KEYS:
        new_saved[key] = final_state.get(key)

    if x_session_id:
        new_saved.setdefault("session_context", {})["_session_id"] = x_session_id
        _sessions[x_session_id] = new_saved

    updated_ctx = dict(final_state.get("session_context", {}))

    # ── Build tools_called list for the UI ───────────────────────────────
    tools_called = [
        {
            "tool":    r.get("tool", ""),
            "args":    r.get("args", {}),
            "result":  r.get("result", {}),
            "success": r.get("success", False),
            "error":   r.get("error"),
        }
        for r in final_state.get("tool_results", [])
    ]

    return {
        "reply":         final_state.get("answer", ""),
        "step":          final_state.get("conversation_step", STEP_START),
        "session_context": updated_ctx,
        "tools_called":  tools_called,
        "options":       final_state.get("response_options", []),
        "errors":        final_state.get("tool_errors", []),
    }


@app.post(
    "/prime-drug-rest-api/druglookup/chat/structured",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Ask the formulary AI agent (structured request)",
)
def chat_structured(request: ChatRequest, authorization: str | None = Header(None)):
    """Full structured endpoint — accepts ChatRequest, returns ChatResponse."""
    try:
        session_ctx = request.session_context.model_dump(exclude_none=True)
        session_ctx.update(session_ctx.pop("extra", {}))

        state = _blank_graph_state(question=request.question)
        state["session_context"] = session_ctx

        logger.info("******** STRUCTURED QUERY: %r", request.question)
        final_state: dict[str, Any] = compiled_workflow.invoke(state)

        tools_called = [
            {
                "tool":    r.get("tool", ""),
                "args":    r.get("args", {}),
                "result":  r.get("result", {}),
                "success": r.get("success", False),
                "error":   r.get("error"),
            }
            for r in final_state.get("tool_results", [])
        ]
        raw_steps = final_state.get("suggested_next_steps", "")
        next_steps = (
            [s.strip() for s in raw_steps.split(",") if s.strip()] if raw_steps else []
        )
        return ChatResponse(
            question=request.question,
            intent=final_state.get("intent", ""),
            intent_reasoning=final_state.get("intent_reasoning", ""),
            tools_called=tools_called,
            answer=final_state.get("answer", ""),
            suggested_next_steps=next_steps,
            updated_session_context=final_state.get("session_context", {}),
            steps_executed=final_state.get("steps_executed", []),
            errors=final_state.get("tool_errors", []),
        )
    except Exception as exc:
        logger.error("Error processing query: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Agent workflow error: {exc}")
