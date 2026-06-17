"""
Agent State — shared mutable state passed between pipeline nodes.

Pure Python TypedDict — no LangGraph dependency.

The sequential pipeline in workflow.py merges partial dicts from each
node (_merge) so later nodes always see the full accumulated state.

conversation_step mirrors Java ConversationState.Step:
  START → PHARMACY_SEARCH → PHARMACY_PENDING → DRUG_SELECTED →
  DRUG_PENDING → PLAN_SELECTED → PLAN_PENDING → COVERAGE_SHOWN → AWAITING_GENERIC
"""

from __future__ import annotations

from typing import Any
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    # ── LangChain message thread ──────────────────────────────────────────
    # Plain list — _merge() in workflow.py appends new messages each step.
    messages: list[BaseMessage]

    # ── Input ────────────────────────────────────────────────────────────
    question: str                          # original user question

    # ── Session context ───────────────────────────────────────────────────
    session_context: dict[str, Any]        # accumulated session data (serviceType, drugId, etc.)

    # ── Conversation step (mirrors Java ConversationState.Step) ───────────
    # Values: START | PHARMACY_SEARCH | PHARMACY_PENDING | DRUG_SELECTED |
    #         DRUG_PENDING | PLAN_SELECTED | PLAN_PENDING | COVERAGE_SHOWN |
    #         AWAITING_GENERIC
    conversation_step: str

    # ── Pending selection lists (returned from tools, waiting for user pick) ─
    # Each entry: {"label": "...", "value": "...", "npi": "..."} for pharmacy
    #             {"label": "...", "value": "drugId|drugName"} for drug
    #             {"label": "...", "value": "planCode|planDescription"} for plan
    pending_pharmacy_list: list[dict]
    pending_drug_list: list[dict]
    pending_plan_list: list[dict]

    # ── Generic / brand equivalent state (mirrors Java ConversationState) ─
    generic_equivalent_drug_id: str | None
    generic_equivalent_drug_name: str | None
    brand_equivalent_drug_id: str | None
    brand_equivalent_drug_name: str | None
    original_drug_is_branded: bool
    alternative_already_checked: bool

    # ── Classification ───────────────────────────────────────────────────
    intent: str                            # classified intent from DSPy
    intent_reasoning: str                  # one-sentence DSPy explanation

    # ── Tool routing ──────────────────────────────────────────────────────
    selected_tool_calls: list[dict]        # [{"tool": "...", "args": {...}}, ...]

    # ── Tool execution ────────────────────────────────────────────────────
    tool_results: list[dict]               # raw results from each tool
    tool_errors: list[str]                 # any errors during execution

    # ── Inline tool results ───────────────────────────────────────────────
    # Populated by normalize_results when it makes secondary inline calls
    # (e.g. get_plans after drug auto-select, check_drug_coverage after plan
    # auto-select). compose_answer merges these with tool_results so DSPy
    # sees the full call chain and composes a coherent response.
    inline_tool_results: list[dict]
    
    # ── Final answer ──────────────────────────────────────────────────────
    answer: str                            # composed answer for the user
    suggested_next_steps: str              # comma-sep list of follow-up suggestions

    # ── Response options (quick-reply buttons to send back to UI) ─────────
    response_options: list[dict]           # [{"label": "...", "value": "..."}, ...]

    # ── Multi-drug session tracking ───────────────────────────────────────
    # True when the user asked for 2+ drugs in one message.
    # Suppresses brand/generic follow-up buttons after coverage is displayed.
    is_multi_drug_session: bool
    # Rich drug entries waiting for plan selection — populated after the user
    # picks rows from the drug table, consumed when STEP_PLAN_PENDING fires.
    # Each entry: {"name": str, "dosage": str, "prefer_generic": bool,
    #              "drugId": str, "drugName": str}
    pending_multi_drug_entries: list[dict]

    # ── Response type hint for AnswerComposer ─────────────────────────────
    # Set by normalize_results so compose_answer knows what DSPy should write.
    # Values: drug_list | plan_list | pharmacy_list | coverage |
    #         session_start | no_results | general
    response_type: str

    # ── Metadata ──────────────────────────────────────────────────────────
    steps_executed: list[str]              # audit trail of nodes visited
    error: str | None                      # top-level error if graph fails
