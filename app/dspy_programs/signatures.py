"""Production DSPy signature catalog for the formulary sub-agent.

These signatures are intentionally compact. Domain rules, tool metadata, and
safety policies should be injected as structured inputs by the orchestrator
instead of being hand-written into long static prompts.
"""

from __future__ import annotations

from typing import Literal

import dspy


class IntentClassificationSignature(dspy.Signature):
    """DSPy contract used by `IntentProgram.forward` at the start of each turn."""

    user_message: str = dspy.InputField(desc="Current user message.")
    session_context: str = dspy.InputField(desc="JSON session, memory, and retrieved context.")
    intent: Literal[
        "session_start",
        "pharmacy_search",
        "drug_formulary_search",
        "eligibility_verification",
        "coverage_analysis",
        "drug_alternatives",
        "plan_comparison",
        "clinical_question",
        "general",
    ] = dspy.OutputField(desc="Best intent label.")
    confidence: float = dspy.OutputField(desc="Confidence from 0.0 to 1.0.")
    rationale: str = dspy.OutputField(desc="Short rationale grounded in inputs.")


class ContextBuilderSignature(dspy.Signature):
    """DSPy contract used only when optional context compression is enabled."""

    user_message: str = dspy.InputField(desc="Current user message.")
    session_context: str = dspy.InputField(desc="JSON session state.")
    conversation_memory: str = dspy.InputField(desc="Recent conversation memory JSON.")
    semantic_memory: str = dspy.InputField(desc="Semantic memory JSON.")
    retrieved_context: str = dspy.InputField(desc="Retrieved document snippets JSON.")
    context_json: str = dspy.OutputField(desc="Compressed context JSON for downstream programs.")


class ToolSelectionSignature(dspy.Signature):
    """DSPy contract used by the tool planner on each MCP planning round."""

    intent: str = dspy.InputField(desc="Current intent label.")
    context_json: str = dspy.InputField(
        desc="JSON with user message, session context, memory, retrieved context, and prior tool results."
    )
    capabilities_json: str = dspy.InputField(
        desc="JSON array of MCP tools with names, descriptions, schemas, output contracts, examples, and display hints."
    )
    tool_plan_json: str = dspy.OutputField(
        desc=(
            "JSON object: {calls:[{tool,args,rationale,confidence}], clarification:{needed,question}, "
            "done:boolean}. Use only tools from capabilities_json and only arguments supported by inputSchema. "
            "For multiple independent drugs or selected prior options, emit one call per item. "
            "When the user includes strengths or forms such as 10 mg, 500 mg tablet, XR, capsule, "
            "or pen injector, preserve those as selection constraints from session_context.pendingDrugDoseHints, "
            "but call search_drugs with the bare drug name unless the tool schema explicitly supports dose. "
            "Treat 'what about X' and 'I meant X, not Y' as follow-up/correction requests for X; "
            "do not keep using the stale drugId from Y or from the prior turn. "
            "Resolve user selections from session_context.lastResponseOptions and "
            "session_context.optionHistory grouped by source tool when present. "
            "If search_drugs returned multiple options and no session_context.drugId is confirmed, ask the user "
            "to choose the exact strength/form; do not call find_pharmacy or check_drug_coverage just because "
            "a drug option exists in optionHistory. "
            "If find_pharmacy returned multiple options and no session_context.pharmacyNpi is confirmed, ask the "
            "user to choose the exact pharmacy; do not call check_drug_coverage using an unselected NPI. "
            "For phrases such as 'near me' or 'nearby pharmacy', use a stored trusted ZIP/location only if "
            "session_context already contains one; otherwise ask for a 5-digit ZIP and never invent a location. "
            "Honor session_context.pendingDrugNames, session_context.pendingPharmacyNames, "
            "session_context.planName, session_context.pendingPlanName, "
            "and session_context.pharmacyChangeRequested: do not reuse previousDrugId or "
            "previousPharmacyNpi for a new request, search each pending drug, and collect/search "
            "a new pharmacy before U65 coverage when pharmacy context is missing or changing. "
            "Exception: for U65 coverage-only, tier, prior authorization, step therapy, or quantity-limit "
            "questions where pricing/comparison was not requested, Python may inject the configured fallback "
            "pharmacyNpi and skip find_pharmacy. "
            "If planName is present but planCode or serviceType is missing, call get_plans once "
            "with planName and year before search_drugs; do not probe U65 and O65 separately. "
            "If a prior tool result returned selection_required but the user message clearly identifies one option, "
            "continue with that option instead of asking again."
        )
    )


class ToolExecutionPlanningSignature(dspy.Signature):
    """DSPy contract used to refine tool dependencies when execution planning is enabled."""

    tool_plan_json: str = dspy.InputField(desc="Proposed MCP tool call plan JSON.")
    tool_results_json: str = dspy.InputField(desc="Prior MCP results available for dependency resolution JSON.")
    executable_plan_json: str = dspy.OutputField(
        desc="JSON executable tool calls with resolved dependencies from prior agent.contextUpdates where possible."
    )


class ResponseGenerationSignature(dspy.Signature):
    """DSPy contract used after tool execution to produce the grounded response."""

    user_message: str = dspy.InputField(desc="Current user message.")
    context_json: str = dspy.InputField(desc="Compressed context JSON.")
    tool_results_json: str = dspy.InputField(desc="Approved MCP tool outputs JSON.")
    citations_json: str = dspy.InputField(desc="Citation metadata JSON.")
    answer: str = dspy.OutputField(desc="Final grounded answer.")
    response_metadata_json: str = dspy.OutputField(
        desc=(
            "JSON object with suggested_next_steps, response_options, ui_state, confidence, citations, "
            "and session_context_updates. Prefer tool result agent.summary, coverageSummary, "
            "agent.responseOptions, and agent.contextUpdates when available. Answer only the user's "
            "requested slice when intent is prior_authorization, tier, step_therapy, quantity_limit, "
            "or pricing; do not include unrelated coverage fields unless inviting the user to ask for them. "
            "When multiple Java drug options remain after applying dose/form hints, ask the user to choose "
            "the exact strength/form instead of choosing one yourself."
        )
    )
