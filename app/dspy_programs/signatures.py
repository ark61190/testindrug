"""Production DSPy signature catalog for the formulary sub-agent.

These signatures are intentionally compact. Domain rules, tool metadata, and
safety policies should be injected as structured inputs by the orchestrator
instead of being hand-written into long static prompts.
"""

from __future__ import annotations

from typing import Literal

import dspy


class IntentClassificationSignature(dspy.Signature):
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
    user_message: str = dspy.InputField(desc="Current user message.")
    session_context: str = dspy.InputField(desc="JSON session state.")
    conversation_memory: str = dspy.InputField(desc="Recent conversation memory JSON.")
    semantic_memory: str = dspy.InputField(desc="Semantic memory JSON.")
    retrieved_context: str = dspy.InputField(desc="Retrieved document snippets JSON.")
    context_json: str = dspy.OutputField(desc="Compressed context JSON for downstream programs.")


class EntityExtractionSignature(dspy.Signature):
    user_message: str = dspy.InputField(desc="Current user message.")
    context_json: str = dspy.InputField(desc="Compressed session, memory, and retrieved context JSON.")
    entities_json: str = dspy.OutputField(
        desc=(
            "JSON with drug_names, service_type, year, zipcode, radius, plan_hint, "
            "pricing_requested, pharmacy_requested, comparison_requested, "
            "alternatives_requested, restrictions_requested, and prior_authorization_requested."
        )
    )


class ClarificationPlanningSignature(dspy.Signature):
    entities_json: str = dspy.InputField(desc="Extracted entities JSON.")
    requirements_json: str = dspy.InputField(desc="Current U65/O65 required-field policy JSON.")
    clarification_json: str = dspy.OutputField(
        desc="JSON list of focused follow-up questions for missing or ambiguous fields."
    )


class DrugFormularySearchSignature(dspy.Signature):
    user_message: str = dspy.InputField(desc="User request containing one or more drug names.")
    context_json: str = dspy.InputField(desc="Compressed context JSON.")
    search_plan_json: str = dspy.OutputField(desc="JSON search plan with drug names, forms, strengths, and preferences.")


class EligibilityVerificationSignature(dspy.Signature):
    user_message: str = dspy.InputField(desc="User eligibility or plan-type request.")
    context_json: str = dspy.InputField(desc="Compressed context JSON.")
    missing_fields_json: str = dspy.OutputField(desc="JSON list of missing eligibility fields.")
    verification_summary: str = dspy.OutputField(desc="Brief verification result or next required field.")


class CoverageAnalysisSignature(dspy.Signature):
    user_message: str = dspy.InputField(desc="Coverage question.")
    context_json: str = dspy.InputField(desc="Compressed context JSON.")
    tool_results_json: str = dspy.InputField(desc="MCP coverage outputs JSON.")
    coverage_summary_json: str = dspy.OutputField(desc="Structured coverage summary JSON.")
    user_explanation: str = dspy.OutputField(desc="Grounded user-facing coverage explanation.")


class DrugAlternativeRecommendationSignature(dspy.Signature):
    user_message: str = dspy.InputField(desc="Alternative drug request.")
    context_json: str = dspy.InputField(desc="Compressed context JSON.")
    coverage_results_json: str = dspy.InputField(desc="Known coverage and equivalent drug data JSON.")
    alternatives_json: str = dspy.OutputField(desc="JSON alternatives with formulary rationale only.")
    safety_boundary: str = dspy.OutputField(desc="Medical-advice boundary note if needed.")


class PlanComparisonSignature(dspy.Signature):
    user_message: str = dspy.InputField(desc="Plan comparison request.")
    context_json: str = dspy.InputField(desc="Compressed context JSON.")
    plan_results_json: str = dspy.InputField(desc="Plan and coverage tool outputs JSON.")
    comparison_json: str = dspy.OutputField(desc="Structured plan comparison JSON.")
    summary: str = dspy.OutputField(desc="Concise grounded comparison summary.")


class ClinicalQuestionAnsweringSignature(dspy.Signature):
    user_message: str = dspy.InputField(desc="Potential clinical or medical advice question.")
    context_json: str = dspy.InputField(desc="Compressed context JSON.")
    classification: Literal["formulary_safe", "medical_advice", "pharmacist_or_doctor_required"] = dspy.OutputField(
        desc="Safety classification."
    )
    response: str = dspy.OutputField(desc="Safe answer or deflection.")


class ToolSelectionSignature(dspy.Signature):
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
            "Resolve user selections from session_context.lastResponseOptions and "
            "session_context.optionHistory.{search_drugs,get_plans,find_pharmacy} when present. "
            "If a prior tool result returned selection_required but the user message clearly identifies one option, "
            "continue with that option instead of asking again."
        )
    )


class ToolExecutionPlanningSignature(dspy.Signature):
    tool_plan_json: str = dspy.InputField(desc="Proposed MCP tool call plan JSON.")
    tool_results_json: str = dspy.InputField(desc="Prior MCP results available for dependency resolution JSON.")
    executable_plan_json: str = dspy.OutputField(
        desc="JSON executable tool calls with resolved dependencies from prior agent.contextUpdates where possible."
    )


class ResponseGenerationSignature(dspy.Signature):
    user_message: str = dspy.InputField(desc="Current user message.")
    context_json: str = dspy.InputField(desc="Compressed context JSON.")
    tool_results_json: str = dspy.InputField(desc="Approved MCP tool outputs JSON.")
    citations_json: str = dspy.InputField(desc="Citation metadata JSON.")
    answer: str = dspy.OutputField(desc="Final grounded answer.")
    response_metadata_json: str = dspy.OutputField(
        desc=(
            "JSON object with suggested_next_steps, response_options, ui_state, confidence, citations, "
            "and session_context_updates. Prefer tool result agent.summary, coverageSummary, "
            "agent.responseOptions, and agent.contextUpdates when available."
        )
    )


class FollowUpQuestionGenerationSignature(dspy.Signature):
    user_message: str = dspy.InputField(desc="Current user message.")
    context_json: str = dspy.InputField(desc="Compressed context JSON.")
    final_answer: str = dspy.InputField(desc="Final answer text.")
    follow_ups_json: str = dspy.OutputField(desc="JSON list of safe, relevant follow-up actions.")
