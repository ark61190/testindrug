"""Reusable DSPy modules for target agent reasoning programs."""

from __future__ import annotations

import dspy

from app.config import get_settings
from app.dspy_programs.signatures import (
    ContextBuilderSignature,
    IntentClassificationSignature,
    ResponseGenerationSignature,
    ToolExecutionPlanningSignature,
    ToolSelectionSignature,
)


def _predictor(signature):
    """
    Build the DSPy predictor used by each module.

    Called during module construction. In production fast mode it uses
    `dspy.Predict`; when deeper reasoning is enabled it uses Chain-of-Thought.
    """
    if get_settings().dspy_fast_mode:
        return dspy.Predict(signature)
    return dspy.ChainOfThought(signature)


class IntentProgram(dspy.Module):
    """Classifies the user's current turn before tool planning begins."""

    def __init__(self) -> None:
        """Initialize the intent classifier used by `DSPyAgenticWorkflow._parse_intent`."""
        self.classify = _predictor(IntentClassificationSignature)

    def forward(self, user_message: str, session_context: str):
        """
        Return the intent label, confidence, and rationale for the current turn.

        Called once near the start of every DSPy workflow invocation, after the
        LangGraph wrapper has normalized plan/session state.
        """
        return self.classify(user_message=user_message, session_context=session_context)


class IntentParser(IntentProgram):
    """Requested DSPy module name for intent parsing."""


class ContextBuilderProgram(dspy.Module):
    """Optionally compresses session, memory, and retrieval context for later DSPy calls."""

    def __init__(self) -> None:
        """Initialize the context builder used when `DSPY_CONTEXT_BUILDER_ENABLED=true`."""
        self.build = _predictor(ContextBuilderSignature)

    def forward(
        self,
        user_message: str,
        session_context: str,
        conversation_memory: str,
        semantic_memory: str,
        retrieved_context: str,
    ):
        """
        Return compact JSON context for planning and response generation.

        Called before intent/tool planning only when the optional DSPy context
        builder is enabled; otherwise Python builds the context deterministically.
        """
        return self.build(
            user_message=user_message,
            session_context=session_context,
            conversation_memory=conversation_memory,
            semantic_memory=semantic_memory,
            retrieved_context=retrieved_context,
        )


class ToolPlannerProgram(dspy.Module):
    """Plans allowed MCP tool calls from intent, context, and discovered capabilities."""

    def __init__(self) -> None:
        """Initialize the tool planner used by `DSPyAgenticWorkflow._plan_tools`."""
        self.plan = _predictor(ToolSelectionSignature)

    def forward(self, intent: str, context_json: str, capabilities_json: str):
        """
        Return a JSON tool plan with proposed MCP calls or clarification needs.

        Called on each DSPy tool-planning round. Python validates tool names,
        arguments, dependencies, and policy before anything is executed.
        """
        return self.plan(
            intent=intent,
            context_json=context_json,
            capabilities_json=capabilities_json,
        )


class ToolPlanner(ToolPlannerProgram):
    """Requested DSPy module name for MCP tool selection."""


class ToolExecutionPlanner(dspy.Module):
    """Optionally repairs/refines a proposed tool plan using prior tool results."""

    def __init__(self) -> None:
        """Initialize the execution planner used when `DSPY_EXECUTION_PLANNER_ENABLED=true`."""
        self.plan = _predictor(ToolExecutionPlanningSignature)

    def forward(self, tool_plan_json: str, tool_results_json: str):
        """
        Return executable tool-call JSON with dependencies resolved where possible.

        Called after the main tool planner only when the optional execution
        planner is enabled; Python still performs the final validation.
        """
        return self.plan(tool_plan_json=tool_plan_json, tool_results_json=tool_results_json)


class ResponseProgram(dspy.Module):
    """Generates the final grounded answer and response metadata."""

    def __init__(self) -> None:
        """Initialize the response generator used by `DSPyAgenticWorkflow._synthesize_response`."""
        self.generate = _predictor(ResponseGenerationSignature)

    def forward(
        self,
        user_message: str,
        context_json: str,
        tool_results_json: str,
        citations_json: str,
    ):
        """
        Return the user-facing answer plus structured response metadata.

        Called after MCP execution finishes or when no more approved tool calls
        are needed. The answer must be grounded in validated tool results.
        """
        return self.generate(
            user_message=user_message,
            context_json=context_json,
            tool_results_json=tool_results_json,
            citations_json=citations_json,
        )


class ResponseSynthesizer(ResponseProgram):
    """Requested DSPy module name for grounded response generation."""
