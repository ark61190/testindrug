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
    """Use concise DSPy prediction by default; allow full CoT via config."""
    if get_settings().dspy_fast_mode:
        return dspy.Predict(signature)
    return dspy.ChainOfThought(signature)


class IntentProgram(dspy.Module):
    def __init__(self) -> None:
        self.classify = _predictor(IntentClassificationSignature)

    def forward(self, user_message: str, session_context: str):
        return self.classify(user_message=user_message, session_context=session_context)


class IntentParser(IntentProgram):
    """Requested DSPy module name for intent parsing."""


class ContextBuilderProgram(dspy.Module):
    def __init__(self) -> None:
        self.build = _predictor(ContextBuilderSignature)

    def forward(
        self,
        user_message: str,
        session_context: str,
        conversation_memory: str,
        semantic_memory: str,
        retrieved_context: str,
    ):
        return self.build(
            user_message=user_message,
            session_context=session_context,
            conversation_memory=conversation_memory,
            semantic_memory=semantic_memory,
            retrieved_context=retrieved_context,
        )


class ToolPlannerProgram(dspy.Module):
    def __init__(self) -> None:
        self.plan = _predictor(ToolSelectionSignature)

    def forward(self, intent: str, context_json: str, capabilities_json: str):
        return self.plan(
            intent=intent,
            context_json=context_json,
            capabilities_json=capabilities_json,
        )


class ToolPlanner(ToolPlannerProgram):
    """Requested DSPy module name for MCP tool selection."""


class ToolExecutionPlanner(dspy.Module):
    def __init__(self) -> None:
        self.plan = _predictor(ToolExecutionPlanningSignature)

    def forward(self, tool_plan_json: str, tool_results_json: str):
        return self.plan(tool_plan_json=tool_plan_json, tool_results_json=tool_results_json)


class ResponseProgram(dspy.Module):
    def __init__(self) -> None:
        self.generate = _predictor(ResponseGenerationSignature)

    def forward(
        self,
        user_message: str,
        context_json: str,
        tool_results_json: str,
        citations_json: str,
    ):
        return self.generate(
            user_message=user_message,
            context_json=context_json,
            tool_results_json=tool_results_json,
            citations_json=citations_json,
        )


class ResponseSynthesizer(ResponseProgram):
    """Requested DSPy module name for grounded response generation."""
