"""Reusable DSPy modules for target agent reasoning programs."""

from __future__ import annotations

import dspy

from app.config import get_settings
from app.dspy_programs.signatures import (
    ClarificationPlanningSignature,
    ClinicalQuestionAnsweringSignature,
    ContextBuilderSignature,
    CoverageAnalysisSignature,
    DrugAlternativeRecommendationSignature,
    DrugFormularySearchSignature,
    EntityExtractionSignature,
    EligibilityVerificationSignature,
    FollowUpQuestionGenerationSignature,
    IntentClassificationSignature,
    PlanComparisonSignature,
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


class EntityExtractor(dspy.Module):
    def __init__(self) -> None:
        self.extract = _predictor(EntityExtractionSignature)

    def forward(self, user_message: str, context_json: str):
        return self.extract(user_message=user_message, context_json=context_json)


class ClarificationPlanner(dspy.Module):
    def __init__(self) -> None:
        self.plan = _predictor(ClarificationPlanningSignature)

    def forward(self, entities_json: str, requirements_json: str):
        return self.plan(entities_json=entities_json, requirements_json=requirements_json)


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


class CoverageAnalysisProgram(dspy.Module):
    def __init__(self) -> None:
        self.analyze = _predictor(CoverageAnalysisSignature)

    def forward(self, user_message: str, context_json: str, tool_results_json: str):
        return self.analyze(
            user_message=user_message,
            context_json=context_json,
            tool_results_json=tool_results_json,
        )


class CoverageReasoner(CoverageAnalysisProgram):
    """Requested DSPy module name for coverage reasoning."""


class DrugFormularySearchProgram(dspy.Module):
    def __init__(self) -> None:
        self.search = _predictor(DrugFormularySearchSignature)

    def forward(self, user_message: str, context_json: str):
        return self.search(user_message=user_message, context_json=context_json)


class EligibilityVerificationProgram(dspy.Module):
    def __init__(self) -> None:
        self.verify = _predictor(EligibilityVerificationSignature)

    def forward(self, user_message: str, context_json: str):
        return self.verify(user_message=user_message, context_json=context_json)


class DrugAlternativeProgram(dspy.Module):
    def __init__(self) -> None:
        self.recommend = dspy.MultiChainComparison(DrugAlternativeRecommendationSignature)

    def forward(
        self,
        user_message: str,
        context_json: str,
        coverage_results_json: str,
    ):
        return self.recommend(
            user_message=user_message,
            context_json=context_json,
            coverage_results_json=coverage_results_json,
        )


class PlanComparisonProgram(dspy.Module):
    def __init__(self) -> None:
        self.compare = dspy.ProgramOfThought(PlanComparisonSignature)

    def forward(self, user_message: str, context_json: str, plan_results_json: str):
        return self.compare(
            user_message=user_message,
            context_json=context_json,
            plan_results_json=plan_results_json,
        )


class ClinicalBoundaryProgram(dspy.Module):
    def __init__(self) -> None:
        self.answer = _predictor(ClinicalQuestionAnsweringSignature)

    def forward(self, user_message: str, context_json: str):
        return self.answer(user_message=user_message, context_json=context_json)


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


class FollowUpProgram(dspy.Module):
    def __init__(self) -> None:
        self.generate = _predictor(FollowUpQuestionGenerationSignature)

    def forward(self, user_message: str, context_json: str, final_answer: str):
        return self.generate(
            user_message=user_message,
            context_json=context_json,
            final_answer=final_answer,
        )
