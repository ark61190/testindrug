"""Evaluation harness for validating formulary tool plans."""

from __future__ import annotations

from dataclasses import dataclass

from app.agent.formulary_planner import FormularyToolPlanner, ToolPlan
from app.evaluation.scenarios import EvaluationScenario


@dataclass(frozen=True)
class EvaluationResult:
    scenario_name: str
    passed: bool
    errors: list[str]
    plan: ToolPlan


class EvaluationHarness:
    def __init__(self, planner: FormularyToolPlanner | None = None) -> None:
        self.planner = planner or FormularyToolPlanner()

    def evaluate(self, scenario: EvaluationScenario) -> EvaluationResult:
        plan = self.planner.build(scenario.entities)
        errors: list[str] = []
        actual_tools = [call.tool for call in plan.calls]
        if actual_tools != scenario.expected_tools:
            errors.append(f"tools expected={scenario.expected_tools} actual={actual_tools}")
        for forbidden in scenario.forbidden_tools:
            if forbidden in actual_tools:
                errors.append(f"forbidden tool called: {forbidden}")
        clarification_fields = [item.field for item in plan.clarifications]
        for field in scenario.expected_clarification_fields:
            if field not in clarification_fields:
                errors.append(f"missing clarification field: {field}")
        if scenario.expected_tools and plan.clarifications:
            errors.append(f"unexpected clarifications: {clarification_fields}")
        return EvaluationResult(
            scenario_name=scenario.name,
            passed=not errors,
            errors=errors,
            plan=plan,
        )

