"""Evaluation-style tests for U65/O65 formulary tool planning."""

from __future__ import annotations

from app.agent.formulary_planner import FormularyEntities, FormularyToolPlanner
from app.config import get_settings
from app.evaluation.harness import EvaluationHarness
from app.evaluation.scenarios import CORE_EVALUATION_SCENARIOS
from app.orchestration.plan_type_gate import PlanTypeGate


def _reset_settings(monkeypatch):
    monkeypatch.setenv("DEFAULT_COVERAGE_YEAR", "2026")
    monkeypatch.delenv("DEFAULT_PHARMACY_RADIUS", raising=False)
    monkeypatch.setenv("O65_DEFAULT_PHARMACY_NPI", "9999999999")
    monkeypatch.delenv("U65_FALLBACK_PHARMACY_NPI", raising=False)
    get_settings.cache_clear()


def test_core_evaluation_scenarios_validate_tool_plans(monkeypatch):
    _reset_settings(monkeypatch)
    harness = EvaluationHarness()
    results = [harness.evaluate(scenario) for scenario in CORE_EVALUATION_SCENARIOS]
    failures = {result.scenario_name: result.errors for result in results if not result.passed}
    assert failures == {}


def test_o65_uses_configured_default_npi_and_never_pharmacy(monkeypatch):
    _reset_settings(monkeypatch)
    plan = FormularyToolPlanner().build(
        FormularyEntities(drug_names=["Eliquis"], service_type="O65", year="2026")
    )
    tool_names = [call.tool for call in plan.calls]
    assert "find_pharmacy" not in tool_names
    coverage_call = [call for call in plan.calls if call.tool == "check_drug_coverage"][0]
    assert coverage_call.args["pharmacyNpi"] == "9999999999"


def test_u65_requires_pharmacy_fields_before_coverage(monkeypatch):
    _reset_settings(monkeypatch)
    plan = FormularyToolPlanner().build(
        FormularyEntities(drug_names=["Ozempic"], service_type="U65", year="2026")
    )
    assert plan.calls == []
    assert {item.field for item in plan.clarifications} == {"zipcode", "radius"}


def test_invalid_zipcode_blocks_pharmacy_tool(monkeypatch):
    _reset_settings(monkeypatch)
    plan = FormularyToolPlanner().build(
        FormularyEntities(
            drug_names=["Ozempic"],
            service_type="U65",
            year="2026",
            zipcode="123",
            radius=10,
        )
    )
    assert plan.calls == []
    assert [item.field for item in plan.clarifications] == ["zipcode"]


def test_multi_drug_plans_one_search_and_coverage_per_drug(monkeypatch):
    _reset_settings(monkeypatch)
    plan = FormularyToolPlanner().build(
        FormularyEntities(
            drug_names=["Ozempic", "Mounjaro", "Wegovy"],
            service_type="U65",
            year="2026",
            zipcode="35203",
            radius=10,
        )
    )
    tool_names = [call.tool for call in plan.calls]
    assert tool_names.count("search_drugs") == 3
    assert tool_names.count("check_drug_coverage") == 3
    assert tool_names[0] == "find_pharmacy"
    assert plan.response_contract["structured_json"] is True
    assert plan.response_contract["multi_drug"] is True


def test_plan_type_gate_uses_configured_o65_npi(monkeypatch):
    _reset_settings(monkeypatch)
    gate = PlanTypeGate()
    assert gate.resolve_pharmacy_npi({"serviceType": "O65", "pharmacyNpi": "1111111111"}) == "9999999999"


def test_plan_type_gate_does_not_invent_u65_npi(monkeypatch):
    _reset_settings(monkeypatch)
    gate = PlanTypeGate()
    readiness = gate.check_coverage_readiness(
        {"serviceType": "U65", "drugId": "drug-1", "planCode": "plan-1"}
    )
    assert readiness.ready is False
    assert "pharmacyNpi" in readiness.missing
    assert readiness.gate_action == "need_pharmacy"

