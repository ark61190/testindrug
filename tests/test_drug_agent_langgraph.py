from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from app.domains.formulary.policy import FormularyDomainPolicy
from app.drug_agent.api.entrypoint import response_from_final_state
from app.drug_agent.graph.builder import DrugCoverageGraphWorkflow
from tests.mock_formulary_mcp import MockFormularyRegistry


class FakeInnerWorkflow:
    def __init__(self, answer: str = "Coverage workflow completed.") -> None:
        self.answer = answer
        self.states: list[dict] = []

    def invoke(self, initial_state: dict) -> dict:
        self.states.append(initial_state)
        ctx = dict(initial_state.get("session_context") or {})
        return {
            "question": initial_state.get("question"),
            "session_context": ctx,
            "intent": "coverage",
            "request_type": "new_request",
            "selected_tool_calls": [
                {"tool": "search_drugs", "args": {"name": ctx.get("pendingDrugName", "Eliquis"), "serviceType": ctx.get("serviceType")}}
            ],
            "tool_results": [],
            "tool_errors": [],
            "answer": self.answer,
            "suggested_next_steps": "",
            "response_options": [],
            "ui_state": "AGENTIC",
            "conversation_step": "AGENTIC",
            "steps_executed": ["fake_inner_workflow"],
            "performance": {},
            "error": None,
        }


class MismatchedCoverageWorkflow:
    def invoke(self, initial_state: dict) -> dict:
        ctx = dict(initial_state.get("session_context") or {})
        return {
            "question": initial_state.get("question"),
            "session_context": ctx,
            "intent": "coverage",
            "request_type": "new_request",
            "selected_tool_calls": [
                {"tool": "check_drug_coverage", "args": {"planCode": "WRONG", "serviceType": "O65", "year": "2026"}}
            ],
            "tool_results": [
                {
                    "tool": "check_drug_coverage",
                    "args": {"planCode": "WRONG", "serviceType": "O65", "year": "2026"},
                    "success": True,
                    "result": {
                        "planCode": "WRONG",
                        "serviceType": "O65",
                        "planYear": "2026",
                        "covered": True,
                    },
                }
            ],
            "tool_errors": [],
            "answer": "Mismatched coverage.",
            "suggested_next_steps": "",
            "response_options": [],
            "ui_state": "COVERAGE_RESULT",
            "conversation_step": "COVERAGE_RESULT",
            "steps_executed": ["fake_inner_workflow"],
            "performance": {},
            "error": None,
        }


def test_langgraph_resolves_plan_name_once_before_inner_workflow():
    registry = MockFormularyRegistry()
    inner = FakeInnerWorkflow("Eliquis can be checked on the resolved U65 plan.")
    workflow = DrugCoverageGraphWorkflow(inner_workflow=inner, registry=registry)

    final_state = workflow.invoke(
        {
            "session_id": "plan-name-u65",
            "question": "Is Eliquis covered?",
            "plan_name": "Blue Standardized Bronze",
            "benefit_year": 2026,
            "session_context": {},
        }
    )

    get_plan_calls = [
        call for call in registry.calls_executed if call["tool"] == "get_plans"
    ]
    assert len(get_plan_calls) == 1
    assert get_plan_calls[0]["args"] == {
        "year": "2026",
        "planName": "Blue Standardized Bronze",
    }

    inner_context = inner.states[0]["session_context"]
    assert inner_context["serviceType"] == "U65"
    assert inner_context["planCode"] == "EAKTQCCBR"
    assert inner_context["planUserConfirmed"] is True
    assert [call["tool"] for call in final_state["selected_tool_calls"]][:1] == ["get_plans"]


def test_o65_pricing_is_blocked_without_calling_inner_workflow():
    registry = MockFormularyRegistry()
    inner = FakeInnerWorkflow()
    workflow = DrugCoverageGraphWorkflow(inner_workflow=inner, registry=registry)

    final_state = workflow.invoke(
        {
            "session_id": "o65-pricing",
            "question": "How much is Eliquis?",
            "plan_name": "Blue Advantage Complete",
            "benefit_year": 2026,
            "session_context": {},
        }
    )

    assert inner.states == []
    assert final_state["error_code"] == "unsupported_o65_pricing"
    assert final_state["service_type"] == "O65"
    assert "does not provide member pricing" in final_state["answer"]
    assert [call["tool"] for call in registry.calls_executed] == ["get_plans"]


def test_definition_question_skips_plan_and_drug_lookup():
    registry = MockFormularyRegistry()
    inner = FakeInnerWorkflow("Prior authorization means approval may be needed before coverage applies.")
    workflow = DrugCoverageGraphWorkflow(inner_workflow=inner, registry=registry)

    final_state = workflow.invoke(
        {
            "session_id": "definition-question",
            "question": "What does prior authorization mean?",
            "session_context": {},
        }
    )

    assert registry.calls_executed == []
    assert inner.states
    assert final_state["intent"] == "explain_term"


def test_mid_session_different_drug_and_pharmacy_invalidates_stale_ids():
    registry = MockFormularyRegistry()
    inner = FakeInnerWorkflow("I need the new drug and pharmacy selections.")
    workflow = DrugCoverageGraphWorkflow(inner_workflow=inner, registry=registry)

    workflow.invoke(
        {
            "session_id": "mid-session-change",
            "question": "check for adderal at different pharmacy",
            "session_context": {
                "serviceType": "U65",
                "planCode": "EAKTQCCBR",
                "planDescription": "Blue Standardized Bronze",
                "planUserConfirmed": True,
                "year": "2026",
                "drugId": "00093-1506-01",
                "drugName": "ELIQUIS",
                "pharmacyNpi": "1306704382",
                "pharmacyName": "RIVERCHASE PHARMACY",
                "zipCode": "35244",
            },
        }
    )

    inner_context = inner.states[0]["session_context"]
    assert inner_context["pendingDrugName"] == "adderal"
    assert "drugId" not in inner_context
    assert "pharmacyNpi" not in inner_context
    assert inner_context["previousDrugName"] == "ELIQUIS"
    assert inner_context["previousPharmacyName"] == "RIVERCHASE PHARMACY"


def test_coverage_result_must_match_active_plan_context():
    workflow = DrugCoverageGraphWorkflow(
        inner_workflow=MismatchedCoverageWorkflow(),
        registry=MockFormularyRegistry(),
    )

    final_state = workflow.invoke(
        {
            "session_id": "coverage-mismatch",
            "question": "Is Eliquis covered?",
            "session_context": {
                "serviceType": "O65",
                "planCode": "D122Y59R",
                "planDescription": "Blue Advantage Complete",
                "planUserConfirmed": True,
                "year": "2026",
                "pendingDrugName": "Eliquis",
            },
        }
    )

    assert final_state["error_code"] == "tool_result_context_mismatch"
    assert final_state["ui_state"] == "ERROR"


def test_response_model_status_mapping_for_needs_input():
    final_state = {
        "answer": "Which plan should I use?",
        "request_type": "new_request",
        "intent": "coverage",
        "requires_user_input": True,
        "clarification_field": "plan_code",
        "clarification_question": "Which plan should I use?",
        "session_context": {"serviceType": "U65"},
    }

    response = response_from_final_state(final_state, trace_id="trace-1")

    assert response.status == "needs_input"
    assert response.service_type == "U65"
    assert response.clarification_field == "plan_code"


def test_u65_prior_authorization_uses_default_pharmacy_without_search():
    context = {
        "serviceType": "U65",
        "planCode": "EAKTQCCBR",
        "year": "2026",
        "drugId": "00071-0155-23",
        "requestIntent": "prior_authorization",
    }
    settings = SimpleNamespace(
        default_year="2026",
        default_pharmacy_radius=5,
        u65_fallback_pharmacy_npi="0000000000",
    )

    with patch("app.domains.formulary.policy.get_settings", return_value=settings):
        calls = FormularyDomainPolicy().adjust_tool_calls(
            [],
            session_context=context,
            tool_results=[],
        )

    assert calls == [
        {
            "tool": "check_drug_coverage",
            "args": {
                "drugId": "00071-0155-23",
                "planCode": "EAKTQCCBR",
                "year": "2026",
                "serviceType": "U65",
                "pharmacyNpi": "0000000000",
            },
        }
    ]
    assert context["coverageDefaultPharmacyNpi"] is True


def test_u65_pricing_does_not_use_default_pharmacy():
    context = {
        "serviceType": "U65",
        "planCode": "EAKTQCCBR",
        "year": "2026",
        "drugId": "00071-0155-23",
        "requestIntent": "pricing",
    }
    settings = SimpleNamespace(
        default_year="2026",
        default_pharmacy_radius=5,
        u65_fallback_pharmacy_npi="0000000000",
    )

    with patch("app.domains.formulary.policy.get_settings", return_value=settings):
        calls = FormularyDomainPolicy().adjust_tool_calls(
            [],
            session_context=context,
            tool_results=[],
        )

    assert calls == []
    assert "pharmacyNpi" not in context


def test_prior_authorization_response_is_intent_specific_and_public():
    final_state = {
        "answer": "Full coverage draft from DSPy.",
        "request_type": "new_request",
        "intent": "prior_authorization",
        "session_context": {"serviceType": "U65", "coverageDefaultPharmacyNpi": True},
        "coverage_results": [
            {
                "drugId": "00071-0155-23",
                "drugDescription": "Lipitor Oral Tablet 10 MG",
                "planCode": "EAKTQCCBR",
                "planDescription": "Blue Standardized Bronze",
                "serviceType": "U65",
                "covered": True,
                "coverageDisplay": "Covered - Tier 3 (Preferred Brand)",
                "tierDescription": "TIER_3:Preferred Brand",
                "utilizationManagement": {
                    "priorAuthorizationRequired": False,
                    "stepTherapyRequired": False,
                    "quantityLimitsApply": False,
                    "quantityLimitDetail": "",
                },
                "planPricing": {"postDeductable": {"available": True, "totalPatientCost": 6.1}},
                "pricingNote": "Pricing shown is an estimate based on your selected pharmacy.",
            }
        ],
    }

    response = response_from_final_state(final_state, trace_id="trace-pa")

    assert response.answer.startswith(
        "Lipitor Oral Tablet 10 MG: prior authorization is not required"
    )
    assert "Tier: TIER_3" not in response.answer
    assert "drugId" not in response.results[0]
    assert "planCode" not in response.results[0]
    assert "planPricing" not in response.results[0]
    assert "pricingNote" not in response.results[0]


def test_selection_options_return_needs_input_status_without_exposing_context():
    final_state = {
        "answer": "I found matching drugs.",
        "request_type": "new_request",
        "intent": "coverage",
        "service_type": "U65",
        "ui_state": "SELECTION_REQUIRED",
        "response_options": [
            {
                "label": "Lipitor Oral Tablet 10 MG",
                "value": "00071-0155-23",
                "sourceTool": "search_drugs",
            },
            {
                "label": "Lipitor Oral Tablet 20 MG",
                "value": "00071-0156-23",
                "sourceTool": "search_drugs",
            },
        ],
        "session_context": {
            "pendingDrugNames": ["lipitor"],
            "optionHistory": {"search_drugs": []},
        },
    }

    response = response_from_final_state(final_state, trace_id="trace-selection")

    assert response.status == "needs_input"
    assert response.requires_user_input is True
    assert response.clarification_field == "drug_id"
    assert response.clarification_question == "Which exact drug strength or form should I use?"
    assert response.answer.endswith("Which exact drug strength or form should I use?")
    assert response.results == []
