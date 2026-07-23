from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

from app.agent.agentic_workflow import DSPyAgenticWorkflow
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


class EmptyToolPlanner:
    def forward(self, intent: str, context_json: str, capabilities_json: str) -> SimpleNamespace:
        return SimpleNamespace(
            tool_plan_json=json.dumps(
                {"calls": [], "clarification": {"needed": False, "question": ""}, "done": False}
            )
        )


class EmptyResponseSynthesizer:
    def forward(
        self,
        user_message: str,
        context_json: str,
        tool_results_json: str,
        citations_json: str,
    ) -> SimpleNamespace:
        return SimpleNamespace(answer="", response_metadata_json="{}")


class StaticIntentParser:
    def forward(self, user_message: str, session_context: str) -> SimpleNamespace:
        return SimpleNamespace(intent="coverage_analysis", confidence=0.99, rationale="test")


def _u65_context(
    *,
    drug_id: str,
    drug_name: str,
    pharmacy_npi: str | None = None,
) -> dict:
    context = {
        "serviceType": "U65",
        "planCode": "EAKTQCCBR",
        "planDescription": "Blue Standardized Bronze",
        "year": "2026",
        "drugId": drug_id,
        "drugName": drug_name,
        "drugDescription": drug_name,
    }
    if pharmacy_npi:
        context["pharmacyNpi"] = pharmacy_npi
        context["pharmacyName"] = "COSTCO PHARMACY"
        context["pharmacyUserConfirmed"] = True
    return context


def _u65_pharmacy_selection_context(
    *,
    drug_id: str,
    drug_name: str,
) -> dict:
    options = [
        {
            "label": "RIVERCHASE PHARMACY - 3075 JOHN HAWKINS PKWY, HOOVER",
            "value": "1306704382",
            "sourceTool": "find_pharmacy",
            "metadata": {
                "pharmacyNpi": "1306704382",
                "name": "RIVERCHASE PHARMACY",
                "address": "3075 JOHN HAWKINS PKWY",
                "city": "HOOVER",
                "state": "AL",
                "zip": "35244",
            },
        },
        {
            "label": "WALGREENS - 1801 MONTGOMERY HWY, HOOVER",
            "value": "1629409495",
            "sourceTool": "find_pharmacy",
            "metadata": {
                "pharmacyNpi": "1629409495",
                "name": "WALGREENS",
                "address": "1801 MONTGOMERY HWY",
                "city": "HOOVER",
                "state": "AL",
                "zip": "35244",
            },
        },
        {
            "label": "COSTCO PHARMACY - 3650 GALLERIA CIR, HOOVER",
            "value": "1043320740",
            "sourceTool": "find_pharmacy",
            "metadata": {
                "pharmacyNpi": "1043320740",
                "name": "COSTCO PHARMACY",
                "address": "3650 GALLERIA CIR",
                "city": "HOOVER",
                "state": "AL",
                "zip": "35244",
            },
        },
    ]
    context = _u65_context(drug_id=drug_id, drug_name=drug_name)
    context.update(
        {
            "requestIntent": "pricing",
            "pendingPharmacyZipCode": "35244",
            "lastResponseOptions": options,
            "optionHistory": {"find_pharmacy": options},
        }
    )
    return context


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


def test_u65_step_therapy_selection_then_price_requires_real_pharmacy():
    registry = MockFormularyRegistry()
    inner = DSPyAgenticWorkflow(
        registry=registry,
        intent_parser=StaticIntentParser(),
        tool_planner=EmptyToolPlanner(),
        response_synthesizer=EmptyResponseSynthesizer(),
        max_tool_rounds=4,
    )
    workflow = DrugCoverageGraphWorkflow(inner_workflow=inner, registry=registry)

    first = workflow.invoke(
        {
            "session_id": "lipitor-step-price",
            "question": "is step therapy required for lipitor?",
            "plan_name": "Blue Standardized Bronze",
            "benefit_year": 2026,
            "session_context": {},
        }
    )

    assert [call["tool"] for call in first["selected_tool_calls"]] == ["get_plans", "search_drugs"]
    assert first["selected_tool_calls"][1]["args"] == {"name": "lipitor", "serviceType": "U65"}
    assert all(call["tool"] != "find_pharmacy" for call in first["selected_tool_calls"])
    assert all(call["tool"] != "check_drug_coverage" for call in first["selected_tool_calls"])
    first_response = response_from_final_state(first, trace_id="lipitor-step-price")
    assert first_response.status == "needs_input"
    assert first_response.clarification_field == "drug_id"

    second = workflow.invoke(
        {
            "session_id": "lipitor-step-price",
            "question": "the 10 mg tablet",
            "plan_name": "Blue Standardized Bronze",
            "benefit_year": 2026,
            "session_context": first["session_context"],
        }
    )

    assert second["intent"] == "step_therapy"
    assert second["selected_tool_calls"] == [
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
    second_response = response_from_final_state(second, trace_id="lipitor-step-price")
    assert second_response.answer.startswith(
        "Lipitor Oral Tablet 10 MG: step therapy is not required"
    )
    assert "Tier:" not in second_response.answer

    third = workflow.invoke(
        {
            "session_id": "lipitor-step-price",
            "question": "what is the price?",
            "plan_name": "Blue Standardized Bronze",
            "benefit_year": 2026,
            "session_context": second["session_context"],
        }
    )

    assert third["intent"] == "pricing"
    assert third["selected_tool_calls"] == []
    assert "pharmacyNpi" not in third["session_context"]
    assert "coverageDefaultPharmacyNpi" not in third["session_context"]
    third_response = response_from_final_state(third, trace_id="lipitor-step-price")
    assert third_response.status == "needs_input"
    assert third_response.clarification_field == "zipcode"

    fourth = workflow.invoke(
        {
            "session_id": "lipitor-step-price",
            "question": "35244",
            "plan_name": "Blue Standardized Bronze",
            "benefit_year": 2026,
            "session_context": third["session_context"],
        }
    )

    assert fourth["intent"] == "pricing"
    assert fourth["selected_tool_calls"] == [
        {"tool": "find_pharmacy", "args": {"zipCode": "35244", "radius": 5}}
    ]
    fourth_response = response_from_final_state(fourth, trace_id="lipitor-step-price")
    assert fourth_response.status == "needs_input"
    assert fourth_response.clarification_field == "pharmacy_npi"

    fifth = workflow.invoke(
        {
            "session_id": "lipitor-step-price",
            "question": "use the first one",
            "plan_name": "Blue Standardized Bronze",
            "benefit_year": 2026,
            "session_context": fourth["session_context"],
        }
    )

    assert fifth["intent"] == "pricing"
    assert fifth["selected_tool_calls"] == [
        {
            "tool": "check_drug_coverage",
            "args": {
                "drugId": "00071-0155-23",
                "planCode": "EAKTQCCBR",
                "year": "2026",
                "serviceType": "U65",
                "pharmacyNpi": "1306704382",
            },
        }
    ]
    fifth_response = response_from_final_state(fifth, trace_id="lipitor-step-price")
    assert fifth_response.status == "ok"
    assert "Estimated post-deductible patient cost: $6.10" in fifth_response.answer


def test_at_least_25_user_examples_follow_expected_next_step():
    examples = [
        {
            "message": "Is Eliquis covered?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs"],
            "intent": "coverage",
            "status": "needs_input",
            "field": "drug_id",
        },
        {
            "message": "Is Metformin covered?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs", "check_drug_coverage"],
            "intent": "coverage",
            "status": "ok",
        },
        {
            "message": "Is Metformin covered, and what tier is it?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs", "check_drug_coverage"],
            "intent": "coverage",
            "status": "ok",
        },
        {
            "message": "What tier is Eliquis?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs"],
            "intent": "tier",
            "status": "needs_input",
            "field": "drug_id",
        },
        {
            "message": "Does Ozempic require prior authorization?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs", "check_drug_coverage"],
            "intent": "prior_authorization",
            "status": "ok",
        },
        {
            "message": "Is there any step therapy requirement for Lipitor?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs"],
            "intent": "step_therapy",
            "status": "needs_input",
            "field": "drug_id",
        },
        {
            "message": "Does my plan have a quantity limit for Ozempic?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs", "check_drug_coverage"],
            "intent": "quantity_limit",
            "status": "ok",
        },
        {
            "message": "How much will I pay for Ozempic?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs"],
            "intent": "pricing",
            "status": "needs_input",
            "field": "zipcode",
        },
        {
            "message": "How much is metformin at CVS in 35244?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs", "find_pharmacy"],
            "intent": "pricing",
            "status": "needs_input",
            "field": "pharmacy_npi",
        },
        {
            "message": "Check the price of Eliquis at Walgreens near me.",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs"],
            "intent": "pricing",
            "status": "needs_input",
            "field": "drug_id",
        },
        {
            "message": "Compare Lipitor 10 mg prices at CVS and Walgreens in 35244",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs", "find_pharmacy", "find_pharmacy"],
            "intent": "pricing",
            "status": "needs_input",
            "field": "pharmacy_npi",
        },
        {
            "message": "Compare the price of Jardiance at CVS and Walgreens.",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs"],
            "intent": "pricing",
            "status": "needs_input",
            "field": "drug_id",
        },
        {
            "message": "Is Jardiance 10 mg covered?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs", "check_drug_coverage"],
            "intent": "coverage",
            "status": "ok",
        },
        {
            "message": "What about Jardiance 25 mg?",
            "context": _u65_context(drug_id="00597-0152-30", drug_name="JARDIANCE"),
            "tools": ["search_drugs", "check_drug_coverage"],
            "intent": "coverage",
            "status": "ok",
        },
        {
            "message": "I meant Eliquis 5 mg, not 2.5 mg.",
            "context": _u65_context(drug_id="00003-0894-21", drug_name="ELIQUIS"),
            "tools": ["search_drugs", "check_drug_coverage"],
            "intent": "coverage",
            "status": "ok",
        },
        {
            "message": "Check Metformin also.",
            "context": _u65_context(drug_id="00003-0893-21", drug_name="ELIQUIS", pharmacy_npi="1043320740"),
            "tools": ["search_drugs", "check_drug_coverage"],
            "intent": "coverage",
            "status": "ok",
        },
        {
            "message": "How much will it cost at the pharmacy I selected earlier?",
            "context": _u65_context(drug_id="62756-0142-01", drug_name="METFORMIN HCL", pharmacy_npi="1043320740"),
            "tools": ["check_drug_coverage"],
            "intent": "pricing",
            "status": "ok",
        },
        {
            "message": "check it at a different pharmacy",
            "context": _u65_context(drug_id="62756-0142-01", drug_name="METFORMIN HCL", pharmacy_npi="1043320740"),
            "tools": [],
            "intent": "coverage",
            "status": "needs_input",
            "field": "zipcode",
        },
        {
            "message": "check it at a different pharmacy near 35244",
            "context": _u65_context(drug_id="62756-0142-01", drug_name="METFORMIN HCL", pharmacy_npi="1043320740"),
            "tools": ["find_pharmacy"],
            "intent": "coverage",
            "status": "needs_input",
            "field": "pharmacy_npi",
        },
        {
            "message": "check Adderall at Walgreens 35244 instead",
            "context": _u65_context(drug_id="00003-0893-21", drug_name="ELIQUIS", pharmacy_npi="1043320740"),
            "tools": ["search_drugs", "find_pharmacy"],
            "intent": "coverage",
            "status": "needs_input",
            "field": "drug_id",
        },
        {
            "message": "Is Eliquis 5 mg covered?",
            "plan_name": "Blue Advantage Complete",
            "tools": ["get_plans", "search_drugs", "check_drug_coverage"],
            "intent": "coverage",
            "status": "ok",
        },
        {
            "message": "How much is Eliquis?",
            "plan_name": "Blue Advantage Complete",
            "tools": ["get_plans"],
            "intent": "pricing",
            "status": "unsupported",
        },
        {
            "message": "What tier is Eliquis?",
            "plan_name": "Blue Advantage Complete",
            "tools": ["get_plans", "search_drugs"],
            "intent": "tier",
            "status": "needs_input",
            "field": "drug_id",
        },
        {
            "message": "What does prior authorization mean?",
            "tools": [],
            "intent": "explain_term",
            "status": "ok",
        },
        {
            "message": "Does Lipitor 10 mg need prior auth at Walgreens in 35244?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs", "check_drug_coverage"],
            "intent": "prior_authorization",
            "status": "ok",
        },
        {
            "message": "Which nearby pharmacy has the lowest price for Metformin?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs"],
            "intent": "pricing",
            "status": "needs_input",
            "field": "zipcode",
        },
        {
            "message": "Are Lipitor 10 mg and Metformin 500 mg covered?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs", "search_drugs", "check_drug_coverage", "check_drug_coverage"],
            "intent": "coverage",
            "status": "ok",
        },
        {
            "message": "Are Lipitor and Metformin covered?",
            "plan_name": "Blue Standardized Bronze",
            "tools": ["get_plans", "search_drugs", "search_drugs"],
            "intent": "coverage",
            "status": "needs_input",
            "field": "drug_id",
        },
    ]

    assert len(examples) >= 25
    for index, example in enumerate(examples, start=1):
        registry = MockFormularyRegistry()
        inner = DSPyAgenticWorkflow(
            registry=registry,
            intent_parser=StaticIntentParser(),
            tool_planner=EmptyToolPlanner(),
            response_synthesizer=EmptyResponseSynthesizer(),
            max_tool_rounds=4,
        )
        workflow = DrugCoverageGraphWorkflow(inner_workflow=inner, registry=registry)
        final_state = workflow.invoke(
            {
                "session_id": f"example-audit-{index}",
                "question": example["message"],
                "plan_name": example.get("plan_name"),
                "benefit_year": 2026,
                "session_context": dict(example.get("context") or {}),
            }
        )
        response = response_from_final_state(final_state, trace_id=f"example-audit-{index}")

        assert [call["tool"] for call in final_state["selected_tool_calls"]] == example["tools"], example["message"]
        assert final_state["intent"] == example["intent"], example["message"]
        assert response.status == example["status"], example["message"]
        if example.get("field"):
            assert response.clarification_field == example["field"], example["message"]
        assert all(
            "pharmacyNpi" not in (call.get("args") or {})
            for call in final_state["selected_tool_calls"]
            if str(final_state.get("service_type") or "").upper() == "O65"
        ), example["message"]


def test_at_least_50_more_user_examples_follow_expected_next_step():
    examples = [
        ("Is Lipitor 10 mg covered?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "coverage", "ok", None, "U65"),
        ("Is Lipitor covered?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs"], "coverage", "needs_input", "drug_id", "U65"),
        ("Is Adderall XR 10 mg covered?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "coverage", "ok", None, "U65"),
        ("Is Adderall 10 mg covered?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs"], "coverage", "needs_input", "drug_id", "U65"),
        ("Is Adderall covered?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs"], "coverage", "needs_input", "drug_id", "U65"),
        ("Does Jardiance 25 mg need prior authorization?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "prior_authorization", "ok", None, "U65"),
        ("Does Jardiance need PA?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs"], "prior_authorization", "needs_input", "drug_id", "U65"),
        ("PA required for Ozempic?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "prior_authorization", "ok", None, "U65"),
        ("Does Lipitor have ST?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs"], "step_therapy", "needs_input", "drug_id", "U65"),
        ("QL for Adderall 10 mg?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs"], "quantity_limit", "needs_input", "drug_id", "U65"),
        ("What tier is Metformin?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "tier", "ok", None, "U65"),
        ("What tier is Jardiance 25 mg?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "tier", "ok", None, "U65"),
        ("What tier is Ozempic?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "tier", "ok", None, "U65"),
        ("Does Ozempic injectable have restrictions?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "coverage", "ok", None, "U65"),
        ("Does the injectable form of Ozempic have any restrictions?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "coverage", "ok", None, "U65"),
        ("Coverage for Metformin", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "coverage", "ok", None, "U65"),
        ("Look up coverage for Jardiance 10 mg", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "coverage", "ok", None, "U65"),
        ("Can you check if Eliquis 2.5 mg is on formulary?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "check_drug_coverage"], "coverage", "ok", None, "U65"),
        ("Are Jardiance 10 mg and Ozempic covered?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "search_drugs", "check_drug_coverage", "check_drug_coverage"], "coverage", "ok", None, "U65"),
        ("Are Jardiance and Ozempic covered?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "search_drugs"], "coverage", "needs_input", "drug_id", "U65"),
        ("Are Eliquis 5 mg and Metformin covered?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "search_drugs", "check_drug_coverage", "check_drug_coverage"], "coverage", "ok", None, "U65"),
        ("Are Eliquis and Jardiance covered?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "search_drugs"], "coverage", "needs_input", "drug_id", "U65"),
        ("Does Jardiance 10 mg and Ozempic require prior authorization?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "search_drugs", "check_drug_coverage", "check_drug_coverage"], "prior_authorization", "ok", None, "U65"),
        ("Do Lipitor 10 mg and Metformin have quantity limits?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "search_drugs", "check_drug_coverage", "check_drug_coverage"], "quantity_limit", "ok", None, "U65"),
        ("How much is Lipitor 10 mg?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs"], "pricing", "needs_input", "zipcode", "U65"),
        ("How much is Lipitor?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs"], "pricing", "needs_input", "drug_id", "U65"),
        ("How much is Adderall XR 10 mg?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs"], "pricing", "needs_input", "zipcode", "U65"),
        ("How much are Lipitor 10 mg and Metformin 500 mg?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "search_drugs"], "pricing", "needs_input", "zipcode", "U65"),
        ("How much are Jardiance 10 mg and Ozempic?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "search_drugs"], "pricing", "needs_input", "zipcode", "U65"),
        ("How much is Ozempic at Walgreens in 35244?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "find_pharmacy"], "pricing", "needs_input", "pharmacy_npi", "U65"),
        ("How much is Lipitor 10 mg at Costco near 35244?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "find_pharmacy"], "pricing", "needs_input", "pharmacy_npi", "U65"),
        ("Check Ozempic price near ZIP 35124", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "find_pharmacy"], "pricing", "needs_input", "pharmacy_npi", "U65"),
        ("Compare Metformin prices at Costco and Walgreens in 35244", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "find_pharmacy", "find_pharmacy"], "pricing", "needs_input", "pharmacy_npi", "U65"),
        ("Compare Jardiance 10 mg prices at CVS and Walgreens in 35244", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "find_pharmacy", "find_pharmacy"], "pricing", "needs_input", "pharmacy_npi", "U65"),
        ("Which pharmacy is cheapest for Lipitor 10 mg near 35244?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "find_pharmacy"], "pricing", "needs_input", "pharmacy_npi", "U65"),
        ("Which pharmacy is cheapest for Eliquis near 35244?", "Blue Standardized Bronze", None, ["get_plans", "search_drugs", "find_pharmacy"], "pricing", "needs_input", "drug_id", "U65"),
        ("What is the price?", None, _u65_context(drug_id="00071-0155-23", drug_name="LIPITOR"), [], "pricing", "needs_input", "zipcode", "U65"),
        ("How much is it at Walgreens?", None, _u65_context(drug_id="00071-0155-23", drug_name="LIPITOR"), [], "pricing", "needs_input", "zipcode", "U65"),
        ("How much is it at Walgreens in 35244?", None, _u65_context(drug_id="00071-0155-23", drug_name="LIPITOR"), ["find_pharmacy"], "pricing", "needs_input", "pharmacy_npi", "U65"),
        ("use Walgreens", None, _u65_pharmacy_selection_context(drug_id="00071-0155-23", drug_name="LIPITOR"), ["check_drug_coverage"], "pricing", "ok", None, "U65"),
        ("use Costco pharmacy", None, _u65_pharmacy_selection_context(drug_id="62756-0142-01", drug_name="METFORMIN HCL"), ["check_drug_coverage"], "pricing", "ok", None, "U65"),
        ("Check Jardiance also", None, _u65_context(drug_id="62756-0142-01", drug_name="METFORMIN HCL", pharmacy_npi="1043320740"), ["search_drugs"], "coverage", "needs_input", "drug_id", "U65"),
        ("Check Jardiance 10 mg also", None, _u65_context(drug_id="62756-0142-01", drug_name="METFORMIN HCL", pharmacy_npi="1043320740"), ["search_drugs", "check_drug_coverage"], "coverage", "ok", None, "U65"),
        ("Now check Ozempic at a different pharmacy", None, _u65_context(drug_id="62756-0142-01", drug_name="METFORMIN HCL", pharmacy_npi="1043320740"), ["search_drugs"], "coverage", "needs_input", "zipcode", "U65"),
        ("Now check Ozempic at a different pharmacy in 35244", None, _u65_context(drug_id="62756-0142-01", drug_name="METFORMIN HCL", pharmacy_npi="1043320740"), ["search_drugs", "find_pharmacy"], "coverage", "needs_input", "pharmacy_npi", "U65"),
        ("My plan changed to Blue Value Gold. Check Metformin.", None, _u65_context(drug_id="62756-0142-01", drug_name="METFORMIN HCL"), ["get_plans"], "coverage", "needs_input", "plan_code", "U65"),
        ("Use my new Blue Advantage Complete plan for Eliquis 5 mg", None, _u65_context(drug_id="00003-0893-21", drug_name="ELIQUIS"), ["get_plans", "search_drugs", "check_drug_coverage"], "coverage", "ok", None, "O65"),
        ("Is Eliquis 5 mg covered?", "Blue Advantage Complete", None, ["get_plans", "search_drugs", "check_drug_coverage"], "coverage", "ok", None, "O65"),
        ("What tier is Ozempic?", "Blue Advantage Complete", None, ["get_plans", "search_drugs", "check_drug_coverage"], "tier", "ok", None, "O65"),
        ("Does Ozempic require prior authorization?", "Blue Advantage Complete", None, ["get_plans", "search_drugs", "check_drug_coverage"], "prior_authorization", "ok", None, "O65"),
        ("Does Ozempic have quantity limits?", "Blue Advantage Complete", None, ["get_plans", "search_drugs", "check_drug_coverage"], "quantity_limit", "ok", None, "O65"),
        ("Is Metformin covered?", "Blue Advantage Complete", None, ["get_plans", "search_drugs", "check_drug_coverage"], "coverage", "ok", None, "O65"),
        ("How much is Metformin?", "Blue Advantage Complete", None, ["get_plans"], "pricing", "unsupported", None, "O65"),
        ("Compare prices for Metformin at Costco and Walgreens", "Blue Advantage Complete", None, ["get_plans"], "pricing", "unsupported", None, "O65"),
    ]

    assert len(examples) >= 50
    for index, (message, plan_name, context, tools, intent, status, field, service_type) in enumerate(examples, start=1):
        registry = MockFormularyRegistry()
        inner = DSPyAgenticWorkflow(
            registry=registry,
            intent_parser=StaticIntentParser(),
            tool_planner=EmptyToolPlanner(),
            response_synthesizer=EmptyResponseSynthesizer(),
            max_tool_rounds=4,
        )
        workflow = DrugCoverageGraphWorkflow(inner_workflow=inner, registry=registry)
        final_state = workflow.invoke(
            {
                "session_id": f"more-example-audit-{index}",
                "question": message,
                "plan_name": plan_name,
                "benefit_year": 2026,
                "session_context": dict(context or {}),
            }
        )
        response = response_from_final_state(final_state, trace_id=f"more-example-audit-{index}")

        assert [call["tool"] for call in final_state["selected_tool_calls"]] == tools, message
        assert final_state["intent"] == intent, message
        assert response.status == status, message
        assert response.clarification_field == field, message
        assert str(final_state.get("service_type") or response.service_type or "").upper() == service_type, message
        if service_type == "O65":
            assert all(
                "pharmacyNpi" not in (call.get("args") or {})
                for call in final_state["selected_tool_calls"]
            ), message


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
