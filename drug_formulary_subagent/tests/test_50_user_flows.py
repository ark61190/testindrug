from __future__ import annotations

from dataclasses import dataclass
import pytest

from drug_agent.models import DrugMention, ParsedRequest, QueryRequest
from drug_agent.service import DrugAgentService
from .fakes import FakeJavaMCP


class FixedInterpreter:
    def __init__(self, parsed: ParsedRequest):
        self.parsed = parsed

    def __call__(self, *_):
        return self.parsed


class QueueInterpreter:
    def __init__(self, parsed_requests: list[ParsedRequest]):
        self.items = iter(parsed_requests)

    def __call__(self, *_):
        return next(self.items)


@dataclass(frozen=True)
class Flow:
    name: str
    message: str
    parsed: ParsedRequest
    service_type: str = "U65"
    plan_name: str | None = "Blue Value Gold"
    expected_status: str = "completed"
    pending_kind: str | None = None
    coverage_calls: int = 1
    pharmacy_calls: int = 0
    expected_intent: str | None = None
    radius: int | None = None
    fail_tool: str | None = None


def d(name: str, strength: str | None = None, form: str | None = None) -> DrugMention:
    return DrugMention(name=name, strength=strength, form=form)


ONE_TURN_FLOWS = [
    Flow("01_u65_jardiance_10_cvs", "Is Jardiance 10 mg covered at CVS near 35244?", ParsedRequest(intent="coverage", drugs=[d("Jardiance", "10 mg")], pharmacy_names=["CVS"], zip_code="35244")),
    Flow("02_u65_jardiance_25_walgreens", "What tier is Jardiance 25 mg at Walgreens 35244?", ParsedRequest(intent="tier", drugs=[d("Jardiance", "25 mg")], pharmacy_names=["Walgreens"], zip_code="35244"), expected_intent="tier"),
    Flow("03_u65_jardiance_without_dose", "Is Jardiance covered?", ParsedRequest(intent="coverage", drugs=[d("Jardiance")]), expected_status="needs_input", pending_kind="drug", coverage_calls=0, pharmacy_calls=0),
    Flow("04_u65_eliquis_5_cvs", "How much is Eliquis 5 mg at CVS 35244?", ParsedRequest(intent="pricing", drugs=[d("Eliquis", "5 mg")], pharmacy_names=["CVS"], zip_code="35244"), expected_intent="pricing", pharmacy_calls=1),
    Flow("05_u65_eliquis_without_dose", "Check Eliquis coverage", ParsedRequest(intent="coverage", drugs=[d("Eliquis")]), expected_status="needs_input", pending_kind="drug", coverage_calls=0, pharmacy_calls=0),
    Flow("06_u65_metformin_500_publix", "Metformin 500 mg at Publix near 35244", ParsedRequest(intent="pricing", drugs=[d("Metformin", "500 mg")], pharmacy_names=["Publix"], zip_code="35244"), pharmacy_calls=1),
    Flow("07_u65_metformin_1000_cvs", "Metformin 1000 mg at CVS 35244", ParsedRequest(intent="coverage", drugs=[d("Metformin", "1000 mg")], pharmacy_names=["CVS"], zip_code="35244")),
    Flow("08_u65_ozempic_half_mg", "Does Ozempic 0.5 mg require approval at Walgreens 35244?", ParsedRequest(intent="prior_authorization", drugs=[d("Ozempic", "0.5 mg", "injection")], pharmacy_names=["Walgreens"], zip_code="35244")),
    Flow("09_u65_single_result_lipitor_no_dose", "Is Lipitor covered at CVS 35244?", ParsedRequest(intent="coverage", drugs=[d("Lipitor")], pharmacy_names=["CVS"], zip_code="35244")),
    Flow("10_u65_single_result_lisinopril_no_dose", "Check Lisinopril at Walgreens 35244", ParsedRequest(intent="coverage", drugs=[d("Lisinopril")], pharmacy_names=["Walgreens"], zip_code="35244")),
    Flow("11_two_drugs_two_pharmacies", "Compare Jardiance 10 mg and Eliquis 5 mg at CVS and Walgreens, 35244", ParsedRequest(intent="pricing", drugs=[d("Jardiance", "10 mg"), d("Eliquis", "5 mg")], pharmacy_names=["CVS", "Walgreens"], zip_code="35244"), coverage_calls=4, pharmacy_calls=1),
    Flow("12_three_drugs_three_pharmacies", "Compare Jardiance 10 mg, Eliquis 5 mg, and Lipitor 10 mg at CVS, Walgreens, and Publix 35244", ParsedRequest(intent="pricing", drugs=[d("Jardiance", "10 mg"), d("Eliquis", "5 mg"), d("Lipitor", "10 mg")], pharmacy_names=["CVS", "Walgreens", "Publix"], zip_code="35244"), coverage_calls=9, pharmacy_calls=1),
    Flow("13_two_drugs_one_pharmacy", "Check Jardiance 25 mg and Metformin 500 mg at CVS 35244", ParsedRequest(intent="coverage", drugs=[d("Jardiance", "25 mg"), d("Metformin", "500 mg")], pharmacy_names=["CVS"], zip_code="35244"), coverage_calls=2),
    Flow("14_one_drug_all_pharmacies", "Which pharmacy is cheapest for Eliquis 5 mg near 35244?", ParsedRequest(intent="pricing", drugs=[d("Eliquis", "5 mg")], zip_code="35244", asks_for_all_pharmacies=True), coverage_calls=3, pharmacy_calls=1),
    Flow("15_u65_missing_zip", "How much is Jardiance 10 mg at CVS?", ParsedRequest(intent="pricing", drugs=[d("Jardiance", "10 mg")], pharmacy_names=["CVS"]), expected_status="needs_input", pending_kind="zip", coverage_calls=0, pharmacy_calls=0),
    Flow("16_u65_zip_without_pharmacy_selection", "Check Jardiance 10 mg near 35244", ParsedRequest(intent="coverage", drugs=[d("Jardiance", "10 mg")], zip_code="35244"), expected_status="completed", coverage_calls=1, pharmacy_calls=0),
    Flow("17_o65_exact_dose", "Is Jardiance 10 mg covered?", ParsedRequest(intent="coverage", drugs=[d("Jardiance", "10 mg")]), service_type="O65", pharmacy_calls=0),
    Flow("18_o65_ambiguous_no_dose", "Is Metformin covered?", ParsedRequest(intent="coverage", drugs=[d("Metformin")]), service_type="O65", expected_status="needs_input", pending_kind="drug", coverage_calls=0, pharmacy_calls=0),
    Flow("19_o65_single_result_no_dose", "What tier is Lipitor?", ParsedRequest(intent="tier", drugs=[d("Lipitor")]), service_type="O65", pharmacy_calls=0),
    Flow("20_o65_two_drugs", "Check Jardiance 25 mg and Eliquis 5 mg", ParsedRequest(intent="coverage", drugs=[d("Jardiance", "25 mg"), d("Eliquis", "5 mg")]), service_type="O65", coverage_calls=2, pharmacy_calls=0),
    Flow("21_tier_request", "What tier is Jardiance 10 mg at CVS 35244?", ParsedRequest(intent="tier", drugs=[d("Jardiance", "10 mg")], pharmacy_names=["CVS"], zip_code="35244"), expected_intent="tier"),
    Flow("22_prior_authorization_request", "Does Ozempic 1 mg need prior authorization at CVS 35244?", ParsedRequest(intent="prior_authorization", drugs=[d("Ozempic", "1 mg")], pharmacy_names=["CVS"], zip_code="35244")),
    Flow("23_step_therapy_request", "Does Jardiance 10 mg require step therapy at Walgreens 35244?", ParsedRequest(intent="step_therapy", drugs=[d("Jardiance", "10 mg")], pharmacy_names=["Walgreens"], zip_code="35244")),
    Flow("24_quantity_limit_request", "Is there a quantity limit for Eliquis 5 mg at CVS 35244?", ParsedRequest(intent="quantity_limit", drugs=[d("Eliquis", "5 mg")], pharmacy_names=["CVS"], zip_code="35244")),
    Flow("25_restrictions_request", "Show all restrictions for Ozempic 0.25 mg at CVS 35244", ParsedRequest(intent="restrictions", drugs=[d("Ozempic", "0.25 mg")], pharmacy_names=["CVS"], zip_code="35244")),
    Flow("26_custom_radius", "Check Lipitor at CVS within 10 miles of 35244", ParsedRequest(intent="coverage", drugs=[d("Lipitor")], pharmacy_names=["CVS"], zip_code="35244", radius=10), radius=10),
    Flow("27_unknown_drug", "Is MadeupDrug covered?", ParsedRequest(intent="coverage", drugs=[d("MadeupDrug")]), service_type="O65", expected_status="needs_input", pending_kind="drug", coverage_calls=0, pharmacy_calls=0),
    Flow("28_missing_plan_name", "Is Lipitor covered?", ParsedRequest(intent="coverage", drugs=[d("Lipitor")]), service_type="O65", plan_name=None, expected_status="needs_input", pending_kind="plan", coverage_calls=0, pharmacy_calls=0),
    Flow("29_get_plans_failure", "Is Lipitor covered?", ParsedRequest(intent="coverage", drugs=[d("Lipitor")]), service_type="O65", expected_status="error", coverage_calls=0, pharmacy_calls=0, fail_tool="get_plans"),
    Flow("30_search_drugs_failure", "Is Lipitor covered?", ParsedRequest(intent="coverage", drugs=[d("Lipitor")]), service_type="O65", expected_status="error", coverage_calls=0, pharmacy_calls=0, fail_tool="search_drugs"),
    Flow("31_find_pharmacy_failure", "Price of Lipitor at CVS 35244", ParsedRequest(intent="pricing", drugs=[d("Lipitor")], pharmacy_names=["CVS"], zip_code="35244"), expected_status="error", coverage_calls=0, pharmacy_calls=1, fail_tool="find_pharmacy"),
    Flow("32_coverage_failure", "Lipitor at CVS 35244", ParsedRequest(intent="coverage", drugs=[d("Lipitor")], pharmacy_names=["CVS"], zip_code="35244"), expected_status="error", coverage_calls=1, pharmacy_calls=0, fail_tool="check_drug_coverage"),
    Flow("33_correction_as_new_drug", "I meant Jardiance 25 mg at CVS 35244", ParsedRequest(request_type="correction", intent="coverage", drugs=[d("Jardiance", "25 mg")], pharmacy_names=["CVS"], zip_code="35244")),
    Flow("34_multiple_dose_exact_matches", "Check Metformin 500 mg and Ozempic 1 mg at Walgreens 35244", ParsedRequest(intent="coverage", drugs=[d("Metformin", "500 mg"), d("Ozempic", "1 mg")], pharmacy_names=["Walgreens"], zip_code="35244"), coverage_calls=2),
    Flow("35_o65_pricing_request_no_npi", "How much will I pay for Jardiance 10 mg?", ParsedRequest(intent="pricing", drugs=[d("Jardiance", "10 mg")]), service_type="O65", pharmacy_calls=0),
]


@pytest.mark.parametrize("flow", ONE_TURN_FLOWS, ids=lambda f: f.name)
@pytest.mark.asyncio
async def test_one_turn_user_flow_matrix(flow: Flow):
    mcp = FakeJavaMCP(flow.service_type, fail_tool=flow.fail_tool)
    service = DrugAgentService(mcp, interpreter=FixedInterpreter(flow.parsed))
    response = await service.handle(
        QueryRequest(
            session_id=f"session-{flow.name}",
            user_id="member-1",
            message=flow.message,
            plan_name=flow.plan_name,
            year="2026",
        )
    )

    assert response.status == flow.expected_status
    if flow.expected_intent:
        assert response.intent == flow.expected_intent
    if flow.pending_kind:
        assert response.pending_selection is not None
        assert response.pending_selection.kind == flow.pending_kind

    coverage = [args for name, args in mcp.calls if name == "check_drug_coverage"]
    pharmacies = [args for name, args in mcp.calls if name == "find_pharmacy"]
    assert len(coverage) == flow.coverage_calls
    assert len(pharmacies) == flow.pharmacy_calls

    if flow.service_type == "O65":
        assert all("pharmacyNpi" not in args for args in coverage)
    if flow.radius is not None and pharmacies:
        assert pharmacies[0]["radius"] == flow.radius


@pytest.mark.asyncio
async def test_36_ambiguous_drug_then_select_option_o65():
    mcp = FakeJavaMCP("O65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[d("Metformin")]),
        ParsedRequest(request_type="clarification_answer", intent="coverage", selected_option_numbers=[2]),
    ]))
    first = await service.handle(QueryRequest(session_id="s36", user_id="u", message="Is Metformin covered?", plan_name="Gold"))
    second = await service.handle(QueryRequest(session_id="s36", user_id="u", message="2", plan_name="Gold"))
    assert first.pending_selection.kind == "drug"
    assert second.status == "completed"
    assert [c[1]["drugId"] for c in mcp.calls if c[0] == "check_drug_coverage"] == ["33333-3333-34"]


@pytest.mark.asyncio
async def test_37_zip_reply_then_pharmacy_selection_then_coverage():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="pricing", drugs=[d("Lipitor")]),
        ParsedRequest(request_type="clarification_answer", intent="pricing", zip_code="35244"),
        ParsedRequest(request_type="clarification_answer", intent="pricing", selected_option_numbers=[1]),
    ]))
    a = await service.handle(QueryRequest(session_id="s37", user_id="u", message="Price of Lipitor", plan_name="Gold"))
    b = await service.handle(QueryRequest(session_id="s37", user_id="u", message="35244", plan_name="Gold"))
    c = await service.handle(QueryRequest(session_id="s37", user_id="u", message="1", plan_name="Gold"))
    assert a.pending_selection.kind == "zip"
    assert b.pending_selection.kind == "pharmacy"
    assert c.status == "completed" and len(c.results) == 1


@pytest.mark.asyncio
async def test_38_select_multiple_pharmacies_by_numbers():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="pricing", drugs=[d("Lipitor")], zip_code="35244"),
        ParsedRequest(request_type="clarification_answer", intent="pricing", selected_option_numbers=[1, 2]),
    ]))
    first = await service.handle(QueryRequest(session_id="s38", user_id="u", message="Compare Lipitor near 35244", plan_name="Gold"))
    second = await service.handle(QueryRequest(session_id="s38", user_id="u", message="1 and 2", plan_name="Gold"))
    assert first.pending_selection.kind == "pharmacy"
    assert second.status == "completed" and len(second.results) == 2


@pytest.mark.asyncio
async def test_39_add_new_drug_reuses_confirmed_pharmacy():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="pricing", drugs=[d("Lipitor")], pharmacy_names=["CVS"], zip_code="35244"),
        ParsedRequest(request_type="extend_existing_request", intent="coverage", drugs=[d("Lisinopril")]),
    ]))
    await service.handle(QueryRequest(session_id="s39", user_id="u", message="Lipitor at CVS 35244", plan_name="Gold"))
    second = await service.handle(QueryRequest(session_id="s39", user_id="u", message="Check Lisinopril also", plan_name="Gold"))
    assert second.status == "completed"
    assert len([c for c in mcp.calls if c[0] == "find_pharmacy"]) == 1
    assert {r["requestedDrugName"] for r in second.results} == {"Lipitor", "Lisinopril"}


@pytest.mark.asyncio
async def test_40_change_pharmacy_reuses_drug_and_plan():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="pricing", drugs=[d("Lipitor")], pharmacy_names=["CVS"], zip_code="35244"),
        ParsedRequest(request_type="modify_existing_request", intent="pricing", pharmacy_names=["Walgreens"]),
    ]))
    await service.handle(QueryRequest(session_id="s40", user_id="u", message="Lipitor at CVS 35244", plan_name="Gold"))
    second = await service.handle(QueryRequest(session_id="s40", user_id="u", message="Try Walgreens instead", plan_name="Gold"))
    assert second.status == "completed"
    assert second.results[0]["pharmacyName"] == "Walgreens"
    assert len([c for c in mcp.calls if c[0] == "get_plans"]) == 1


@pytest.mark.asyncio
async def test_41_change_dose_invalidates_old_drug_result():
    mcp = FakeJavaMCP("O65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[d("Jardiance", "10 mg")]),
        ParsedRequest(request_type="correction", intent="coverage", drugs=[d("Jardiance", "25 mg")]),
    ]))
    await service.handle(QueryRequest(session_id="s41", user_id="u", message="Jardiance 10 mg", plan_name="Gold"))
    second = await service.handle(QueryRequest(session_id="s41", user_id="u", message="I meant 25 mg", plan_name="Gold"))
    assert second.status == "completed"
    assert second.results[0]["drugDescription"] == "Jardiance 25 mg tablet"


@pytest.mark.asyncio
async def test_42_change_plan_forces_new_plan_lookup():
    mcp = FakeJavaMCP("O65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[d("Lipitor")]),
        ParsedRequest(request_type="modify_existing_request", intent="coverage"),
    ]))
    await service.handle(QueryRequest(session_id="s42", user_id="u", message="Lipitor", plan_name="Gold A"))
    second = await service.handle(QueryRequest(session_id="s42", user_id="u", message="Use Gold B", plan_name="Gold B"))
    assert second.status == "completed"
    assert len([c for c in mcp.calls if c[0] == "get_plans"]) == 2


@pytest.mark.asyncio
async def test_43_general_prior_authorization_explanation_uses_no_tools():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=FixedInterpreter(ParsedRequest(request_type="related_general_question", intent="explain_term")))
    response = await service.handle(QueryRequest(session_id="s43", user_id="u", message="What does prior authorization mean?"))
    assert response.status == "completed"
    assert "approval" in response.answer.lower()
    assert mcp.calls == []


@pytest.mark.asyncio
async def test_44_grouped_multi_drug_ambiguity_waits_for_all_choices():
    mcp = FakeJavaMCP("O65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[d("Jardiance"), d("Eliquis")]),
        ParsedRequest(request_type="clarification_answer", intent="coverage", selected_option_numbers=[1, 2]),
    ]))
    first = await service.handle(QueryRequest(session_id="s44", user_id="u", message="Check Jardiance and Eliquis", plan_name="Gold"))
    assert first.status == "needs_input" and len(first.pending_selection.groups) == 2
    assert not [c for c in mcp.calls if c[0] == "check_drug_coverage"]
    second = await service.handle(QueryRequest(session_id="s44", user_id="u", message="Jardiance 1 and Eliquis 2", plan_name="Gold"))
    assert second.status == "completed" and len(second.results) == 2


@pytest.mark.asyncio
async def test_45_combined_drug_choices_and_zip_are_reused():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="pricing", drugs=[d("Jardiance"), d("Eliquis")]),
        ParsedRequest(request_type="clarification_answer", intent="pricing", selected_option_numbers=[1, 2], zip_code="35244"),
        ParsedRequest(request_type="clarification_answer", intent="pricing", selected_option_numbers=[1]),
    ]))
    await service.handle(QueryRequest(session_id="s45", user_id="u", message="Check Jardiance and Eliquis", plan_name="Gold"))
    second = await service.handle(QueryRequest(session_id="s45", user_id="u", message="options 1 and 2, ZIP 35244", plan_name="Gold"))
    assert second.pending_selection.kind == "pharmacy"
    third = await service.handle(QueryRequest(session_id="s45", user_id="u", message="1", plan_name="Gold"))
    assert third.status == "completed" and len(third.results) == 2


@pytest.mark.asyncio
async def test_46_multi_pharmacy_prices_are_distinct():
    mcp = FakeJavaMCP("U65")
    parsed = ParsedRequest(intent="pricing", drugs=[d("Lipitor")], pharmacy_names=["CVS", "Walgreens", "Publix"], zip_code="35244")
    response = await DrugAgentService(mcp, interpreter=FixedInterpreter(parsed)).handle(QueryRequest(session_id="s46", user_id="u", message="Compare", plan_name="Gold"))
    prices = {r["pharmacyName"]: r["planPricing"]["postDeductable"]["totalPatientCost"] for r in response.results}
    assert prices == {"CVS Pharmacy": "45.00", "Walgreens": "51.00", "Publix Pharmacy": "43.00"}


@pytest.mark.asyncio
async def test_47_multi_drug_partial_business_result_is_preserved():
    mcp = FakeJavaMCP("U65")
    parsed = ParsedRequest(intent="coverage", drugs=[d("Lipitor"), d("Ozempic", "0.5 mg")], pharmacy_names=["CVS"], zip_code="35244")
    response = await DrugAgentService(mcp, interpreter=FixedInterpreter(parsed)).handle(QueryRequest(session_id="s47", user_id="u", message="Check both", plan_name="Gold"))
    assert response.status == "completed"
    assert {r["coverageDisplay"] for r in response.results} == {"Covered", "Not covered"}


@pytest.mark.asyncio
async def test_48_o65_multi_drug_never_calls_find_pharmacy():
    mcp = FakeJavaMCP("O65")
    parsed = ParsedRequest(intent="coverage", drugs=[d("Jardiance", "10 mg"), d("Eliquis", "5 mg"), d("Lipitor")], zip_code="35244", pharmacy_names=["CVS", "Walgreens"])
    response = await DrugAgentService(mcp, interpreter=FixedInterpreter(parsed)).handle(QueryRequest(session_id="s48", user_id="u", message="Check all", plan_name="Medicare"))
    assert response.status == "completed" and len(response.results) == 3
    assert not [c for c in mcp.calls if c[0] == "find_pharmacy"]


@pytest.mark.asyncio
async def test_49_response_never_exposes_internal_ids():
    mcp = FakeJavaMCP("U65")
    parsed = ParsedRequest(intent="coverage", drugs=[d("Lipitor")], pharmacy_names=["CVS"], zip_code="35244")
    response = await DrugAgentService(mcp, interpreter=FixedInterpreter(parsed)).handle(QueryRequest(session_id="s49", user_id="u", message="Check", plan_name="Gold"))
    assert "55555-5555-10" not in response.answer
    assert "1234567890" not in response.answer
    assert "PLAN1" not in response.answer


@pytest.mark.asyncio
async def test_50_remove_drug_from_active_multi_drug_request():
    mcp = FakeJavaMCP("O65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[d("Lipitor"), d("Lisinopril")]),
        ParsedRequest(request_type="modify_existing_request", intent="coverage", remove_drugs=["Lipitor"]),
    ]))
    await service.handle(QueryRequest(session_id="s50", user_id="u", message="Check Lipitor and Lisinopril", plan_name="Gold"))
    second = await service.handle(QueryRequest(session_id="s50", user_id="u", message="Remove Lipitor", plan_name="Gold"))
    assert second.status == "completed"
    assert [r["requestedDrugName"] for r in second.results] == ["Lisinopril"]
