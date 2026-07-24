from __future__ import annotations

import pytest

from drug_agent.models import DrugMention, ParsedRequest, QueryRequest
from drug_agent.service import DrugAgentService
from .fakes import FakeJavaMCP


class QueueInterpreter:
    def __init__(self, values):
        self._values = iter(values)

    def __call__(self, *_):
        return next(self._values)


def drug(name: str, strength: str | None = None) -> DrugMention:
    return DrugMention(name=name, strength=strength)


@pytest.mark.asyncio
async def test_plan_is_requested_then_stored_and_reused():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[drug("Lipitor")]),
        ParsedRequest(request_type="clarification_answer", intent="coverage"),
        ParsedRequest(request_type="clarification_answer", intent="tier"),
    ]))

    first = await service.handle(QueryRequest(session_id="plan-session", user_id="u", message="Is Lipitor covered under my insurance?"))
    assert first.status == "needs_input"
    assert first.pending_selection.kind == "plan"

    second = await service.handle(QueryRequest(session_id="plan-session", user_id="u", message="Blue Value Gold", plan_name="Blue Value Gold"))
    assert second.status == "completed"

    state = await service.sessions.load("plan-session")
    assert state["plan_code"] == "PLAN1"
    assert state["service_type"] == "U65"
    assert state["plan_user_confirmed"] is True
    assert len([c for c in mcp.calls if c[0] == "get_plans"]) == 1

    third = await service.handle(QueryRequest(session_id="plan-session", user_id="u", message="What tier is it?"))
    assert third.status == "completed"
    assert "Tier 2" in third.answer
    assert len([c for c in mcp.calls if c[0] == "get_plans"]) == 1
    assert len([c for c in mcp.calls if c[0] == "check_drug_coverage"]) == 1


@pytest.mark.asyncio
async def test_ambiguous_drug_selection_maps_and_stores_drug_id():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[drug("Jardiance")]),
        ParsedRequest(request_type="clarification_answer", intent="coverage", selected_option_numbers=[2]),
    ]))

    first = await service.handle(QueryRequest(session_id="drug-select", user_id="u", message="Is Jardiance covered?", plan_name="Gold"))
    assert first.pending_selection.kind == "drug"

    second = await service.handle(QueryRequest(session_id="drug-select", user_id="u", message="2"))
    assert second.status == "completed"
    state = await service.sessions.load("drug-select")
    assert state["active_drug_ids"] == ["11111-1111-25"]
    assert state["drugs"][0]["description"] == "Jardiance 25 mg tablet"
    assert "11111-1111-25" in state["drug_contexts"]


@pytest.mark.asyncio
async def test_coverage_only_uses_default_npi_without_pharmacy_tool_or_price_display():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[drug("Lipitor")]),
    ]), default_u65_pharmacy_npi="1234567890")

    response = await service.handle(QueryRequest(session_id="coverage-default", user_id="u", message="Is Lipitor covered?", plan_name="Gold"))
    assert response.status == "completed"
    assert not [c for c in mcp.calls if c[0] == "find_pharmacy"]
    coverage_call = [c for c in mcp.calls if c[0] == "check_drug_coverage"][0][1]
    assert coverage_call["pharmacyNpi"] == "1234567890"
    assert "$" not in response.answer
    assert "planPricing" not in response.results[0]


@pytest.mark.asyncio
async def test_full_coverage_details_are_stored_per_drug():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[drug("Jardiance", "10 mg")]),
    ]))
    await service.handle(QueryRequest(session_id="details", user_id="u", message="Jardiance 10 mg", plan_name="Gold"))
    state = await service.sessions.load("details")
    stored = state["drug_contexts"]["11111-1111-11"]["coverage"]
    assert stored["coverageDisplay"] == "Covered"
    assert stored["tierDescription"] == "Tier 3"
    assert stored["utilizationManagement"]["priorAuthorizationRequired"] is False
    assert stored["utilizationManagement"]["stepTherapyRequired"] is True
    assert stored["utilizationManagement"]["quantityLimitsApply"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("intent", "message", "expected"),
    [
        ("tier", "What tier is it?", "Tier 3"),
        ("prior_authorization", "Does it require prior authorization?", "is not required"),
        ("step_therapy", "Does it require step therapy?", "is required"),
        ("quantity_limit", "Does it have a quantity limit?", "no quantity limit"),
        ("restrictions", "What restrictions does it have?", "step therapy"),
    ],
)
async def test_mid_session_detail_questions_use_cached_coverage(intent, message, expected):
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[drug("Jardiance", "10 mg")]),
        ParsedRequest(request_type="modify_existing_request", intent=intent),
    ]))
    await service.handle(QueryRequest(session_id=f"cached-{intent}", user_id="u", message="Jardiance 10 mg", plan_name="Gold"))
    response = await service.handle(QueryRequest(session_id=f"cached-{intent}", user_id="u", message=message))
    assert response.status == "completed"
    assert expected.lower() in response.answer.lower()
    assert len([c for c in mcp.calls if c[0] == "check_drug_coverage"]) == 1
    assert len([c for c in mcp.calls if c[0] == "search_drugs"]) == 1


@pytest.mark.asyncio
async def test_mid_session_price_escalates_to_zip_pharmacy_then_stores_price():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[drug("Lipitor")]),
        ParsedRequest(request_type="modify_existing_request", intent="pricing"),
        ParsedRequest(request_type="clarification_answer", intent="pricing", zip_code="35244"),
        ParsedRequest(request_type="clarification_answer", intent="pricing", selected_option_numbers=[2]),
    ]))

    await service.handle(QueryRequest(session_id="price-flow", user_id="u", message="Is Lipitor covered?", plan_name="Gold"))
    price_request = await service.handle(QueryRequest(session_id="price-flow", user_id="u", message="How much will it cost?"))
    assert price_request.pending_selection.kind == "zip"

    pharmacy_list = await service.handle(QueryRequest(session_id="price-flow", user_id="u", message="35244"))
    assert pharmacy_list.pending_selection.kind == "pharmacy"

    final = await service.handle(QueryRequest(session_id="price-flow", user_id="u", message="2"))
    assert final.status == "completed"
    assert final.results[0]["pharmacyName"] == "Walgreens"
    assert final.results[0]["planPricing"]["postDeductable"]["totalPatientCost"] == "51.00"

    state = await service.sessions.load("price-flow")
    pricing = state["drug_contexts"]["55555-5555-10"]["pricing_by_pharmacy"]
    assert "0987654321" in pricing
    assert state["last_pharmacy_zip"] == "35244"


@pytest.mark.asyncio
async def test_new_drug_clears_active_drug_fields_but_keeps_plan():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[drug("Lipitor")]),
        ParsedRequest(request_type="new_request", intent="coverage", drugs=[drug("Lisinopril")]),
    ]))
    await service.handle(QueryRequest(session_id="new-drug", user_id="u", message="Lipitor", plan_name="Gold"))
    second = await service.handle(QueryRequest(session_id="new-drug", user_id="u", message="Now check Lisinopril"))
    state = await service.sessions.load("new-drug")
    assert second.status == "completed"
    assert state["active_drug_ids"] == ["66666-6666-10"]
    assert state["plan_code"] == "PLAN1"
    assert len([c for c in mcp.calls if c[0] == "get_plans"]) == 1
    assert "55555-5555-10" in state["drug_contexts"]  # historical context retained


@pytest.mark.asyncio
async def test_pharmacy_change_clears_only_pricing_and_preserves_coverage():
    mcp = FakeJavaMCP("U65")
    service = DrugAgentService(mcp, interpreter=QueueInterpreter([
        ParsedRequest(intent="coverage", drugs=[drug("Lipitor")]),
        ParsedRequest(request_type="modify_existing_request", intent="pricing", pharmacy_names=["CVS"], zip_code="35244"),
        ParsedRequest(request_type="modify_existing_request", intent="pricing", pharmacy_names=["Walgreens"]),
    ]))
    await service.handle(QueryRequest(session_id="pharmacy-change", user_id="u", message="Lipitor", plan_name="Gold"))
    await service.handle(QueryRequest(session_id="pharmacy-change", user_id="u", message="Price at CVS 35244"))
    final = await service.handle(QueryRequest(session_id="pharmacy-change", user_id="u", message="Try Walgreens instead"))
    state = await service.sessions.load("pharmacy-change")
    context = state["drug_contexts"]["55555-5555-10"]
    assert final.status == "completed"
    assert final.results[0]["pharmacyName"] == "Walgreens"
    assert context["coverage"]["coverageDisplay"] == "Covered"
    assert set(context["pricing_by_pharmacy"]) == {"0987654321"}
