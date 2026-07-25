import json

from drug_agent.dspy_modules import (
    ClarificationGenerator,
    ErrorRecoveryAdvisor,
    RequestInterpreter,
    ToolPlanAdvisor,
)


CATALOG = {
    "tools": [
        {
            "name": "search_drugs",
            "inputSchema": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "serviceType": {"type": "string"}},
                "required": ["name", "serviceType"],
                "additionalProperties": False,
            },
        },
        {
            "name": "check_drug_coverage",
            "inputSchema": {
                "type": "object",
                "properties": {"drugId": {"type": "string"}, "planCode": {"type": "string"}},
                "required": ["drugId", "planCode"],
                "additionalProperties": False,
            },
        },
    ]
}


def test_tool_plan_validator_keeps_only_advertised_schema_valid_steps():
    raw = {
        "steps": [
            {"tool": "search_drugs", "arguments": {"name": "Lipitor", "serviceType": "U65"}, "depends_on": []},
            {"tool": "invented_tool", "arguments": {}, "depends_on": []},
            {"tool": "search_drugs", "arguments": {"name": "Lipitor", "serviceType": "U65", "bad": 1}, "depends_on": []},
            {"tool": "check_drug_coverage", "arguments": {"drugId": "$drugIdFrom:0", "planCode": "P1"}, "depends_on": [0]},
        ]
    }
    validated = ToolPlanAdvisor.validate(raw, CATALOG)
    assert [s["tool"] for s in validated["steps"]] == ["search_drugs", "check_drug_coverage"]


def test_tool_plan_validator_rejects_forward_dependency():
    raw = {"steps": [{"tool": "search_drugs", "arguments": {"name": "Lipitor", "serviceType": "U65"}, "depends_on": [1]}]}
    assert ToolPlanAdvisor.validate(raw, CATALOG) == {"steps": []}


def test_tool_plan_validator_rejects_missing_required_argument():
    raw = {"steps": [{"tool": "search_drugs", "arguments": {"name": "Lipitor"}, "depends_on": []}]}
    assert ToolPlanAdvisor.validate(raw, CATALOG) == {"steps": []}


def test_clarification_fallback_never_exposes_option_values_without_llm():
    generator = ClarificationGenerator()
    pending = {
        "kind": "drug",
        "prompt": "Choose 1 or 2",
        "groups": {"Lipitor": [{"label": "Lipitor 10 mg", "value": "SECRET_DRUG_ID"}]},
    }
    assert generator("which one", pending, "Choose 1 or 2") == "Choose 1 or 2"


def test_error_recovery_defaults_to_fail_safely_without_llm():
    assert ErrorRecoveryAdvisor().advise("search_drugs", {"message": "timeout"}) == {"action": "fail_safely"}


def test_rule_fallback_remains_available_when_dspy_is_disabled():
    parsed = RequestInterpreter()("Show me the coverage results for Lipitor", {})
    assert parsed.intent == "coverage"
    assert [d.name for d in parsed.drugs] == ["Lipitor"]

import pytest

from drug_agent.models import DrugMention, ParsedRequest, QueryRequest
from drug_agent.service import DrugAgentService
from .fakes import FakeJavaMCP


class FixedParsedInterpreter:
    def __init__(self, parsed):
        self.parsed = parsed

    def __call__(self, *_args):
        return self.parsed


class RecordingSynthesizer:
    def __init__(self):
        self.calls = []

    def __call__(self, message, results, hints):
        self.calls.append({"message": message, "results": results, "hints": hints})
        return "grounded answer"


@pytest.mark.asyncio
async def test_general_response_synthesizer_receives_original_message_and_java_hints():
    mcp = FakeJavaMCP("U65")
    synthesizer = RecordingSynthesizer()
    parsed = ParsedRequest(
        intent="coverage",
        drugs=[DrugMention(name="Lipitor", strength="10 mg")],
    )
    service = DrugAgentService(
        mcp,
        interpreter=FixedParsedInterpreter(parsed),
        synthesizer=synthesizer,
    )

    message = "Is Lipitor covered under my plan?"
    response = await service.handle(
        QueryRequest(
            session_id="response-context-1",
            user_id="u",
            message=message,
            plan_name="Blue Value Gold",
            year="2026",
        )
    )

    assert response.status == "completed"
    assert response.answer == "grounded answer"
    assert len(synthesizer.calls) == 1
    call = synthesizer.calls[0]
    assert call["message"] == message
    assert call["hints"] == [
        "Never show internal IDs.",
        "Include disclaimer.",
        "Only report MCP facts.",
    ]
    assert call["results"] == response.results


@pytest.mark.asyncio
async def test_cached_coverage_response_synthesizer_receives_latest_followup_message_and_hints():
    mcp = FakeJavaMCP("U65")
    synthesizer = RecordingSynthesizer()

    first = ParsedRequest(
        intent="coverage",
        drugs=[DrugMention(name="Lipitor", strength="10 mg")],
    )
    service = DrugAgentService(
        mcp,
        interpreter=FixedParsedInterpreter(first),
        synthesizer=synthesizer,
    )
    await service.handle(
        QueryRequest(
            session_id="response-context-2",
            user_id="u",
            message="Is Lipitor covered?",
            plan_name="Blue Value Gold",
            year="2026",
        )
    )

    service.interpreter = FixedParsedInterpreter(ParsedRequest(intent="coverage", drugs=[]))
    followup = "Can you explain that coverage result again?"
    response = await service.handle(
        QueryRequest(
            session_id="response-context-2",
            user_id="u",
            message=followup,
            plan_name="Blue Value Gold",
            year="2026",
        )
    )

    assert response.status == "completed"
    assert synthesizer.calls[-1]["message"] == followup
    assert synthesizer.calls[-1]["hints"] == [
        "Never show internal IDs.",
        "Include disclaimer.",
        "Only report MCP facts.",
    ]
