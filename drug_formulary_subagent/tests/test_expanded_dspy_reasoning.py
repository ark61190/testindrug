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
