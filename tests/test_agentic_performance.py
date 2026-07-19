import json
from types import SimpleNamespace

import pytest

from app.agent.agentic_workflow import DSPyAgenticWorkflow
from app.config import get_settings
from app.tools.registry import ToolCapability


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _prediction(**kwargs):
    return SimpleNamespace(**kwargs)


class CountingRegistry:
    def __init__(self) -> None:
        self.list_definition_calls = 0
        self.capability_calls = 0
        self.invoked_calls = []

    def names(self):
        return ["search_drugs"]

    def list_definitions(self):
        self.list_definition_calls += 1
        return [{"name": "search_drugs", "description": "Search drugs", "inputSchema": {"type": "object"}}]

    def capabilities(self):
        self.capability_calls += 1
        return [ToolCapability(name="search_drugs", description="Search drugs")]

    def invoke_many(self, calls):
        self.invoked_calls.extend(calls)
        return []


class PharmacyChangeRegistry(CountingRegistry):
    def names(self):
        return ["search_drugs", "find_pharmacy", "check_drug_coverage"]

    def list_definitions(self):
        self.list_definition_calls += 1
        return [
            {"name": name, "description": name, "inputSchema": {"type": "object"}}
            for name in self.names()
        ]

    def capabilities(self):
        self.capability_calls += 1
        return [ToolCapability(name=name, description=name) for name in self.names()]


class OptionsRegistry(CountingRegistry):
    def invoke_many(self, calls):
        self.invoked_calls.extend(calls)
        options = [
            {"label": f"Option {index}", "value": str(index)}
            for index in range(1, 31)
        ]
        return [
            {
                "tool": "search_drugs",
                "args": calls[0]["args"] if calls else {},
                "success": True,
                "result": {
                    "found": True,
                    "totalFound": len(options),
                    "responseOptions": options,
                    "agent": {"responseOptions": options},
                },
            }
        ]


class StaticIntent:
    def forward(self, user_message, session_context):
        return _prediction(intent="general", confidence=1.0, rationale="test")


class FailingContextBuilder:
    def forward(self, *args, **kwargs):
        raise AssertionError("context builder should be disabled in fast mode")


class CountingContextBuilder:
    def __init__(self) -> None:
        self.calls = 0

    def forward(self, user_message, session_context, conversation_memory, semantic_memory, retrieved_context):
        self.calls += 1
        return _prediction(
            context_json=json.dumps(
                {
                    "user_message": user_message,
                    "session_context": json.loads(session_context or "{}"),
                    "conversation_memory": [],
                    "semantic_memory": {},
                    "retrieved_context": [],
                }
            )
        )


class NoToolPlanner:
    def forward(self, intent, context_json, capabilities_json):
        return _prediction(tool_plan_json=json.dumps({"calls": [], "done": True}))


class PlaceholderToolPlanner:
    def forward(self, intent, context_json, capabilities_json):
        return _prediction(
            tool_plan_json=json.dumps(
                {
                    "calls": [
                        {
                            "tool": "search_drugs",
                            "args": {
                                "name": "${session.drugName}",
                                "serviceType": "${serviceType}",
                            },
                        }
                    ],
                    "done": True,
                }
            )
        )


class StaleCoveragePlanner:
    def forward(self, intent, context_json, capabilities_json):
        return _prediction(
            tool_plan_json=json.dumps(
                {
                    "calls": [
                        {
                            "tool": "check_drug_coverage",
                            "args": {
                                "drugId": "00003-0893-21",
                                "planCode": "EAKS0CCBR",
                                "year": "2026",
                                "serviceType": "U65",
                                "pharmacyNpi": "1043320740",
                            },
                        }
                    ],
                    "done": True,
                }
            )
        )


class FailingExecutionPlanner:
    def forward(self, *args, **kwargs):
        raise AssertionError("execution planner should be disabled in fast mode")


class CountingExecutionPlanner:
    def __init__(self) -> None:
        self.calls = 0

    def forward(self, tool_plan_json, tool_results_json):
        self.calls += 1
        return _prediction(executable_plan_json=tool_plan_json)


class StaticResponse:
    def forward(self, user_message, context_json, tool_results_json, citations_json):
        return _prediction(
            answer="Done.",
            response_metadata_json=json.dumps({"suggested_next_steps": [], "response_options": []}),
        )


def test_fast_mode_skips_extra_dspy_calls_and_caches_capabilities(monkeypatch):
    monkeypatch.delenv("DSPY_CONTEXT_BUILDER_ENABLED", raising=False)
    monkeypatch.delenv("DSPY_EXECUTION_PLANNER_ENABLED", raising=False)
    monkeypatch.delenv("DSPY_CAPABILITY_CACHE_ENABLED", raising=False)
    get_settings.cache_clear()

    registry = CountingRegistry()
    workflow = DSPyAgenticWorkflow(
        registry=registry,
        intent_parser=StaticIntent(),
        context_builder=FailingContextBuilder(),
        tool_planner=NoToolPlanner(),
        execution_planner=FailingExecutionPlanner(),
        response_synthesizer=StaticResponse(),
    )

    first = workflow.invoke({"question": "hello", "session_context": {}})
    second = workflow.invoke({"question": "hello again", "session_context": {}})

    assert "context_assembly" in first["steps_executed"]
    assert "validated_tool_plan" in first["steps_executed"]
    assert second["answer"] == "Done."
    assert registry.list_definition_calls == 1
    assert registry.capability_calls == 1


def test_full_reasoning_flags_restore_context_and_execution_modules(monkeypatch):
    monkeypatch.setenv("DSPY_CONTEXT_BUILDER_ENABLED", "true")
    monkeypatch.setenv("DSPY_EXECUTION_PLANNER_ENABLED", "true")
    get_settings.cache_clear()

    context_builder = CountingContextBuilder()
    execution_planner = CountingExecutionPlanner()
    workflow = DSPyAgenticWorkflow(
        registry=CountingRegistry(),
        intent_parser=StaticIntent(),
        context_builder=context_builder,
        tool_planner=NoToolPlanner(),
        execution_planner=execution_planner,
        response_synthesizer=StaticResponse(),
    )

    state = workflow.invoke({"question": "hello", "session_context": {}})

    assert "dspy_context" in state["steps_executed"]
    assert "dspy_execution_planning" in state["steps_executed"]
    assert context_builder.calls >= 2
    assert execution_planner.calls == 1


def test_tool_argument_placeholders_resolve_from_session_without_execution_planner(monkeypatch):
    monkeypatch.delenv("DSPY_EXECUTION_PLANNER_ENABLED", raising=False)
    get_settings.cache_clear()

    registry = CountingRegistry()
    workflow = DSPyAgenticWorkflow(
        registry=registry,
        intent_parser=StaticIntent(),
        tool_planner=PlaceholderToolPlanner(),
        response_synthesizer=StaticResponse(),
        max_tool_rounds=1,
    )

    state = workflow.invoke(
        {
            "question": "lookup",
            "session_context": {"serviceType": "U65", "drugName": "Adderall"},
        }
    )

    assert state["selected_tool_calls"] == [
        {"tool": "search_drugs", "args": {"name": "Adderall", "serviceType": "U65"}}
    ]
    assert registry.invoked_calls == state["selected_tool_calls"]


def test_new_drug_different_pharmacy_blocks_stale_coverage_and_searches_drug(monkeypatch):
    monkeypatch.delenv("DSPY_EXECUTION_PLANNER_ENABLED", raising=False)
    get_settings.cache_clear()

    registry = PharmacyChangeRegistry()
    workflow = DSPyAgenticWorkflow(
        registry=registry,
        intent_parser=StaticIntent(),
        tool_planner=StaleCoveragePlanner(),
        response_synthesizer=StaticResponse(),
        max_tool_rounds=1,
    )

    state = workflow.invoke(
        {
            "question": "check for adderal at different pharmacy",
            "session_context": {
                "serviceType": "U65",
                "year": "2026",
                "planCode": "EAKS0CCBR",
                "drugId": "00003-0893-21",
                "drugName": "ELIQUIS",
                "pharmacyNpi": "1043320740",
            },
        }
    )

    assert state["selected_tool_calls"] == [
        {"tool": "search_drugs", "args": {"name": "adderal", "serviceType": "U65"}}
    ]
    assert registry.invoked_calls == state["selected_tool_calls"]
    assert "drugId" not in state["session_context"]
    assert "pharmacyNpi" not in state["session_context"]
    assert state["session_context"]["previousDrugId"] == "00003-0893-21"
    assert state["session_context"]["previousPharmacyNpi"] == "1043320740"


def test_all_tool_response_options_remain_available(monkeypatch):
    monkeypatch.delenv("DSPY_EXECUTION_PLANNER_ENABLED", raising=False)
    get_settings.cache_clear()

    workflow = DSPyAgenticWorkflow(
        registry=OptionsRegistry(),
        intent_parser=StaticIntent(),
        tool_planner=PlaceholderToolPlanner(),
        response_synthesizer=StaticResponse(),
        max_tool_rounds=1,
    )

    state = workflow.invoke(
        {
            "question": "lookup",
            "session_context": {"serviceType": "U65", "drugName": "Adderall"},
        }
    )

    assert len(state["response_options"]) == 30
    assert state["response_options"][27]["label"] == "Option 28"
    assert state["session_context"]["optionHistory"]["search_drugs"][27]["value"] == "28"
