from __future__ import annotations

import asyncio
import inspect
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.mcp_client import MCPClient
from app.tools.registry import ToolRegistry


class FakeMCPClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def tool_definitions(self) -> list[dict]:
        return [
            {
                "name": "get_plans",
                "description": "Resolve plans.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "year": {"type": "string"},
                        "planName": {"type": "string"},
                    },
                    "required": ["year"],
                },
            }
        ]

    def call_tool(self, tool_name: str, arguments: dict, *, correlation_id: str | None = None) -> dict:
        self.calls.append((tool_name, arguments))
        return {
            "found": True,
            "year": arguments["year"],
            "planNameFilter": arguments.get("planName"),
        }


class FakeMCPClientWithDisabledTools(FakeMCPClient):
    def tool_definitions(self) -> list[dict]:
        definitions = super().tool_definitions()
        definitions.extend(
            [
                {"name": "resolve_location", "description": "Removed helper.", "inputSchema": {}},
                {"name": "start_session", "description": "Removed helper.", "inputSchema": {}},
            ]
        )
        return definitions


class CapturingWorkflow:
    def __init__(self) -> None:
        self.inputs: list[dict] = []

    def invoke(self, initial_state: dict) -> dict:
        self.inputs.append(initial_state)
        context = dict(initial_state.get("session_context") or {})
        context.setdefault("drugId", "eliquis-drug-id")
        context.setdefault("pharmacyNpi", "saved-pharmacy-npi")
        return {
            "answer": "ok",
            "request_type": "new_request",
            "intent": "coverage",
            "session_context": context,
            "coverage_results": [],
        }


def test_mcp_client_accepts_scoped_base_url_without_global_env_mutation():
    client = MCPClient(base_url="http://java.example.test/prime-drug-rest-api/mcp", use_kong=False)

    assert client._base_url == "http://java.example.test/prime-drug-rest-api/mcp"
    assert client._use_kong is False


def test_tool_registry_from_client_uses_scoped_mcp_client():
    fake_client = FakeMCPClient()
    registry = ToolRegistry.from_client(fake_client)
    registry.bootstrap()

    result = registry.invoke(
        "get_plans",
        {"year": "2026", "planName": "Blue Advantage Complete"},
    )

    assert result["found"] is True
    assert fake_client.calls == [
        ("get_plans", {"year": "2026", "planName": "Blue Advantage Complete"})
    ]


def test_tool_registry_filters_removed_java_helper_tools():
    registry = ToolRegistry.from_client(FakeMCPClientWithDisabledTools())
    registry.bootstrap()

    assert registry.names() == ["get_plans"]


def test_chat_routes_are_not_registered():
    with patch("app.llm.bedrock.configure_dspy", return_value=MagicMock()):
        from app.main import create_app

        with TestClient(create_app(), raise_server_exceptions=False) as client:
            plain_ui_response = client.get("/prime-drug-rest-api/druglookup/chat/start")
            structured_response = client.post("/chat", json={"question": "Is Eliquis covered?"})

    assert plain_ui_response.status_code == 404
    assert structured_response.status_code == 404


def test_fastmcp_tool_does_not_accept_parent_session_context():
    from app.drug_agent import fastmcp_server

    parameters = inspect.signature(fastmcp_server.drug_formulary_lookup).parameters

    assert "conversation_context" not in parameters
    assert "session_context" not in parameters
    assert "session_id" in parameters
    assert not hasattr(fastmcp_server, "run_drug_coverage_subagent")


def test_fastmcp_server_uses_orchestrator_http_path():
    from app.drug_agent.fastmcp_server import mcp

    assert mcp.settings.host == "127.0.0.1"
    assert mcp.settings.port == 8000
    assert mcp.settings.streamable_http_path == "/prime-drug/mcp"


def test_subagent_owns_session_context_by_session_id():
    from app.drug_agent.api.entrypoint import handle_drug_coverage_request
    from app.drug_agent.api.session_context_store import reset_session_context_store

    workflow = CapturingWorkflow()
    reset_session_context_store()
    try:
        with patch(
            "app.drug_agent.api.entrypoint.get_drug_coverage_graph_workflow",
            return_value=workflow,
        ):
            first_response = asyncio.run(
                handle_drug_coverage_request(
                    session_id="session-owned-context",
                    user_id="user-1",
                    user_message="Is Eliquis covered?",
                    plan_name="Blue Advantage Complete",
                    benefit_year=2026,
                )
            )
            second_response = asyncio.run(
                handle_drug_coverage_request(
                    session_id="session-owned-context",
                    user_id="user-1",
                    user_message="check it at a different pharmacy",
                    plan_name="Blue Advantage Complete",
                    benefit_year=2026,
                )
            )
    finally:
        reset_session_context_store()

    second_context = workflow.inputs[1]["session_context"]
    assert second_context["drugId"] == "eliquis-drug-id"
    assert second_context["pharmacyNpi"] == "saved-pharmacy-npi"
    assert second_context["_session_id"] == "session-owned-context"
    assert second_context["_user_id"] == "user-1"
    assert "session_context" not in first_response.model_dump()
    assert "session_context" not in second_response.model_dump()
