"""
API-level tests using FastAPI TestClient.

Mocks DSPy and the ToolRegistry so no real Bedrock or Java backend is needed.
"""

import json
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# App fixture — patches Bedrock config before import
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    with patch("app.dspy_bedrock.configure_dspy", return_value=MagicMock()):
        from app.main import create_app
        test_app = create_app()
        with TestClient(test_app, raise_server_exceptions=False) as c:
            yield c


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_up(self, client):
        with patch("app.routers.health.check_bedrock_health", return_value={"status": "ok"}):
            resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "UP"
        assert "Prime Drug Formulary" in data["service"]
        assert data["bedrock"]["status"] == "ok"


# ---------------------------------------------------------------------------
# Tools list endpoint
# ---------------------------------------------------------------------------

class TestToolsListEndpoint:
    def test_lists_all_tools(self, client):
        resp = client.get("/tools/list")
        assert resp.status_code == 200
        data = resp.json()
        assert "tools" in data
        assert data["total"] == len(data["tools"])
        names = [t["name"] for t in data["tools"]]
        for expected in ["start_session", "find_pharmacy", "search_drugs", "get_plans", "check_drug_coverage"]:
            assert expected in names

    def test_tool_has_required_fields(self, client):
        resp = client.get("/tools/list")
        for tool in resp.json()["tools"]:
            assert "name" in tool
            assert "description" in tool
            assert "inputSchema" in tool


# ---------------------------------------------------------------------------
# Tools call endpoint
# ---------------------------------------------------------------------------

class TestToolsCallEndpoint:
    def test_start_session_u65(self, client):
        resp = client.post("/tools/call", json={"name": "start_session", "arguments": {"serviceType": "U65"}})
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["result"]["serviceType"] == "U65"

    def test_start_session_o65(self, client):
        resp = client.post("/tools/call", json={"name": "start_session", "arguments": {"serviceType": "O65"}})
        assert resp.status_code == 200
        assert resp.json()["result"]["serviceType"] == "O65"

    def test_unknown_tool_returns_404(self, client):
        resp = client.post("/tools/call", json={"name": "does_not_exist", "arguments": {}})
        assert resp.status_code == 404

    def test_missing_required_arg_returns_422(self, client):
        resp = client.post("/tools/call", json={"name": "start_session", "arguments": {}})
        assert resp.status_code == 422

    def test_conditional_u65_pharmacy_npi_required(self):
        from app.tools.registry import ToolRegistry

        registry = ToolRegistry()
        old_defs = registry._tool_defs
        try:
            registry._tool_defs = [
                {
                    "name": "check_drug_coverage",
                    "inputSchema": {
                        "type": "object",
                        "required": ["drugId", "planCode", "year", "serviceType"],
                        "allOf": [
                            {
                                "if": {"properties": {"serviceType": {"const": "U65"}}},
                                "then": {"required": ["pharmacyNpi"]},
                            }
                        ],
                    },
                }
            ]

            with pytest.raises(ValueError, match="pharmacyNpi"):
                registry._validate_args(
                    "check_drug_coverage",
                    {
                        "drugId": "drug-1",
                        "planCode": "plan-1",
                        "year": "2026",
                        "serviceType": "U65",
                    },
                )
        finally:
            registry._tool_defs = old_defs


# ---------------------------------------------------------------------------
# Chat endpoint
# ---------------------------------------------------------------------------

MOCK_WORKFLOW_RESULT = {
    "question": "Is Adderall covered on my Blue Advantage plan?",
    "session_context": {"serviceType": "U65", "drugId": "57844-0105-01"},
    "intent": "coverage_check",
    "intent_reasoning": "User asked about drug coverage for a specific drug.",
    "selected_tool_calls": [
        {"tool": "check_drug_coverage", "args": {"drugId": "57844-0105-01", "planCode": "EAKTQCCBR", "year": "2026", "serviceType": "U65"}}
    ],
    "tool_results": [
        {
            "tool": "check_drug_coverage",
            "args": {"drugId": "57844-0105-01", "planCode": "EAKTQCCBR", "year": "2026", "serviceType": "U65"},
            "result": {
                "found": True,
                "covered": True,
                "coverageDisplay": "Covered – Tier 3 (Preferred Brand)",
                "tierCode": "TIER_3",
                "planPricing": {"postDeductable": {"available": True, "totalPatientCost": 45.00}},
            },
            "success": True,
        }
    ],
    "tool_errors": [],
    "answer": "Great news! Adderall is covered on your Blue Advantage plan at Tier 3 (Preferred Brand). Your estimated patient cost is $45.00.",
    "suggested_next_steps": "Confirm your pharmacy, Review quantity limits",
    "steps_executed": ["dspy_intent", "dspy_tool_planning", "mcp_tool_execution", "dspy_response"],
    "error": None,
}


class TestChatEndpoint:
    def test_chat_returns_structured_response(self, client):
        with patch("app.agent.orchestrator.get_agentic_workflow") as mock_get_workflow:
            mock_wf = MagicMock()
            mock_wf.invoke.return_value = MOCK_WORKFLOW_RESULT
            mock_get_workflow.return_value = mock_wf
            resp = client.post("/chat", json={
                "question": "Is Adderall covered on my Blue Advantage plan?",
                "session_context": {"serviceType": "U65"},
            })

        assert resp.status_code == 200
        data = resp.json()
        assert data["intent"] == "coverage_check"
        assert data["answer"] != ""
        assert len(data["tools_called"]) == 1
        assert data["tools_called"][0]["tool"] == "check_drug_coverage"
        assert data["tools_called"][0]["success"] is True
        assert "Confirm your pharmacy" in data["suggested_next_steps"]
        assert "dspy_intent" in data["steps_executed"]

    def test_chat_empty_question_rejected(self, client):
        resp = client.post("/chat", json={"question": ""})
        assert resp.status_code == 422

    def test_chat_missing_question_rejected(self, client):
        resp = client.post("/chat", json={})
        assert resp.status_code == 422

    def test_chat_workflow_error_returns_500(self, client):
        with patch("app.agent.orchestrator.get_agentic_workflow") as mock_get_workflow:
            mock_wf = MagicMock()
            mock_wf.invoke.side_effect = Exception("Graph exploded")
            mock_get_workflow.return_value = mock_wf
            resp = client.post("/chat", json={"question": "Tell me about Lipitor"})
        assert resp.status_code == 500

    def test_chat_no_tools_path(self, client):
        no_tool_result = {**MOCK_WORKFLOW_RESULT,
                          "selected_tool_calls": [],
                          "tool_results": [],
                          "intent": "general_query",
                          "answer": "I can help with drug formulary questions.",
                          "steps_executed": ["dspy_intent", "dspy_tool_planning", "dspy_response"]}
        with patch("app.agent.orchestrator.get_agentic_workflow") as mock_get_workflow:
            mock_wf = MagicMock()
            mock_wf.invoke.return_value = no_tool_result
            mock_get_workflow.return_value = mock_wf
            resp = client.post("/chat", json={"question": "What can you help me with?"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["intent"] == "general_query"
        assert data["tools_called"] == []
        # execute_tools node should NOT appear
        assert "execute_tools" not in data["steps_executed"]
