from pathlib import Path

from app.domains.formulary.policy import FormularyDomainPolicy
from app.framework.session_state import build_initial_state, persist_final_state


def test_formulary_policy_keeps_all_response_options():
    policy = FormularyDomainPolicy()
    options = [{"label": f"Option {index}", "value": str(index)} for index in range(1, 31)]
    results = [
        {
            "tool": "search_drugs",
            "success": True,
            "result": {
                "responseOptions": options,
                "agent": {"responseOptions": options},
            },
        }
    ]

    response_options = policy.response_options_from_tool_results(results)

    assert len(response_options) == 30
    assert response_options[27]["label"] == "Option 28"


def test_formulary_policy_merges_option_history_by_source_tool():
    policy = FormularyDomainPolicy()
    ctx = {}

    policy.merge_response_options(
        ctx,
        [
            {"label": "Adderall Oral Tablet 10 MG", "value": "57844-0110-01", "sourceTool": "search_drugs"},
            {"label": "Blue Value Gold", "value": "EAKS0CCBR", "sourceTool": "get_plans"},
        ],
    )

    assert ctx["optionHistory"]["search_drugs"][0]["value"] == "57844-0110-01"
    assert ctx["optionHistory"]["get_plans"][0]["value"] == "EAKS0CCBR"


def test_session_state_helpers_do_not_encode_chat_ui_flow():
    state = build_initial_state("hello", {"serviceType": "U65"})
    session = {}

    persist_final_state(
        session,
        {
            "session_context": {"drugId": "57844-0110-01"},
            "response_options": [],
            "ui_state": "AGENTIC",
            "selected_tool_calls": [],
        },
    )

    assert state["ui_state"] == "AGENTIC"
    assert state["session_context"] == {"serviceType": "U65"}
    assert session["drugId"] == "57844-0110-01"


def test_java_mcp_reference_does_not_truncate_agent_options():
    java_file = Path(
        "java_mcp_reference/src/main/java/org/bcbsal/druglookup/mcp/DrugFormularyMCPServer.java"
    )
    source = java_file.read_text()

    assert "MAX_AGENT_OPTIONS" not in source
    assert ".limit(MAX_AGENT_OPTIONS)" not in source
    assert "RequestMethod.GET" in source
    assert "RequestMethod.POST" in source
