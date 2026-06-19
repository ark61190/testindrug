import json
from types import SimpleNamespace
from typing import Any

from app.agent.agentic_workflow import DSPyAgenticWorkflow

from tests.mock_formulary_mcp import MockFormularyRegistry


def _prediction(**kwargs: Any) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)


class ScenarioIntentParser:
    def forward(self, user_message: str, session_context: str) -> SimpleNamespace:
        return _prediction(intent="coverage_analysis", confidence=0.99, rationale="scenario simulation")


class ScenarioContextBuilder:
    def forward(
        self,
        user_message: str,
        session_context: str,
        conversation_memory: str,
        semantic_memory: str,
        retrieved_context: str,
    ) -> SimpleNamespace:
        return _prediction(
            context_json=json.dumps(
                {
                    "user_message": user_message,
                    "session_context": json.loads(session_context or "{}"),
                    "conversation_memory": json.loads(conversation_memory or "[]"),
                    "semantic_memory": json.loads(semantic_memory or "{}"),
                    "retrieved_context": json.loads(retrieved_context or "[]"),
                }
            )
        )


class ScenarioExecutionPlanner:
    def forward(self, tool_plan_json: str, tool_results_json: str) -> SimpleNamespace:
        return _prediction(executable_plan_json=tool_plan_json)


class ScenarioToolPlanner:
    """Test-only DSPy stand-in that emits tool plans from conversation context."""

    def forward(self, intent: str, context_json: str, capabilities_json: str) -> SimpleNamespace:
        ctx = json.loads(context_json)
        message = _normalize(ctx["user_message"])
        session = ctx.get("session_context", {})
        tool_results = ctx.get("tool_results", [])
        calls: list[dict[str, Any]] = []
        clarification = {"needed": False, "question": ""}

        if _is_pelham_adderall_query(message):
            if not _has_search(tool_results, "adderal"):
                calls = [
                    {"tool": "search_drugs", "args": {"name": "adderal", "serviceType": "U65"}},
                    {"tool": "get_plans", "args": {"serviceType": "U65", "year": "2026"}},
                ]
            else:
                clarification = {"needed": True, "question": "Which strength, exchange type, and pharmacy?"}

        elif "can i look for adderal drug 10 mg" in message:
            if not _has_search(tool_results, "adderal"):
                calls = [{"tool": "search_drugs", "args": {"name": "adderal 10 mg", "serviceType": "U65"}}]
            else:
                clarification = {"needed": True, "question": "Which Adderall option should I use?"}

        elif "blue value gold" == message:
            if not _has_tool(tool_results, "get_plans"):
                calls = [{"tool": "get_plans", "args": {"serviceType": "U65", "year": "2026"}}]
            else:
                clarification = {"needed": True, "question": "On exchange or off exchange?"}

        elif "35124" in message:
            if not _has_tool(tool_results, "find_pharmacy"):
                calls = [
                    {
                        "tool": "find_pharmacy",
                        "args": {
                            "zipCode": "35124",
                            "radius": int(session.get("pendingPharmacyRadius") or _extract_radius(message) or 15),
                        },
                    }
                ]
            else:
                clarification = {"needed": True, "question": "Which pharmacy should I use?"}

        elif "35244" in message:
            if not _has_tool(tool_results, "find_pharmacy"):
                calls = [
                    {
                        "tool": "find_pharmacy",
                        "args": {
                            "zipCode": "35244",
                            "radius": int(session.get("pendingPharmacyRadius") or _extract_radius(message) or 10),
                        },
                    }
                ]
            else:
                clarification = {"needed": True, "question": "Which pharmacy should I use?"}

        elif "off exchange" in message:
            if session.get("drugId") and session.get("pharmacyNpi") and not _has_tool(tool_results, "check_drug_coverage"):
                calls = [
                    {
                        "tool": "check_drug_coverage",
                        "args": {
                            "drugId": session["drugId"],
                            "planCode": "EAKS0CCBR",
                            "year": "2026",
                            "serviceType": "U65",
                            "pharmacyNpi": session["pharmacyNpi"],
                        },
                    }
                ]

        elif "both costco and walgreens" in message:
            if not _has_tool(tool_results, "check_drug_coverage"):
                for npi in _pharmacy_npis(session, names=("costco", "walgreens")):
                    calls.append(
                        {
                            "tool": "check_drug_coverage",
                            "args": {
                                "drugId": session["drugId"],
                                "planCode": session["planCode"],
                                "year": session.get("year") or "2026",
                                "serviceType": session.get("serviceType") or "U65",
                                "pharmacyNpi": npi,
                            },
                        }
                    )

        elif "show the cost for lipitor 10 mg" in message:
            if not _has_search(tool_results, "lipitor"):
                calls = [{"tool": "search_drugs", "args": {"name": "lipitor 10 mg", "serviceType": "U65"}}]
            elif not _has_coverage_for(tool_results, "00071-0155-23"):
                calls = [
                    {
                        "tool": "check_drug_coverage",
                        "args": {
                            "drugId": "00071-0155-23",
                            "planCode": session["planCode"],
                            "year": session.get("year") or "2026",
                            "serviceType": session.get("serviceType") or "U65",
                            "pharmacyNpi": session["pharmacyNpi"],
                        },
                    }
                ]

        elif "compare" in message and "lipitor" in message and "metformin" in message:
            if not _has_search(tool_results, "lipitor"):
                calls.append({"tool": "search_drugs", "args": {"name": "lipitor 10 mg", "serviceType": "U65"}})
            if not _has_search(tool_results, "metformin"):
                calls.append({"tool": "search_drugs", "args": {"name": "metformin 500 mg", "serviceType": "U65"}})
            if not calls:
                for drug_id in ("00071-0155-23", "62756-0142-01"):
                    if not _has_coverage_for(tool_results, drug_id):
                        calls.append(
                            {
                                "tool": "check_drug_coverage",
                                "args": {
                                    "drugId": drug_id,
                                    "planCode": session["planCode"],
                                    "year": session.get("year") or "2026",
                                    "serviceType": session.get("serviceType") or "U65",
                                    "pharmacyNpi": session["pharmacyNpi"],
                                },
                            }
                        )

        elif "eliquis" in message and "blue advantage complete" in message:
            if not _has_search(tool_results, "eliquis"):
                calls.append({"tool": "search_drugs", "args": {"name": "eliquis 5 mg", "serviceType": "O65"}})
            if not _has_tool(tool_results, "get_plans"):
                calls.append({"tool": "get_plans", "args": {"serviceType": "O65", "year": "2026"}})
            if not calls and not _has_coverage_for(tool_results, "00003-0893-21"):
                calls.append(
                    {
                        "tool": "check_drug_coverage",
                        "args": {
                            "drugId": "00003-0893-21",
                            "planCode": "D122Y59R",
                            "year": "2026",
                            "serviceType": "O65",
                        },
                    }
                )

        return _prediction(
            tool_plan_json=json.dumps({"calls": calls, "clarification": clarification, "done": False})
        )


class ScenarioResponseSynthesizer:
    def forward(
        self,
        user_message: str,
        context_json: str,
        tool_results_json: str,
        citations_json: str,
    ) -> SimpleNamespace:
        ctx = json.loads(context_json)
        session = ctx.get("session_context", {})
        message = _normalize(user_message)
        tool_results = json.loads(tool_results_json or "[]")
        metadata: dict[str, Any] = {"suggested_next_steps": [], "response_options": [], "ui_state": "AGENTIC"}
        answer = "I updated the formulary conversation."

        if message in {"use the first one", "i want to look for option 1"}:
            selected = session["lastResponseOptions"][0]
            metadata["session_context_updates"] = _context_from_option(selected)
            answer = f"I will use {selected['label']}."

        elif message == "10 mg":
            options = [
                option
                for option in session["optionHistory"]["search_drugs"]
                if "10 MG" in option.get("label", "")
            ]
            metadata["response_options"] = options
            metadata["ui_state"] = "SELECTION_REQUIRED"
            answer = "I found Adderall 10 MG options. Please choose the one you want."

        elif message == "adderall 10 mg":
            selected = next(
                option
                for option in session["optionHistory"]["search_drugs"]
                if option.get("label") == "Adderall Oral Tablet 10 MG"
            )
            metadata["session_context_updates"] = _context_from_option(selected)
            answer = "I will use Adderall Oral Tablet 10 MG."

        elif message == "off exchange":
            updates = {
                "planCode": "EAKS0CCBR",
                "planDescription": "Blue Value Gold",
                "year": "2026",
                "serviceType": "U65",
            }
            if _coverage_results(tool_results):
                updates.update(_coverage_results(tool_results)[-1]["result"]["agent"]["contextUpdates"])
                metadata["ui_state"] = "COVERAGE_RESULT"
                answer = "Adderall coverage was checked for Blue Value Gold off-exchange."
            else:
                answer = "I will use Blue Value Gold off-exchange."
            metadata["session_context_updates"] = updates

        elif "look near hoover" in message:
            metadata["session_context_updates"] = {"pendingPharmacyCity": "HOOVER", "pendingPharmacyRadius": 10}
            metadata["ui_state"] = "SELECTION_REQUIRED"
            answer = "Please provide the ZIP code for the Hoover pharmacy search."

        elif _coverage_results(tool_results):
            metadata["ui_state"] = "COVERAGE_RESULT"
            answer = _coverage_answer(_coverage_results(tool_results))

        elif any(item.get("tool") == "find_pharmacy" for item in tool_results):
            metadata["ui_state"] = "SELECTION_REQUIRED"
            answer = "I found matching pharmacies."

        elif any(item.get("tool") == "search_drugs" for item in tool_results):
            metadata["ui_state"] = "SELECTION_REQUIRED"
            answer = "I found matching drugs."

        elif any(item.get("tool") == "get_plans" for item in tool_results):
            metadata["ui_state"] = "SELECTION_REQUIRED"
            answer = "I found matching plans."

        return _prediction(answer=answer, response_metadata_json=json.dumps(metadata))


def test_public_pelham_conversation_reuses_same_location_for_lipitor():
    states, _registry = _run_conversation(
        [
            "find adderal drug cost at public in pelham if covered under my plan Blue value gold",
            "use 35124 with in 15 miles",
            "use the first one",
            "10 mg",
            "Adderall 10 MG",
            "off exchange",
            "show the cost for lipitor 10 mg at the same location",
        ],
        session={"serviceType": "U65"},
    )

    assert [call["tool"] for call in states[0]["selected_tool_calls"]] == ["search_drugs", "get_plans"]
    assert len(states[0]["session_context"]["optionHistory"]["search_drugs"]) >= 12
    assert states[1]["selected_tool_calls"] == [
        {"tool": "find_pharmacy", "args": {"zipCode": "35124", "radius": 15}}
    ]
    assert states[2]["session_context"]["pharmacyNpi"] == "1497797777"
    assert states[4]["session_context"]["drugId"] == "57844-0110-01"
    assert states[4]["session_context"]["drugDescription"] == "Adderall Oral Tablet 10 MG"

    assert states[5]["selected_tool_calls"] == [
        {
            "tool": "check_drug_coverage",
            "args": {
                "drugId": "57844-0110-01",
                "planCode": "EAKS0CCBR",
                "year": "2026",
                "serviceType": "U65",
                "pharmacyNpi": "1497797777",
            },
        }
    ]

    lipitor_calls = states[6]["selected_tool_calls"]
    assert [call["tool"] for call in lipitor_calls] == ["search_drugs", "check_drug_coverage"]
    assert lipitor_calls[-1]["args"] == {
        "drugId": "00071-0155-23",
        "planCode": "EAKS0CCBR",
        "year": "2026",
        "serviceType": "U65",
        "pharmacyNpi": "1497797777",
    }
    assert states[6]["session_context"]["drugDescription"] == "Lipitor Oral Tablet 10 MG"
    assert states[6]["session_context"]["pharmacyNpi"] == "1497797777"


def test_hoover_conversation_covers_costco_and_walgreens_without_single_pharmacy_overwrite():
    states, _registry = _run_conversation(
        [
            "can I look for adderal drug 10 mg",
            "I want to look for option 1",
            "Blue Value Gold",
            "off exchange",
            "look near hoover with in 10 miles",
            "35244",
            "look at both costco and walgreens pharmacies",
        ],
        session={"serviceType": "U65"},
    )

    assert states[0]["selected_tool_calls"] == [
        {"tool": "search_drugs", "args": {"name": "adderal 10 mg", "serviceType": "U65"}}
    ]
    assert states[1]["session_context"]["drugId"] == "57844-0110-01"
    assert states[2]["selected_tool_calls"] == [
        {"tool": "get_plans", "args": {"serviceType": "U65", "year": "2026"}}
    ]
    assert states[3]["session_context"]["planCode"] == "EAKS0CCBR"
    assert states[4]["session_context"]["pendingPharmacyCity"] == "HOOVER"
    assert states[4]["session_context"]["pendingPharmacyRadius"] == 10
    assert states[5]["selected_tool_calls"] == [
        {"tool": "find_pharmacy", "args": {"zipCode": "35244", "radius": 10}}
    ]

    coverage_calls = [
        call for call in states[6]["selected_tool_calls"] if call["tool"] == "check_drug_coverage"
    ]
    assert {call["args"]["pharmacyNpi"] for call in coverage_calls} == {"1043320740", "1629409495"}
    assert set(states[6]["session_context"]["comparedPharmacyNpis"]) == {"1043320740", "1629409495"}
    assert "pharmacyNpi" not in states[6]["session_context"]
    assert states[6]["session_context"]["drugId"] == "57844-0110-01"


def test_multiple_drugs_are_searched_and_covered_in_one_turn():
    states, _registry = _run_conversation(
        ["compare Lipitor 10 mg and Metformin 500 mg costs"],
        session={
            "serviceType": "U65",
            "planCode": "EAKS0CCBR",
            "planDescription": "Blue Value Gold",
            "year": "2026",
            "pharmacyNpi": "1043320740",
        },
    )

    state = states[0]
    assert [call["tool"] for call in state["selected_tool_calls"]] == [
        "search_drugs",
        "search_drugs",
        "check_drug_coverage",
        "check_drug_coverage",
    ]
    coverage_args = [
        call["args"] for call in state["selected_tool_calls"] if call["tool"] == "check_drug_coverage"
    ]
    assert {args["drugId"] for args in coverage_args} == {"00071-0155-23", "62756-0142-01"}
    assert state["session_context"]["comparedDrugIds"] == ["00071-0155-23", "62756-0142-01"]
    assert state["session_context"]["pharmacyNpi"] == "1043320740"


def test_o65_coverage_uses_plan_and_drug_tools_without_pharmacy_pricing():
    states, _registry = _run_conversation(
        ["check Eliquis 5 mg on Blue Advantage Complete for 2026"],
        session={"serviceType": "O65"},
    )

    state = states[0]
    assert [call["tool"] for call in state["selected_tool_calls"]] == [
        "search_drugs",
        "get_plans",
        "check_drug_coverage",
    ]
    coverage_call = state["selected_tool_calls"][-1]
    assert coverage_call["args"] == {
        "drugId": "00003-0893-21",
        "planCode": "D122Y59R",
        "year": "2026",
        "serviceType": "O65",
    }
    coverage = _coverage_results(state["tool_results"])[0]["result"]
    assert coverage["coverageSummary"]["pricing"]["available"] is False
    assert coverage["pricingNote"] == "Pricing is not available for Medicare (O65) plans."
    assert "pharmacyNpi" not in coverage_call["args"]


def _run_conversation(
    messages: list[str],
    *,
    session: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], MockFormularyRegistry]:
    registry = MockFormularyRegistry()
    workflow = DSPyAgenticWorkflow(
        registry=registry,
        intent_parser=ScenarioIntentParser(),
        context_builder=ScenarioContextBuilder(),
        tool_planner=ScenarioToolPlanner(),
        execution_planner=ScenarioExecutionPlanner(),
        response_synthesizer=ScenarioResponseSynthesizer(),
        max_tool_rounds=5,
    )
    current_session = dict(session or {})
    states = []
    for message in messages:
        state = workflow.invoke({"question": message, "session_context": current_session})
        current_session = state["session_context"]
        states.append(state)
    return states, registry


def _normalize(text: str) -> str:
    return " ".join(text.lower().replace("-", " ").split())


def _is_pelham_adderall_query(message: str) -> bool:
    return "find adderal" in message and "pelham" in message and "blue value gold" in message


def _has_tool(tool_results: list[dict[str, Any]], tool: str) -> bool:
    return any(item.get("tool") == tool for item in tool_results)


def _has_search(tool_results: list[dict[str, Any]], name_fragment: str) -> bool:
    return any(
        item.get("tool") == "search_drugs"
        and name_fragment in str(item.get("args", {}).get("name", "")).lower()
        for item in tool_results
    )


def _has_coverage_for(tool_results: list[dict[str, Any]], drug_id: str) -> bool:
    return any(
        item.get("tool") == "check_drug_coverage"
        and item.get("args", {}).get("drugId") == drug_id
        for item in tool_results
    )


def _extract_radius(message: str) -> int | None:
    tokens = message.split()
    for index, token in enumerate(tokens):
        if token.isdigit() and index + 1 < len(tokens) and tokens[index + 1].startswith("mile"):
            return int(token)
    return None


def _context_from_option(selected: dict[str, Any]) -> dict[str, Any]:
    metadata = selected.get("metadata") if isinstance(selected.get("metadata"), dict) else {}
    if metadata.get("drugId"):
        return {
            "drugId": selected["value"],
            "drugName": metadata["drugName"],
            "drugDescription": metadata["drugDescription"],
        }
    if metadata.get("planCode"):
        return {
            "planCode": selected["value"],
            "planDescription": metadata["planDescription"],
            "year": metadata["planYear"],
            "serviceType": metadata["serviceType"],
        }
    if metadata.get("pharmacyNpi"):
        return {
            "pharmacyNpi": selected["value"],
            "pharmacyName": metadata["name"],
        }
    return {}


def _pharmacy_npis(session: dict[str, Any], *, names: tuple[str, ...]) -> list[str]:
    options = session.get("optionHistory", {}).get("find_pharmacy", [])
    matches = []
    for option in options:
        metadata = option.get("metadata") if isinstance(option.get("metadata"), dict) else {}
        label = f"{option.get('label', '')} {metadata.get('name', '')}".lower()
        if any(name in label for name in names):
            matches.append(str(option["value"]))
    return matches


def _coverage_results(tool_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in tool_results if item.get("tool") == "check_drug_coverage"]


def _coverage_answer(coverage_results: list[dict[str, Any]]) -> str:
    parts = []
    for item in coverage_results:
        summary = item["result"]["coverageSummary"]
        pricing = summary["pricing"]
        if pricing["available"]:
            parts.append(f"{summary['drugDescription']}: ${pricing['totalPatientCost']:.2f}")
        else:
            parts.append(f"{summary['drugDescription']}: pricing unavailable")
    return "; ".join(parts)
