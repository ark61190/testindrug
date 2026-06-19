import json
from types import SimpleNamespace
from typing import Any

from app.agent.agentic_workflow import DSPyAgenticWorkflow
from app.tools.registry import ToolCapability


TOOLS = [
    "start_session",
    "find_pharmacy",
    "search_drugs",
    "get_plans",
    "check_drug_coverage",
]


def _prediction(**kwargs):
    return SimpleNamespace(**kwargs)


def _agent(tool: str, status: str, *, context=None, options=None, selection=False):
    return {
        "contractVersion": "formulary-agent-result-v2",
        "tool": tool,
        "status": status,
        "selectionRequired": selection,
        "summary": status.replace("_", " "),
        "contextUpdates": context or {},
        "responseOptions": options or [],
        "nextActions": [],
    }


def _option(label: str, value: str, metadata: dict[str, Any]):
    return {"label": label, "value": value, "metadata": metadata}


class FakeRegistry:
    def names(self):
        return TOOLS

    def list_definitions(self):
        return [{"name": name, "description": name, "inputSchema": {"type": "object"}} for name in TOOLS]

    def capabilities(self):
        return [ToolCapability(name=name, description=name) for name in TOOLS]

    def invoke_many(self, calls):
        return [self._invoke(call) for call in calls]

    def _invoke(self, call):
        tool = call["tool"]
        args = call.get("args", {})
        result = getattr(self, f"_tool_{tool}")(args)
        return {"tool": tool, "args": args, "result": result, "success": True}

    def _tool_search_drugs(self, args):
        name = str(args.get("name", "")).lower()
        if "lipitor" in name:
            drugs = [
                {
                    "drugId": "00071-0155-23",
                    "drugName": "LIPITOR",
                    "drugDescription": "Lipitor Oral Tablet 10 MG",
                    "doseForm": "Tablet",
                    "isGeneric": False,
                },
                {
                    "drugId": "00071-0156-23",
                    "drugName": "LIPITOR",
                    "drugDescription": "Lipitor Oral Tablet 20 MG",
                    "doseForm": "Tablet",
                    "isGeneric": False,
                },
            ]
        else:
            drugs = [
                {
                    "drugId": "57844-0110-01",
                    "drugName": "ADDERALL",
                    "drugDescription": "Adderall Oral Tablet 10 MG",
                    "doseForm": "Tablet",
                    "isGeneric": False,
                },
                {
                    "drugId": "54092-0383-01",
                    "drugName": "ADDERALL XR",
                    "drugDescription": "Adderall XR Oral Capsule Extended Release 24 Hour 10 MG",
                    "doseForm": "Capsule Extended Release 24 Hour",
                    "isGeneric": False,
                },
                {
                    "drugId": "57844-0120-01",
                    "drugName": "ADDERALL",
                    "drugDescription": "Adderall Oral Tablet 20 MG",
                    "doseForm": "Tablet",
                    "isGeneric": False,
                },
            ]

        options = [_option(item["drugDescription"], item["drugId"], item) for item in drugs]
        return {
            "found": True,
            "query": args.get("name"),
            "serviceType": args.get("serviceType"),
            "totalFound": len(drugs),
            "drugs": drugs,
            "responseOptions": options,
            "agent": _agent("search_drugs", "selection_required", options=options, selection=True),
        }

    def _tool_get_plans(self, args):
        plans = [
            {
                "planCode": "EAKS0CCBR",
                "planDescription": "Blue Value Gold",
                "hiosPlanId": "46944AL0370001-00",
                "serviceType": "U65",
                "planYear": "2026",
                "onExchange": False,
            },
            {
                "planCode": "EAKS1CCBR",
                "planDescription": "Blue Value Gold",
                "hiosPlanId": "46944AL0370001-01",
                "serviceType": "U65",
                "planYear": "2026",
                "onExchange": True,
            },
        ]
        options = [
            _option("Blue Value Gold off-exchange", "EAKS0CCBR", plans[0]),
            _option("Blue Value Gold on-exchange", "EAKS1CCBR", plans[1]),
        ]
        return {
            "found": True,
            "year": args.get("year"),
            "serviceType": args.get("serviceType"),
            "totalPlans": len(plans),
            "plans": plans,
            "responseOptions": options,
            "agent": _agent("get_plans", "selection_required", options=options, selection=True),
        }

    def _tool_find_pharmacy(self, args):
        pharmacies = [
            {
                "pharmacyNpi": "1497797777",
                "name": "PUBLIX PHARMACY",
                "address": "1924 PELHAM PKWY",
                "city": "PELHAM",
                "state": "AL",
                "zip": "35124",
            },
            {
                "pharmacyNpi": "1629409495",
                "name": "PUBLIX PHARMACY",
                "address": "365 HUNTLEY PKWY",
                "city": "PELHAM",
                "state": "AL",
                "zip": "35124",
            },
        ]
        options = [
            _option(
                f"{item['name']} - {item['address']}, {item['city']}",
                item["pharmacyNpi"],
                item,
            )
            for item in pharmacies
        ]
        return {
            "found": True,
            "zipCode": args.get("zipCode"),
            "radius": args.get("radius"),
            "totalFound": len(pharmacies),
            "pharmacies": pharmacies,
            "responseOptions": options,
            "agent": _agent("find_pharmacy", "selection_required", options=options, selection=True),
        }

    def _tool_check_drug_coverage(self, args):
        is_lipitor = args["drugId"] == "00071-0155-23"
        drug_name = "LIPITOR" if is_lipitor else "ADDERALL"
        drug_description = "Lipitor Oral Tablet 10 MG" if is_lipitor else "Adderall Oral Tablet 10 MG"
        cost = 6.1 if is_lipitor else 2.39
        context = {
            "serviceType": args["serviceType"],
            "drugId": args["drugId"],
            "drugName": drug_name,
            "drugDescription": drug_description,
            "planCode": args["planCode"],
            "planDescription": "Blue Value Gold",
            "year": args["year"],
            "pharmacyNpi": args["pharmacyNpi"],
            "lastCoverageDisplay": "Covered - Tier 4",
        }
        return {
            "found": True,
            "covered": True,
            "drugName": drug_name,
            "drugDescription": drug_description,
            "drugId": args["drugId"],
            "planCode": args["planCode"],
            "planYear": args["year"],
            "serviceType": args["serviceType"],
            "pharmacyNpi": args["pharmacyNpi"],
            "planDescription": "Blue Value Gold",
            "coverageDisplay": "Covered - Tier 4",
            "coverageSummary": {
                "drugDescription": drug_description,
                "coverageDisplay": "Covered - Tier 4",
                "pricing": {"available": True, "totalPatientCost": cost},
            },
            "agent": _agent("check_drug_coverage", "final_answer_ready", context=context),
        }


class FakeIntentParser:
    def forward(self, user_message, session_context):
        return _prediction(intent="coverage_analysis", confidence=0.99, rationale="scripted")


class FakeContextBuilder:
    def forward(
        self,
        user_message,
        session_context,
        conversation_memory,
        semantic_memory,
        retrieved_context,
    ):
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


class FakeToolPlanner:
    def forward(self, intent, context_json, capabilities_json):
        ctx = json.loads(context_json)
        message = ctx["user_message"].lower()
        session = ctx.get("session_context", {})
        prior_tools = [item.get("tool") for item in ctx.get("tool_results", [])]
        calls = []
        clarification = {"needed": False, "question": ""}

        if "find adderal" in message:
            if "search_drugs" not in prior_tools:
                calls = [
                    {"tool": "search_drugs", "args": {"name": "adderal", "serviceType": "U65"}},
                    {"tool": "get_plans", "args": {"serviceType": "U65", "year": "2026"}},
                ]
            else:
                clarification = {"needed": True, "question": "Which strength, plan variant, and pharmacy?"}
        elif "35124" in message:
            if "find_pharmacy" not in prior_tools:
                calls = [{"tool": "find_pharmacy", "args": {"zipCode": "35124", "radius": 15}}]
            else:
                clarification = {"needed": True, "question": "Which Publix pharmacy should I use?"}
        elif message in {"use the first one", "10 mg", "adderall 10 mg"}:
            clarification = {"needed": True, "question": "Selection will be resolved from option history."}
        elif "off exchange" in message:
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
        elif "lipitor" in message:
            if "search_drugs" not in prior_tools:
                calls = [{"tool": "search_drugs", "args": {"name": "lipitor", "serviceType": "U65"}}]
            else:
                calls = [
                    {
                        "tool": "check_drug_coverage",
                        "args": {
                            "drugId": "00071-0155-23",
                            "planCode": session["planCode"],
                            "year": session["year"],
                            "serviceType": "U65",
                            "pharmacyNpi": session["pharmacyNpi"],
                        },
                    }
                ]

        return _prediction(tool_plan_json=json.dumps({"calls": calls, "clarification": clarification, "done": False}))


class FakeExecutionPlanner:
    def forward(self, tool_plan_json, tool_results_json):
        return _prediction(executable_plan_json=tool_plan_json)


class FakeResponseSynthesizer:
    def forward(self, user_message, context_json, tool_results_json, citations_json):
        ctx = json.loads(context_json)
        session = ctx.get("session_context", {})
        message = user_message.lower()
        tool_results = json.loads(tool_results_json or "[]")
        metadata: dict[str, Any] = {"suggested_next_steps": [], "response_options": [], "ui_state": "AGENTIC"}
        answer = "OK."

        if "find adderal" in message:
            answer = "I found Adderall options and Blue Value Gold plans. I need ZIP and radius for Publix in Pelham."
            metadata["ui_state"] = "SELECTION_REQUIRED"
        elif "35124" in message:
            answer = "I found Publix pharmacies near 35124 within 15 miles. Which one should I use?"
            metadata["ui_state"] = "SELECTION_REQUIRED"
        elif message == "use the first one":
            first = session["lastResponseOptions"][0]
            metadata["session_context_updates"] = {
                "pharmacyNpi": first["value"],
                "pharmacyName": first["metadata"]["name"],
            }
            answer = "I will use the first Publix pharmacy."
        elif message == "10 mg":
            drug_options = [
                option
                for option in session["optionHistory"]["search_drugs"]
                if "10 MG" in option["label"]
            ]
            metadata["response_options"] = drug_options
            metadata["ui_state"] = "SELECTION_REQUIRED"
            answer = "I found Adderall 10 MG and Adderall XR 10 MG. Which one should I use?"
        elif message == "adderall 10 mg":
            selected = next(
                option
                for option in session["optionHistory"]["search_drugs"]
                if option["label"] == "Adderall Oral Tablet 10 MG"
            )
            metadata["session_context_updates"] = {
                "drugId": selected["value"],
                "drugName": selected["metadata"]["drugName"],
                "drugDescription": selected["metadata"]["drugDescription"],
            }
            answer = "I will use Adderall Oral Tablet 10 MG."
        elif "off exchange" in message:
            metadata["session_context_updates"] = {
                "planCode": "EAKS0CCBR",
                "planDescription": "Blue Value Gold",
                "year": "2026",
            }
            answer = "Adderall 10 MG coverage was checked for Blue Value Gold off-exchange."
        elif "lipitor" in message:
            coverage = next(item for item in tool_results if item["tool"] == "check_drug_coverage")
            metadata["session_context_updates"] = coverage["result"]["agent"]["contextUpdates"]
            answer = "Lipitor 10 MG coverage was checked at the same pharmacy."

        return _prediction(answer=answer, response_metadata_json=json.dumps(metadata))


def test_full_u65_formulary_conversation_simulates_expected_tool_calls():
    workflow = DSPyAgenticWorkflow(
        registry=FakeRegistry(),
        intent_parser=FakeIntentParser(),
        context_builder=FakeContextBuilder(),
        tool_planner=FakeToolPlanner(),
        execution_planner=FakeExecutionPlanner(),
        response_synthesizer=FakeResponseSynthesizer(),
        max_tool_rounds=4,
    )
    session = {"serviceType": "U65"}
    states = []

    for message in [
        "find adderal drug cost at public in pelham if covered under my plan Blue value gold",
        "use 35124 with in 15 miles",
        "use the first one",
        "10 mg",
        "Adderall 10 MG",
        "off exchange",
        "show the cost for lipitor 10 mg at the same location",
    ]:
        state = workflow.invoke({"question": message, "session_context": session})
        session = state["session_context"]
        states.append(state)

    assert [call["tool"] for call in states[0]["selected_tool_calls"]] == ["search_drugs", "get_plans"]
    assert "search_drugs" in states[0]["session_context"]["optionHistory"]
    assert "get_plans" in states[0]["session_context"]["optionHistory"]

    assert states[1]["selected_tool_calls"] == [
        {"tool": "find_pharmacy", "args": {"zipCode": "35124", "radius": 15}}
    ]
    assert states[2]["session_context"]["pharmacyNpi"] == "1497797777"

    assert states[4]["session_context"]["drugId"] == "57844-0110-01"
    assert states[4]["session_context"]["drugDescription"] == "Adderall Oral Tablet 10 MG"

    adderall_coverage_call = states[5]["selected_tool_calls"][0]
    assert adderall_coverage_call == {
        "tool": "check_drug_coverage",
        "args": {
            "drugId": "57844-0110-01",
            "planCode": "EAKS0CCBR",
            "year": "2026",
            "serviceType": "U65",
            "pharmacyNpi": "1497797777",
        },
    }

    lipitor_calls = states[6]["selected_tool_calls"]
    assert [call["tool"] for call in lipitor_calls] == ["search_drugs", "check_drug_coverage"]
    assert lipitor_calls[-1] == {
        "tool": "check_drug_coverage",
        "args": {
            "drugId": "00071-0155-23",
            "planCode": "EAKS0CCBR",
            "year": "2026",
            "serviceType": "U65",
            "pharmacyNpi": "1497797777",
        },
    }
    assert states[6]["session_context"]["drugDescription"] == "Lipitor Oral Tablet 10 MG"
    assert states[6]["session_context"]["planCode"] == "EAKS0CCBR"
    assert states[6]["session_context"]["pharmacyNpi"] == "1497797777"
