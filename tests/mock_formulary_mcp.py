"""Reusable MCP-shaped mock data for agent conversation simulations.

The Adderall, Hoover pharmacy, Blue Value Gold, and Adderall coverage records
mirror the structure and key values from ``tools_request_and_response.txt``.
Additional drugs use the same response contract so tests can cover realistic
multi-turn behavior without a live Java MCP server.
"""

from __future__ import annotations

from typing import Any

from app.tools.registry import ToolCapability


TOOLS = [
    "find_pharmacy",
    "search_drugs",
    "get_plans",
    "check_drug_coverage",
]


def agent_envelope(
    tool: str,
    status: str,
    *,
    context: dict[str, Any] | None = None,
    options: list[dict[str, Any]] | None = None,
    selection_required: bool = False,
) -> dict[str, Any]:
    return {
        "contractVersion": "formulary-agent-result-v2",
        "tool": tool,
        "status": status,
        "summary": status.replace("_", " "),
        "selectionRequired": selection_required,
        "contextUpdates": context or {},
        "responseOptions": options or [],
        "nextActions": [],
    }


def option(label: str, value: str, metadata: dict[str, Any]) -> dict[str, Any]:
    return {"label": label, "value": value, "metadata": metadata}


ADDERALL_DRUGS = [
    {
        "drugId": "57844-0110-01",
        "drugName": "ADDERALL",
        "drugDescription": "Adderall Oral Tablet 10 MG",
        "doseForm": "Tablet",
        "isGeneric": False,
        "groupName": "ADDERALL",
    },
    {
        "drugId": "57844-0112-01",
        "drugName": "ADDERALL",
        "drugDescription": "Adderall Oral Tablet 12.5 MG",
        "doseForm": "Tablet",
        "isGeneric": False,
        "groupName": "ADDERALL",
    },
    {
        "drugId": "57844-0115-01",
        "drugName": "ADDERALL",
        "drugDescription": "Adderall Oral Tablet 15 MG",
        "doseForm": "Tablet",
        "isGeneric": False,
        "groupName": "ADDERALL",
    },
    {
        "drugId": "57844-0120-01",
        "drugName": "ADDERALL",
        "drugDescription": "Adderall Oral Tablet 20 MG",
        "doseForm": "Tablet",
        "isGeneric": False,
        "groupName": "ADDERALL",
    },
    {
        "drugId": "57844-0130-01",
        "drugName": "ADDERALL",
        "drugDescription": "Adderall Oral Tablet 30 MG",
        "doseForm": "Tablet",
        "isGeneric": False,
        "groupName": "ADDERALL",
    },
    {
        "drugId": "57844-0105-01",
        "drugName": "ADDERALL",
        "drugDescription": "Adderall Oral Tablet 5 MG",
        "doseForm": "Tablet",
        "isGeneric": False,
        "groupName": "ADDERALL",
    },
    {
        "drugId": "57844-0117-01",
        "drugName": "ADDERALL",
        "drugDescription": "Adderall Oral Tablet 7.5 MG",
        "doseForm": "Tablet",
        "isGeneric": False,
        "groupName": "ADDERALL",
    },
    {
        "drugId": "54092-0383-01",
        "drugName": "ADDERALL XR",
        "drugDescription": "Adderall XR Oral Capsule Extended Release 24 Hour 10 MG",
        "doseForm": "Capsule Extended Release 24 Hour",
        "isGeneric": False,
        "groupName": "ADDERALL XR",
    },
    {
        "drugId": "54092-0385-01",
        "drugName": "ADDERALL XR",
        "drugDescription": "Adderall XR Oral Capsule Extended Release 24 Hour 15 MG",
        "doseForm": "Capsule Extended Release 24 Hour",
        "isGeneric": False,
        "groupName": "ADDERALL XR",
    },
    {
        "drugId": "54092-0387-01",
        "drugName": "ADDERALL XR",
        "drugDescription": "Adderall XR Oral Capsule Extended Release 24 Hour 20 MG",
        "doseForm": "Capsule Extended Release 24 Hour",
        "isGeneric": False,
        "groupName": "ADDERALL XR",
    },
    {
        "drugId": "54092-0389-01",
        "drugName": "ADDERALL XR",
        "drugDescription": "Adderall XR Oral Capsule Extended Release 24 Hour 25 MG",
        "doseForm": "Capsule Extended Release 24 Hour",
        "isGeneric": False,
        "groupName": "ADDERALL XR",
    },
    {
        "drugId": "54092-0391-01",
        "drugName": "ADDERALL XR",
        "drugDescription": "Adderall XR Oral Capsule Extended Release 24 Hour 30 MG",
        "doseForm": "Capsule Extended Release 24 Hour",
        "isGeneric": False,
        "groupName": "ADDERALL XR",
    },
    {
        "drugId": "54092-0381-01",
        "drugName": "ADDERALL XR",
        "drugDescription": "Adderall XR Oral Capsule Extended Release 24 Hour 5 MG",
        "doseForm": "Capsule Extended Release 24 Hour",
        "isGeneric": False,
        "groupName": "ADDERALL XR",
    },
]

DRUG_SEARCH_RESULTS = {
    "adderal": ADDERALL_DRUGS,
    "adderall": ADDERALL_DRUGS,
    "lipitor": [
        {
            "drugId": "00071-0155-23",
            "drugName": "LIPITOR",
            "drugDescription": "Lipitor Oral Tablet 10 MG",
            "doseForm": "Tablet",
            "isGeneric": False,
            "groupName": "LIPITOR",
        },
        {
            "drugId": "00071-0156-23",
            "drugName": "LIPITOR",
            "drugDescription": "Lipitor Oral Tablet 20 MG",
            "doseForm": "Tablet",
            "isGeneric": False,
            "groupName": "LIPITOR",
        },
    ],
    "eliquis": [
        {
            "drugId": "00003-0893-21",
            "drugName": "ELIQUIS",
            "drugDescription": "Eliquis Oral Tablet 5 MG",
            "doseForm": "Tablet",
            "isGeneric": False,
            "groupName": "ELIQUIS",
        },
        {
            "drugId": "00003-0894-21",
            "drugName": "ELIQUIS",
            "drugDescription": "Eliquis Oral Tablet 2.5 MG",
            "doseForm": "Tablet",
            "isGeneric": False,
            "groupName": "ELIQUIS",
        },
    ],
    "metformin": [
        {
            "drugId": "62756-0142-01",
            "drugName": "METFORMIN HCL",
            "drugDescription": "Metformin HCl Oral Tablet 500 MG",
            "doseForm": "Tablet",
            "isGeneric": True,
            "groupName": "METFORMIN HCL",
        }
    ],
    "jardiance": [
        {
            "drugId": "00597-0152-30",
            "drugName": "JARDIANCE",
            "drugDescription": "Jardiance Oral Tablet 10 MG",
            "doseForm": "Tablet",
            "isGeneric": False,
            "groupName": "JARDIANCE",
        },
        {
            "drugId": "00597-0153-30",
            "drugName": "JARDIANCE",
            "drugDescription": "Jardiance Oral Tablet 25 MG",
            "doseForm": "Tablet",
            "isGeneric": False,
            "groupName": "JARDIANCE",
        },
    ],
    "ozempic": [
        {
            "drugId": "00169-4132-12",
            "drugName": "OZEMPIC",
            "drugDescription": "Ozempic Subcutaneous Solution Pen-Injector 2 MG/3ML",
            "doseForm": "Solution Pen-Injector",
            "isGeneric": False,
            "groupName": "OZEMPIC",
        }
    ],
}

U65_PLANS = [
    {
        "planCode": "EAKS0CCBR",
        "planDescription": "Blue Value Gold",
        "productCode": "GOLD",
        "hiosPlanId": "46944AL0370001-00",
        "serviceType": "U65",
        "planYear": "2026",
        "onExchange": False,
    },
    {
        "planCode": "EAKS1CCBR",
        "planDescription": "Blue Value Gold",
        "productCode": "GOLD",
        "hiosPlanId": "46944AL0370001-01",
        "serviceType": "U65",
        "planYear": "2026",
        "onExchange": True,
    },
    {
        "planCode": "EAKTQCCBR",
        "planDescription": "Blue Standardized Bronze",
        "productCode": "BRONZE-STANDARD",
        "hiosPlanId": "46944AL0750001-00",
        "serviceType": "U65",
        "planYear": "2026",
        "onExchange": False,
    },
]

O65_PLANS = [
    {
        "planCode": "D122Y59R",
        "planDescription": "Blue Advantage Complete",
        "productCode": "MAPD",
        "hiosPlanId": "",
        "serviceType": "O65",
        "planYear": "2026",
        "onExchange": False,
    }
]

PHARMACY_RESULTS = {
    "35244": [
        {
            "pharmacyNpi": "1306704382",
            "name": "RIVERCHASE PHARMACY",
            "address": "3075 JOHN HAWKINS PKWY",
            "city": "HOOVER",
            "state": "AL",
            "zip": "35244",
            "phone": "2055366014",
        },
        {
            "pharmacyNpi": "1629409495",
            "name": "WALGREENS",
            "address": "1801 MONTGOMERY HWY",
            "city": "HOOVER",
            "state": "AL",
            "zip": "35244",
            "phone": "2059889118",
        },
        {
            "pharmacyNpi": "1043320740",
            "name": "COSTCO PHARMACY",
            "address": "3650 GALLERIA CIR",
            "city": "HOOVER",
            "state": "AL",
            "zip": "35244",
            "phone": "2059091041",
        },
    ],
    "35124": [
        {
            "pharmacyNpi": "1497797777",
            "name": "PUBLIX PHARMACY",
            "address": "1924 PELHAM PKWY",
            "city": "PELHAM",
            "state": "AL",
            "zip": "35124",
            "phone": "2055551000",
        },
        {
            "pharmacyNpi": "1518199991",
            "name": "PUBLIX PHARMACY",
            "address": "9200 HIGHWAY 119",
            "city": "ALABASTER",
            "state": "AL",
            "zip": "35007",
            "phone": "2055551100",
        },
        {
            "pharmacyNpi": "1992000012",
            "name": "WALGREENS",
            "address": "9458 HELENA RD",
            "city": "PELHAM",
            "state": "AL",
            "zip": "35124",
            "phone": "2055551200",
        },
    ],
}

COVERAGE_PROFILES = {
    "57844-0110-01": {
        "coverageDisplay": "Covered - Tier 4 (Non-Preferred Brand) - Quantity Limits Apply",
        "tierCode": "TIER_4:Non-Preferred Brand",
        "tierDescription": "TIER_4:Non-Preferred Brand",
        "pricing": {"1043320740": 2.85, "1629409495": 3.45, "1497797777": 2.39, "default": 2.39},
        "quantityLimitDetail": "Limited to Quantity 180 per 30 Days",
        "genericEquivalent": {
            "available": True,
            "drugDescription": "Amphetamine-Dextroamphetamine Oral Tablet 10 MG",
            "drugId": "31722-0157-01",
            "drugName": "Amphetamine-Dextroamphetamine",
        },
    },
    "54092-0383-01": {
        "coverageDisplay": "Covered - Tier 4 (Non-Preferred Brand) - Quantity Limits Apply",
        "tierCode": "TIER_4:Non-Preferred Brand",
        "tierDescription": "TIER_4:Non-Preferred Brand",
        "pricing": {"1043320740": 5.15, "1629409495": 5.85, "default": 5.15},
        "quantityLimitDetail": "Limited to Quantity 30 per 30 Days",
    },
    "00071-0155-23": {
        "coverageDisplay": "Covered - Tier 3 (Preferred Brand)",
        "tierCode": "TIER_3:Preferred Brand",
        "tierDescription": "TIER_3:Preferred Brand",
        "pricing": {"default": 6.10},
        "quantityLimitDetail": "",
    },
    "00003-0893-21": {
        "coverageDisplay": "Covered - Tier 3 (Preferred Brand)",
        "tierCode": "TIER_3:Preferred Brand",
        "tierDescription": "TIER_3:Preferred Brand",
        "pricing": {"default": None},
        "quantityLimitDetail": "",
    },
    "00003-0894-21": {
        "coverageDisplay": "Covered - Tier 3 (Preferred Brand)",
        "tierCode": "TIER_3:Preferred Brand",
        "tierDescription": "TIER_3:Preferred Brand",
        "pricing": {"default": None},
        "quantityLimitDetail": "",
    },
    "62756-0142-01": {
        "coverageDisplay": "Covered - Tier 1 (Preferred Generic)",
        "tierCode": "TIER_1:Preferred Generic",
        "tierDescription": "TIER_1:Preferred Generic",
        "pricing": {"default": 1.25},
        "quantityLimitDetail": "",
    },
    "00597-0152-30": {
        "coverageDisplay": "Covered - Tier 3 (Preferred Brand)",
        "tierCode": "TIER_3:Preferred Brand",
        "tierDescription": "TIER_3:Preferred Brand",
        "pricing": {"default": 22.10},
        "quantityLimitDetail": "",
    },
    "00597-0153-30": {
        "coverageDisplay": "Covered - Tier 3 (Preferred Brand)",
        "tierCode": "TIER_3:Preferred Brand",
        "tierDescription": "TIER_3:Preferred Brand",
        "pricing": {"default": 24.40},
        "quantityLimitDetail": "",
        "priorAuthorizationRequired": True,
    },
    "00169-4132-12": {
        "coverageDisplay": "Covered - Tier 3 (Preferred Brand) - Prior Authorization Required",
        "tierCode": "TIER_3:Preferred Brand",
        "tierDescription": "TIER_3:Preferred Brand",
        "pricing": {"default": 24.75},
        "quantityLimitDetail": "",
        "priorAuthorizationRequired": True,
    },
}


def find_drug(drug_id: str) -> dict[str, Any]:
    for drugs in DRUG_SEARCH_RESULTS.values():
        for drug in drugs:
            if drug["drugId"] == drug_id:
                return drug
    raise KeyError(drug_id)


class MockFormularyRegistry:
    """MCP registry double returning Java-MCP-shaped responses."""

    def __init__(self) -> None:
        self.calls_executed: list[dict[str, Any]] = []

    def names(self) -> list[str]:
        return TOOLS

    def list_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "description": name,
                "inputSchema": {"type": "object"},
                "x-agent-contract": {"version": "formulary-agent-result-v2"},
            }
            for name in TOOLS
        ]

    def capabilities(self) -> list[ToolCapability]:
        return [ToolCapability(name=name, description=name) for name in TOOLS]

    def invoke_many(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self._invoke(call) for call in calls]

    def _invoke(self, call: dict[str, Any]) -> dict[str, Any]:
        self.calls_executed.append(call)
        tool = call["tool"]
        args = call.get("args", {})
        result = getattr(self, f"_tool_{tool}")(args)
        return {"tool": tool, "args": args, "result": result, "success": True}

    def _tool_search_drugs(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("name", "")).lower()
        drugs = next((items for key, items in DRUG_SEARCH_RESULTS.items() if key in query), [])
        options = [option(item["drugDescription"], item["drugId"], item) for item in drugs]
        return {
            "found": bool(drugs),
            "query": args.get("name"),
            "serviceType": args.get("serviceType"),
            "totalFound": len(drugs),
            "drugs": drugs,
            "responseOptions": options,
            "agent": agent_envelope(
                "search_drugs",
                "selection_required" if len(drugs) != 1 else "resolved",
                context={} if len(drugs) != 1 else _drug_context(drugs[0]),
                options=options,
                selection_required=len(drugs) != 1,
            ),
        }

    def _tool_get_plans(self, args: dict[str, Any]) -> dict[str, Any]:
        service_type = str(args.get("serviceType", "")).upper()
        if service_type == "O65":
            plans = list(O65_PLANS)
        elif service_type == "U65":
            plans = list(U65_PLANS)
        else:
            plans = [*U65_PLANS, *O65_PLANS]
        plan_name = str(args.get("planName") or "").lower().strip()
        if plan_name:
            plans = [plan for plan in plans if plan_name in plan["planDescription"].lower()]
        resolved_service_types = sorted({plan["serviceType"] for plan in plans})
        resolved_service_type = resolved_service_types[0] if len(resolved_service_types) == 1 else service_type
        options = [
            option(
                _plan_label(plan),
                plan["planCode"],
                plan,
            )
            for plan in plans
        ]
        return {
            "found": bool(plans),
            "year": args.get("year"),
            "serviceType": resolved_service_type,
            "totalPlans": len(plans),
            "plans": plans,
            "responseOptions": options,
            "agent": agent_envelope(
                "get_plans",
                "selection_required" if len(plans) != 1 else "resolved",
                context=(
                    {"serviceType": resolved_service_type, "year": args.get("year")}
                    if len(plans) != 1 and resolved_service_type
                    else {}
                    if len(plans) != 1
                    else {**_plan_context(plans[0]), "planUserConfirmed": bool(plan_name)}
                ),
                options=options,
                selection_required=len(plans) != 1,
            ),
        }

    def _tool_find_pharmacy(self, args: dict[str, Any]) -> dict[str, Any]:
        zip_code = str(args.get("zipCode", ""))
        pharmacies = PHARMACY_RESULTS.get(zip_code, [])
        options = [
            option(
                f"{item['name']} - {item['address']}, {item['city']}",
                item["pharmacyNpi"],
                item,
            )
            for item in pharmacies
        ]
        return {
            "found": bool(pharmacies),
            "zipCode": zip_code,
            "radius": args.get("radius"),
            "totalFound": len(pharmacies),
            "pharmacies": pharmacies,
            "responseOptions": options,
            "agent": agent_envelope(
                "find_pharmacy",
                "selection_required" if len(pharmacies) != 1 else "resolved",
                context={"zipCode": zip_code, "radius": args.get("radius")},
                options=options,
                selection_required=len(pharmacies) != 1,
            ),
        }

    def _tool_check_drug_coverage(self, args: dict[str, Any]) -> dict[str, Any]:
        drug = find_drug(args["drugId"])
        profile = COVERAGE_PROFILES[args["drugId"]]
        pharmacy_npi = str(args.get("pharmacyNpi") or "")
        is_o65 = str(args.get("serviceType")).upper() == "O65"
        price = None if is_o65 else profile["pricing"].get(pharmacy_npi, profile["pricing"].get("default"))
        plan = _find_plan(args["planCode"])
        context = {
            "serviceType": args["serviceType"],
            "drugId": args["drugId"],
            "drugName": drug["drugName"],
            "drugDescription": drug["drugDescription"],
            "planCode": args["planCode"],
            "planDescription": plan["planDescription"],
            "year": args["year"],
            "lastCoverageDisplay": profile["coverageDisplay"],
        }
        if pharmacy_npi:
            context["pharmacyNpi"] = pharmacy_npi

        utilization = {
            "priorAuthorizationRequired": bool(profile.get("priorAuthorizationRequired")),
            "stepTherapyRequired": False,
            "quantityLimitsApply": bool(profile.get("quantityLimitDetail")),
            "quantityLimitDetail": profile.get("quantityLimitDetail", ""),
        }
        pricing = {
            "available": price is not None,
            "totalPatientCost": price,
            "copay": 0 if price is not None else None,
            "totalCost": round(float(price) * 2.5, 2) if price is not None else None,
        }
        result = {
            "found": True,
            "covered": True,
            "drugName": drug["drugName"],
            "drugDescription": drug["drugDescription"],
            "drugId": args["drugId"],
            "planCode": args["planCode"],
            "planYear": args["year"],
            "serviceType": args["serviceType"],
            "planDescription": plan["planDescription"],
            "coverageDisplay": profile["coverageDisplay"],
            "tierCode": profile["tierCode"],
            "tierDescription": profile["tierDescription"],
            "utilizationManagement": utilization,
            "planPricing": {"postDeductable": pricing} if price is not None else {},
            "pricingNote": "Pricing is not available for Medicare (O65) plans." if is_o65 else "Pricing shown is an estimate based on your selected pharmacy. Actual cost may vary.",
            "isBrandedDrug": not drug["isGeneric"],
            "coverageSummary": {
                "drugName": drug["drugName"],
                "drugDescription": drug["drugDescription"],
                "planDescription": plan["planDescription"],
                "covered": True,
                "coverageDisplay": profile["coverageDisplay"],
                "tierDescription": profile["tierDescription"],
                "restrictions": _restrictions(utilization),
                "pricing": pricing,
            },
            "agent": agent_envelope("check_drug_coverage", "final_answer_ready", context=context),
        }
        if pharmacy_npi:
            result["pharmacyNpi"] = pharmacy_npi
        if profile.get("genericEquivalent"):
            result["genericEquivalent"] = profile["genericEquivalent"]
        return result


def _drug_context(drug: dict[str, Any]) -> dict[str, Any]:
    return {
        "drugId": drug["drugId"],
        "drugName": drug["drugName"],
        "drugDescription": drug["drugDescription"],
    }


def _plan_context(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "planCode": plan["planCode"],
        "planDescription": plan["planDescription"],
        "year": plan["planYear"],
        "serviceType": plan["serviceType"],
    }


def _plan_label(plan: dict[str, Any]) -> str:
    if plan["serviceType"] == "U65":
        exchange = "on-exchange" if plan["onExchange"] else "off-exchange"
        return f"{plan['planDescription']} {exchange}"
    return plan["planDescription"]


def _find_plan(plan_code: str) -> dict[str, Any]:
    for plan in U65_PLANS + O65_PLANS:
        if plan["planCode"] == plan_code:
            return plan
    raise KeyError(plan_code)


def _restrictions(utilization: dict[str, Any]) -> list[str]:
    restrictions = []
    if utilization["priorAuthorizationRequired"]:
        restrictions.append("Prior authorization required")
    if utilization["stepTherapyRequired"]:
        restrictions.append("Step therapy required")
    if utilization["quantityLimitsApply"]:
        restrictions.append(utilization["quantityLimitDetail"] or "Quantity limits apply")
    return restrictions
