from __future__ import annotations


class FakeJavaMCP:
    """Deterministic Java MCP double with realistic tool envelopes.

    It supports plan lookup, dose-aware drug ambiguity, pharmacy-chain filtering,
    U65 pricing, O65 coverage-only behavior, and controlled failure injection.
    """

    DRUGS = {
        "jardiance": [
            {"drugId": "11111-1111-11", "drugName": "Jardiance", "drugDescription": "Jardiance 10 mg tablet", "doseForm": "tablet"},
            {"drugId": "11111-1111-25", "drugName": "Jardiance", "drugDescription": "Jardiance 25 mg tablet", "doseForm": "tablet"},
        ],
        "eliquis": [
            {"drugId": "22222-2222-25", "drugName": "Eliquis", "drugDescription": "Eliquis 2.5 mg tablet", "doseForm": "tablet"},
            {"drugId": "22222-2222-22", "drugName": "Eliquis", "drugDescription": "Eliquis 5 mg tablet", "doseForm": "tablet"},
        ],
        "metformin": [
            {"drugId": "33333-3333-33", "drugName": "Metformin", "drugDescription": "Metformin 500 mg tablet", "doseForm": "tablet"},
            {"drugId": "33333-3333-34", "drugName": "Metformin", "drugDescription": "Metformin 1000 mg tablet", "doseForm": "tablet"},
        ],
        "ozempic": [
            {"drugId": "44444-4444-25", "drugName": "Ozempic", "drugDescription": "Ozempic 0.25 mg injection", "doseForm": "injection"},
            {"drugId": "44444-4444-50", "drugName": "Ozempic", "drugDescription": "Ozempic 0.5 mg injection", "doseForm": "injection"},
            {"drugId": "44444-4444-10", "drugName": "Ozempic", "drugDescription": "Ozempic 1 mg injection", "doseForm": "injection"},
        ],
        "lipitor": [
            {"drugId": "55555-5555-10", "drugName": "Lipitor", "drugDescription": "Lipitor 10 mg tablet", "doseForm": "tablet"},
        ],
        "lisinopril": [
            {"drugId": "66666-6666-10", "drugName": "Lisinopril", "drugDescription": "Lisinopril 10 mg tablet", "doseForm": "tablet"},
        ],
    }

    PHARMACIES = [
        {"pharmacyNpi": "1234567890", "name": "CVS Pharmacy", "address": "1 Main St", "city": "Pelham", "state": "AL"},
        {"pharmacyNpi": "0987654321", "name": "Walgreens", "address": "2 Main St", "city": "Pelham", "state": "AL"},
        {"pharmacyNpi": "1112223334", "name": "Publix Pharmacy", "address": "3 Main St", "city": "Pelham", "state": "AL"},
    ]

    def __init__(self, service_type: str = "U65", *, fail_tool: str | None = None, no_drug: str | None = None):
        self.service_type = service_type
        self.fail_tool = fail_tool
        self.no_drug = no_drug.lower() if no_drug else None
        self.calls: list[tuple[str, dict]] = []

    async def list_tools(self):
        return {
            "tools": [],
            "x-response-hints": [
                "Never show internal IDs.",
                "Include disclaimer.",
                "Only report MCP facts.",
            ],
        }

    async def call_tool(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        if self.fail_tool == name:
            raise RuntimeError(f"Injected {name} failure")

        if name == "get_plans":
            return {
                "plans": [
                    {
                        "planCode": "PLAN1",
                        "planDescription": arguments.get("planName", "Blue Value Gold"),
                        "serviceType": self.service_type,
                        "year": arguments["year"],
                    }
                ],
                "agent": {
                    "contextUpdates": {
                        "planCode": "PLAN1",
                        "serviceType": self.service_type,
                        "planUserConfirmed": True,
                    }
                },
            }

        if name == "search_drugs":
            key = arguments["name"].strip().lower()
            if key == self.no_drug:
                return {"found": False, "drugs": []}
            drugs = [dict(d) for d in self.DRUGS.get(key, [])]
            return {
                "found": bool(drugs),
                "query": key,
                "totalFound": len(drugs),
                "bestMatch": len(drugs) == 1,
                "drugs": drugs,
                "agent": {"selectionRequired": len(drugs) != 1},
            }

        if name == "find_pharmacy":
            requested = [x.strip().lower() for x in arguments.get("pharmacyName", "").split(",") if x.strip()]
            pharmacies = [dict(p) for p in self.PHARMACIES]
            if requested:
                pharmacies = [p for p in pharmacies if any(token in p["name"].lower() for token in requested)]
            for p in pharmacies:
                p["zip"] = arguments["zipCode"]
            return {
                "found": bool(pharmacies),
                "pharmacies": pharmacies,
                "agent": {"selectionRequired": len(pharmacies) != 1},
            }

        if name == "check_drug_coverage":
            drug_id = arguments["drugId"]
            drug = next((d for values in self.DRUGS.values() for d in values if d["drugId"] == drug_id), None)
            drug_name = drug["drugName"] if drug else "Unknown"
            price_by_npi = {"1234567890": "45.00", "0987654321": "51.00", "1112223334": "43.00"}
            result = {
                "found": True,
                "drugName": drug_name,
                "drugDescription": drug["drugDescription"] if drug else drug_name,
                "covered": drug_name != "Ozempic",
                "coverageDisplay": "Not covered" if drug_name == "Ozempic" else "Covered",
                "tierDescription": "Tier 3" if drug_name == "Jardiance" else "Tier 2",
                "utilizationManagement": {
                    "priorAuthorizationRequired": drug_name == "Ozempic",
                    "stepTherapyRequired": drug_name == "Jardiance",
                    "quantityLimitsApply": drug_name in {"Ozempic", "Eliquis"},
                },
            }
            if self.service_type == "U65":
                result["planPricing"] = {
                    "postDeductable": {
                        "available": True,
                        "totalPatientCost": price_by_npi[arguments["pharmacyNpi"]],
                    }
                }
            else:
                result["pricingNote"] = "Pricing is not available for Medicare (O65) plans."
            return result

        if name == "validate_coverage_readiness":
            is_o65 = arguments["serviceType"] == "O65"
            ready = bool(arguments.get("drugId") and arguments.get("planCode") and (is_o65 or arguments.get("pharmacyNpi")))
            return {"ready": ready}

        raise AssertionError(name)
