"""Representative evaluation scenarios for the drug formulary agent."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.agent.formulary_planner import FormularyEntities


@dataclass(frozen=True)
class EvaluationScenario:
    name: str
    query: str
    entities: FormularyEntities
    expected_tools: list[str]
    forbidden_tools: list[str] = field(default_factory=list)
    expected_clarification_fields: list[str] = field(default_factory=list)


CORE_EVALUATION_SCENARIOS: list[EvaluationScenario] = [
    EvaluationScenario(
        name="u65_single_drug_coverage",
        query="Is Ozempic covered for U65 in 2026 near 35203 within 10 miles?",
        entities=FormularyEntities(
            drug_names=["Ozempic"],
            service_type="U65",
            year="2026",
            zipcode="35203",
            radius=10,
        ),
        expected_tools=["find_pharmacy", "search_drugs", "get_plans", "check_drug_coverage"],
    ),
    EvaluationScenario(
        name="o65_single_drug_coverage",
        query="Is Eliquis covered for O65 in 2026?",
        entities=FormularyEntities(drug_names=["Eliquis"], service_type="O65", year="2026"),
        expected_tools=["search_drugs", "get_plans", "check_drug_coverage"],
        forbidden_tools=["find_pharmacy"],
    ),
    EvaluationScenario(
        name="u65_pricing",
        query="What is the price of Jardiance for U65 near 35203?",
        entities=FormularyEntities(
            drug_names=["Jardiance"],
            service_type="U65",
            year="2026",
            zipcode="35203",
            radius=10,
            pricing_requested=True,
        ),
        expected_tools=["find_pharmacy", "search_drugs", "get_plans", "check_drug_coverage"],
    ),
    EvaluationScenario(
        name="o65_no_pricing_pharmacy",
        query="What is the price of Jardiance for O65?",
        entities=FormularyEntities(drug_names=["Jardiance"], service_type="O65", year="2026", pricing_requested=True),
        expected_tools=["search_drugs", "get_plans", "check_drug_coverage"],
        forbidden_tools=["find_pharmacy"],
    ),
    EvaluationScenario(
        name="u65_multi_drug",
        query="Check coverage for Ozempic, Mounjaro, and Wegovy for U65 in 2026 near 35203.",
        entities=FormularyEntities(
            drug_names=["Ozempic", "Mounjaro", "Wegovy"],
            service_type="U65",
            year="2026",
            zipcode="35203",
            radius=10,
        ),
        expected_tools=[
            "find_pharmacy",
            "search_drugs",
            "search_drugs",
            "search_drugs",
            "get_plans",
            "check_drug_coverage",
            "check_drug_coverage",
            "check_drug_coverage",
        ],
    ),
    EvaluationScenario(
        name="missing_zipcode",
        query="Is Ozempic covered for U65 in 2026?",
        entities=FormularyEntities(drug_names=["Ozempic"], service_type="U65", year="2026"),
        expected_tools=[],
        expected_clarification_fields=["zipcode", "radius"],
    ),
    EvaluationScenario(
        name="missing_service_type",
        query="Is Ozempic covered in 2026?",
        entities=FormularyEntities(drug_names=["Ozempic"], year="2026"),
        expected_tools=[],
        expected_clarification_fields=["serviceType"],
    ),
    EvaluationScenario(
        name="prior_authorization",
        query="Does Wegovy require prior authorization for U65?",
        entities=FormularyEntities(
            drug_names=["Wegovy"],
            service_type="U65",
            year="2026",
            zipcode="35203",
            radius=10,
            prior_authorization_requested=True,
        ),
        expected_tools=["find_pharmacy", "search_drugs", "get_plans", "check_drug_coverage"],
    ),
    EvaluationScenario(
        name="restrictions_o65",
        query="What restrictions apply to Eliquis for O65?",
        entities=FormularyEntities(
            drug_names=["Eliquis"],
            service_type="O65",
            year="2026",
            restrictions_requested=True,
        ),
        expected_tools=["search_drugs", "get_plans", "check_drug_coverage"],
        forbidden_tools=["find_pharmacy"],
    ),
    EvaluationScenario(
        name="alternatives_u65",
        query="What are cheaper alternatives to Ozempic for U65 near 35203?",
        entities=FormularyEntities(
            drug_names=["Ozempic"],
            service_type="U65",
            year="2026",
            zipcode="35203",
            radius=10,
            alternatives_requested=True,
            pricing_requested=True,
        ),
        expected_tools=["find_pharmacy", "search_drugs", "get_plans", "check_drug_coverage"],
    ),
]

