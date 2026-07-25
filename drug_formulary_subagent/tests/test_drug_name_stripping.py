from __future__ import annotations

import pytest

from drug_agent.dspy_modules import RequestInterpreter
from drug_agent.models import DrugMention, ParsedRequest

EXAMPLES = [
    ("Show me the coverage results for Lipitor?", [("Lipitor", None)], "coverage", []),
    ("Give me coverage details for Jardiance.", [("Jardiance", None)], "coverage", []),
    ("Tell me whether Eliquis is covered.", [("Eliquis", None)], "coverage", []),
    ("Can you look up Ozempic for me?", [("Ozempic", None)], "coverage", []),
    ("Show coverage for Lipitor and Metformin.", [("Lipitor", None), ("Metformin", None)], "coverage", []),
    ("Check Jardiance 10 mg and Eliquis 5 mg.", [("Jardiance", "10 mg"), ("Eliquis", "5 mg")], "coverage", []),
    ("Give me details for Jardiance 10 mg.", [("Jardiance", "10 mg")], "coverage", []),
    ("How much is Ozempic 0.5 mg at CVS?", [("Ozempic", "0.5 mg")], "pricing", ["CVS"]),
    ("Could you show me formulary information about Lipitor?", [("Lipitor", None)], "coverage", []),
    ("What tier is Lipitor?", [("Lipitor", None)], "tier", []),
    ("Please show me the coverage details for Atorvastatin 20 mg tablet.", [("Atorvastatin", "20 mg")], "coverage", []),
    ("Tell me the price of Eliquis 5 mg at Walgreens.", [("Eliquis", "5 mg")], "pricing", ["Walgreens"]),
]

@pytest.mark.parametrize("message,expected,intent,pharmacies", EXAMPLES)
def test_rule_parser_strips_request_language(message, expected, intent, pharmacies):
    parsed = RequestInterpreter()(message, {})
    assert [(d.name, d.strength) for d in parsed.drugs] == expected
    assert parsed.intent == intent
    assert parsed.pharmacy_names == pharmacies

@pytest.mark.parametrize(
    "candidate,expected",
    [
        ("me the coverage results for Lipitor", "Lipitor"),
        ("the details for Jardiance 10 mg", "Jardiance"),
        ("coverage information about Eliquis", "Eliquis"),
        ("price of Ozempic 0.5 mg injection", "Ozempic"),
        ("show me formulary details for Metformin", "Metformin"),
    ],
)
def test_post_llm_normalizer_repairs_malformed_candidate(candidate, expected):
    interpreter = RequestInterpreter()
    parsed = ParsedRequest(drugs=[DrugMention(name=candidate)])
    sanitized = interpreter._sanitize_parsed(parsed, candidate)
    assert [d.name for d in sanitized.drugs] == [expected]

def test_suspicious_unrepairable_candidate_is_rejected():
    interpreter = RequestInterpreter()
    parsed = ParsedRequest(drugs=[DrugMention(name="show me coverage results")])
    sanitized = interpreter._sanitize_parsed(parsed, "show me coverage results")
    assert sanitized.drugs == []
