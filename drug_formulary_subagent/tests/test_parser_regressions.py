import pytest
from drug_agent.dspy_modules import RequestInterpreter


@pytest.mark.parametrize(
    "message,intent,drugs,strengths,pharmacies,zip_code",
    [
        ("Is Jardiance 10 mg covered at CVS near 35244?", "coverage", ["Jardiance"], ["10 mg"], ["CVS"], "35244"),
        ("How much is Eliquis 5 mg at CVS 35244?", "pricing", ["Eliquis"], ["5 mg"], ["CVS"], "35244"),
        ("Compare Jardiance 10 mg and Eliquis 5 mg at CVS and Walgreens, 35244", "pricing", ["Jardiance", "Eliquis"], ["10 mg", "5 mg"], ["CVS", "Walgreens"], "35244"),
        ("Check Metformin 500 mg and Ozempic 1 mg at Walgreens 35244", "coverage", ["Metformin", "Ozempic"], ["500 mg", "1 mg"], ["Walgreens"], "35244"),
        ("What tier is Lipitor?", "tier", ["Lipitor"], [None], [], None),
        ("Does Ozempic 0.5 mg need approval at Publix 35244?", "prior_authorization", ["Ozempic"], ["0.5 mg"], ["Publix"], "35244"),
        ("Is there a quantity limit for Eliquis 5 mg?", "quantity_limit", ["Eliquis"], ["5 mg"], [], None),
        ("Show restrictions for Jardiance 25 mg", "restrictions", ["Jardiance"], ["25 mg"], [], None),
        ("Which pharmacy is cheapest for Lipitor near 35244?", "pricing", ["Lipitor"], [None], [], "35244"),
    ],
)
def test_rule_based_parser_common_requests(message, intent, drugs, strengths, pharmacies, zip_code):
    parsed = RequestInterpreter.rule_based(message, {})
    assert parsed.intent == intent
    assert [d.name for d in parsed.drugs] == drugs
    assert [d.strength for d in parsed.drugs] == strengths
    assert parsed.pharmacy_names == pharmacies
    assert parsed.zip_code == zip_code


def test_explanation_request_has_no_fake_drug():
    parsed = RequestInterpreter.rule_based("What does prior authorization mean?", {})
    assert parsed.intent == "explain_term"
    assert parsed.request_type == "related_general_question"
    assert parsed.drugs == []


def test_pending_selection_extracts_multiple_numbers():
    parsed = RequestInterpreter.rule_based("Jardiance option 1 and Eliquis option 2", {"pending_selection": {"kind": "drug"}})
    assert parsed.request_type == "clarification_answer"
    assert parsed.selected_option_numbers == [1, 2]
