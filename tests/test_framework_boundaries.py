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


def test_formulary_policy_resets_new_drug_different_pharmacy_context():
    policy = FormularyDomainPolicy()
    ctx = {
        "serviceType": "U65",
        "year": "2026",
        "planCode": "EAKS0CCBR",
        "drugId": "00003-0893-21",
        "drugName": "ELIQUIS",
        "drugDescription": "Eliquis Oral Tablet 5 MG",
        "pharmacyNpi": "1043320740",
        "pharmacyName": "COSTCO PHARMACY",
        "pharmacyUserConfirmed": True,
        "optionHistory": {
            "search_drugs": [{"label": "Eliquis Oral Tablet 5 MG", "value": "00003-0893-21"}],
            "find_pharmacy": [{"label": "COSTCO PHARMACY", "value": "1043320740"}],
            "get_plans": [{"label": "Blue Value Gold", "value": "EAKS0CCBR"}],
        },
    }

    prepared = policy.prepare_turn_context(
        message="check for adderal at different pharmacy",
        session_context=ctx,
    )

    assert prepared["pendingDrugName"] == "adderal"
    assert prepared["pharmacyChangeRequested"] is True
    assert prepared["previousDrugId"] == "00003-0893-21"
    assert prepared["previousPharmacyNpi"] == "1043320740"
    assert "drugId" not in prepared
    assert "pharmacyNpi" not in prepared
    assert set(prepared["optionHistory"]) == {"get_plans"}
    assert prepared["planCode"] == "EAKS0CCBR"


def test_formulary_policy_replaces_stale_coverage_with_drug_search():
    policy = FormularyDomainPolicy()
    session_context = policy.prepare_turn_context(
        message="check for adderal at different pharmacy",
        session_context={
            "serviceType": "U65",
            "year": "2026",
            "planCode": "EAKS0CCBR",
            "drugId": "00003-0893-21",
            "drugName": "ELIQUIS",
            "pharmacyNpi": "1043320740",
        },
    )

    adjusted = policy.adjust_tool_calls(
        [
            {
                "tool": "check_drug_coverage",
                "args": {
                    "drugId": "00003-0893-21",
                    "planCode": "EAKS0CCBR",
                    "year": "2026",
                    "serviceType": "U65",
                    "pharmacyNpi": "1043320740",
                },
            }
        ],
        session_context=session_context,
        tool_results=[],
    )

    assert adjusted == [
        {"tool": "search_drugs", "args": {"name": "adderal", "serviceType": "U65"}}
    ]


def test_formulary_policy_searches_single_drug_without_zip_and_blocks_coverage():
    policy = FormularyDomainPolicy()
    session_context = policy.prepare_turn_context(
        message="Is Eliquis covered?",
        session_context={
            "serviceType": "U65",
            "year": "2026",
            "planCode": "EAKS0CCBR",
        },
    )

    adjusted = policy.adjust_tool_calls(
        [
            {
                "tool": "check_drug_coverage",
                "args": {
                    "drugId": "made-up-drug",
                    "planCode": "EAKS0CCBR",
                    "year": "2026",
                    "serviceType": "U65",
                    "pharmacyNpi": "made-up-npi",
                },
            }
        ],
        session_context=session_context,
        tool_results=[],
    )

    assert session_context["pendingDrugNames"] == ["eliquis"]
    assert "pendingPharmacyZipCode" not in session_context
    assert adjusted == [
        {"tool": "search_drugs", "args": {"name": "eliquis", "serviceType": "U65"}}
    ]


def test_formulary_policy_resolves_parent_plan_name_before_drug_search():
    policy = FormularyDomainPolicy()
    session_context = policy.prepare_turn_context(
        message="Is Eliquis covered?",
        session_context={
            "planName": "Blue Advantage Complete",
            "year": "2026",
        },
    )

    adjusted = policy.adjust_tool_calls(
        [
            {"tool": "get_plans", "args": {"serviceType": "U65", "year": "2026"}},
            {"tool": "get_plans", "args": {"serviceType": "O65", "year": "2026"}},
            {"tool": "search_drugs", "args": {"name": "eliquis", "serviceType": "O65"}},
        ],
        session_context=session_context,
        tool_results=[],
    )

    assert session_context["pendingPlanName"] == "Blue Advantage Complete"
    assert session_context["pendingDrugNames"] == ["eliquis"]
    assert adjusted == [
        {
            "tool": "get_plans",
            "args": {"year": "2026", "planName": "Blue Advantage Complete"},
        }
    ]


def test_formulary_policy_searches_after_plan_name_resolves_service_type():
    policy = FormularyDomainPolicy()
    session_context = policy.prepare_turn_context(
        message="Is Eliquis covered?",
        session_context={
            "planName": "Blue Advantage Complete",
            "planCode": "D122Y59R",
            "planDescription": "Blue Advantage Complete",
            "serviceType": "O65",
            "year": "2026",
        },
    )

    adjusted = policy.adjust_tool_calls(
        [],
        session_context=session_context,
        tool_results=[],
    )

    assert adjusted == [
        {"tool": "search_drugs", "args": {"name": "eliquis", "serviceType": "O65"}}
    ]


def test_formulary_policy_searches_multiple_drugs_without_zip():
    policy = FormularyDomainPolicy()
    session_context = policy.prepare_turn_context(
        message="check Lipitor and Metformin costs",
        session_context={
            "serviceType": "U65",
            "year": "2026",
            "planCode": "EAKS0CCBR",
        },
    )

    adjusted = policy.adjust_tool_calls(
        [],
        session_context=session_context,
        tool_results=[],
    )

    assert session_context["pendingDrugNames"] == ["lipitor", "metformin"]
    assert adjusted == [
        {"tool": "search_drugs", "args": {"name": "lipitor", "serviceType": "U65"}},
        {"tool": "search_drugs", "args": {"name": "metformin", "serviceType": "U65"}},
    ]


def test_formulary_policy_searches_drugs_and_named_pharmacies_with_zip():
    policy = FormularyDomainPolicy()
    session_context = policy.prepare_turn_context(
        message="check Lipitor 10 mg and Metformin 500 mg at CVS and Walgreens zip 35124",
        session_context={
            "serviceType": "U65",
            "year": "2026",
            "planCode": "EAKS0CCBR",
        },
    )

    adjusted = policy.adjust_tool_calls(
        [],
        session_context=session_context,
        tool_results=[],
    )

    assert session_context["pendingDrugNames"] == ["lipitor", "metformin"]
    assert session_context["pendingPharmacyZipCode"] == "35124"
    assert session_context["pendingPharmacyNames"] == ["CVS", "Walgreens"]
    assert adjusted == [
        {"tool": "search_drugs", "args": {"name": "lipitor", "serviceType": "U65"}},
        {"tool": "search_drugs", "args": {"name": "metformin", "serviceType": "U65"}},
        {
            "tool": "find_pharmacy",
            "args": {"zipCode": "35124", "radius": 5, "pharmacyName": "CVS"},
        },
        {
            "tool": "find_pharmacy",
            "args": {"zipCode": "35124", "radius": 5, "pharmacyName": "Walgreens"},
        },
    ]


def test_formulary_policy_remembers_mixed_dose_hints_but_searches_bare_names():
    policy = FormularyDomainPolicy()
    session_context = policy.prepare_turn_context(
        message="check Lipitor 10 mg and Metformin at CVS and Walgreens zip 35124",
        session_context={
            "serviceType": "U65",
            "year": "2026",
            "planCode": "EAKS0CCBR",
        },
    )

    adjusted = policy.adjust_tool_calls(
        [],
        session_context=session_context,
        tool_results=[],
    )

    assert session_context["pendingDrugNames"] == ["lipitor", "metformin"]
    assert session_context["pendingDrugDoseHints"] == {
        "lipitor": {"strengthHints": ["10 mg"]}
    }
    assert adjusted[:2] == [
        {"tool": "search_drugs", "args": {"name": "lipitor", "serviceType": "U65"}},
        {"tool": "search_drugs", "args": {"name": "metformin", "serviceType": "U65"}},
    ]


def test_formulary_policy_extracts_real_user_utterance_shapes():
    policy = FormularyDomainPolicy()
    base_context = {
        "serviceType": "U65",
        "year": "2026",
        "planCode": "EAKS0CCBR",
    }

    examples = [
        ("How much will I pay for Ozempic?", ["ozempic"], None, None),
        ("Does my plan have a quantity limit for Ozempic?", ["ozempic"], None, None),
        ("Is there any step therapy requirement for Eliquis?", ["eliquis"], None, None),
        ("Check the price of Eliquis at Walgreens near me.", ["eliquis"], ["Walgreens"], None),
        ("Compare the price of Jardiance at CVS and Walgreens.", ["jardiance"], ["CVS", "Walgreens"], None),
        ("Which nearby pharmacy has the lowest price for Eliquis?", ["eliquis"], None, None),
        ("Check Metformin also.", ["metformin"], None, None),
        ("My plan changed. Can you check Jardiance coverage under my new Gold plan?", ["jardiance"], None, "gold plan"),
    ]

    for message, expected_drugs, expected_pharmacies, expected_plan in examples:
        session_context = policy.prepare_turn_context(
            message=message,
            session_context=dict(base_context),
        )

        assert session_context["pendingDrugNames"] == expected_drugs
        if expected_pharmacies:
            assert session_context["pendingPharmacyNames"] == expected_pharmacies
        if expected_plan:
            assert session_context["pendingPlanName"] == expected_plan
            assert "planCode" not in session_context


def test_formulary_policy_preserves_dose_and_form_hints_from_real_user_utterances():
    policy = FormularyDomainPolicy()
    base_context = {
        "serviceType": "U65",
        "year": "2026",
        "planCode": "EAKS0CCBR",
    }

    correction_context = policy.prepare_turn_context(
        message="I meant Eliquis 5 mg, not 2.5 mg.",
        session_context={
            **base_context,
            "drugId": "00003-0893-21",
            "drugName": "ELIQUIS",
        },
    )
    assert correction_context["pendingDrugNames"] == ["eliquis"]
    assert correction_context["pendingDrugDoseHints"] == {
        "eliquis": {"strengthHints": ["5 mg"]}
    }
    assert "drugId" not in correction_context

    followup_context = policy.prepare_turn_context(
        message="What about Jardiance 25 mg?",
        session_context=base_context,
    )
    assert followup_context["pendingDrugNames"] == ["jardiance"]
    assert followup_context["pendingDrugDoseHints"] == {
        "jardiance": {"strengthHints": ["25 mg"]}
    }

    form_context = policy.prepare_turn_context(
        message="Does the injectable form of Ozempic have any restrictions?",
        session_context=base_context,
    )
    assert form_context["pendingDrugNames"] == ["ozempic"]
    assert form_context["pendingDrugDoseHints"] == {
        "ozempic": {"formHints": ["injectable"]}
    }


def test_formulary_policy_auto_resolves_exact_dose_from_java_options():
    policy = FormularyDomainPolicy()
    session_context = policy.prepare_turn_context(
        message="Is Lipitor 10 mg covered?",
        session_context={
            "serviceType": "U65",
            "year": "2026",
            "planCode": "EAKS0CCBR",
        },
    )
    search_result = {
        "tool": "search_drugs",
        "success": True,
        "args": {"name": "lipitor", "serviceType": "U65"},
        "result": {
            "found": True,
            "query": "lipitor",
            "serviceType": "U65",
            "drugs": [
                {
                    "drugId": "00071-0155-23",
                    "drugName": "LIPITOR",
                    "drugDescription": "Lipitor Oral Tablet 10 MG",
                    "doseForm": "Tablet",
                },
                {
                    "drugId": "00071-0156-23",
                    "drugName": "LIPITOR",
                    "drugDescription": "Lipitor Oral Tablet 20 MG",
                    "doseForm": "Tablet",
                },
            ],
            "agent": {"contextUpdates": {}, "responseOptions": []},
        },
    }

    policy.merge_tool_results_into_context(session_context, [search_result])

    assert session_context["drugId"] == "00071-0155-23"
    assert session_context["drugDescription"] == "Lipitor Oral Tablet 10 MG"


def test_formulary_policy_supports_look_for_without_misreading_option_selection():
    policy = FormularyDomainPolicy()
    session_context = policy.prepare_turn_context(
        message="look for Ozempic near 35209",
        session_context={
            "serviceType": "U65",
            "year": "2026",
            "planCode": "EAKS0CCBR",
        },
    )

    adjusted = policy.adjust_tool_calls(
        [],
        session_context=session_context,
        tool_results=[],
    )

    assert session_context["pendingDrugNames"] == ["ozempic"]
    assert adjusted == [
        {"tool": "search_drugs", "args": {"name": "ozempic", "serviceType": "U65"}},
        {"tool": "find_pharmacy", "args": {"zipCode": "35209", "radius": 5}},
    ]

    selection_context = policy.prepare_turn_context(
        message="I want to look for option 1",
        session_context={
            "serviceType": "U65",
            "year": "2026",
            "drugId": "57844-0110-01",
            "drugName": "ADDERALL",
        },
    )

    assert "pendingDrugNames" not in selection_context
    assert selection_context["drugId"] == "57844-0110-01"


def test_formulary_policy_blocks_coverage_while_pharmacy_lookup_runs():
    policy = FormularyDomainPolicy()
    session_context = policy.prepare_turn_context(
        message="use CVS near 35244",
        session_context={
            "serviceType": "U65",
            "year": "2026",
            "planCode": "EAKS0CCBR",
            "drugId": "57844-0110-01",
        },
    )

    adjusted = policy.adjust_tool_calls(
        [
            {
                "tool": "check_drug_coverage",
                "args": {
                    "drugId": "57844-0110-01",
                    "planCode": "EAKS0CCBR",
                    "year": "2026",
                    "serviceType": "U65",
                    "pharmacyNpi": "1234567890",
                },
            }
        ],
        session_context=session_context,
        tool_results=[],
    )

    assert adjusted == [
        {
            "tool": "find_pharmacy",
            "args": {"zipCode": "35244", "radius": 5, "pharmacyName": "CVS"},
        }
    ]


def test_formulary_policy_mid_session_new_drug_keeps_confirmed_pharmacy():
    policy = FormularyDomainPolicy()
    session_context = policy.prepare_turn_context(
        message="now check metformin",
        session_context={
            "serviceType": "U65",
            "year": "2026",
            "planCode": "EAKS0CCBR",
            "drugId": "00003-0893-21",
            "drugName": "ELIQUIS",
            "pharmacyNpi": "1043320740",
            "pharmacyName": "COSTCO PHARMACY",
        },
    )

    adjusted = policy.adjust_tool_calls(
        [
            {
                "tool": "check_drug_coverage",
                "args": {
                    "drugId": "00003-0893-21",
                    "planCode": "EAKS0CCBR",
                    "year": "2026",
                    "serviceType": "U65",
                    "pharmacyNpi": "1043320740",
                },
            }
        ],
        session_context=session_context,
        tool_results=[],
    )

    assert session_context["pendingDrugNames"] == ["metformin"]
    assert session_context["previousDrugId"] == "00003-0893-21"
    assert session_context["pharmacyNpi"] == "1043320740"
    assert "drugId" not in session_context
    assert adjusted == [
        {"tool": "search_drugs", "args": {"name": "metformin", "serviceType": "U65"}}
    ]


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
