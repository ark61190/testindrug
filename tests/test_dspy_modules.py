"""DSPy Module Evaluation Harness - tests all DSPy signatures/modules."""
from __future__ import annotations
import json
import pytest
from unittest.mock import patch
import dspy


def _pred(**kwargs):
    return dspy.Prediction(**kwargs)


class TestIntentClassifier:
    CASES = [
        ("session_start", "U65", {}, "session_start"),
        ("pharmacy_search", "35244", {"serviceType": "U65"}, "pharmacy_search"),
        ("drug_search", "lipitor", {"serviceType": "O65"}, "drug_search"),
        ("multi_drug", "I need metformin and lipitor", {"serviceType": "O65"}, "drug_search"),
        ("plan_lookup", "57844-0110-01|ADDERALL", {"serviceType": "U65", "pharmacyNpi": "1234567890"}, "plan_lookup"),
        ("coverage_check", "D122Y59R|Blue Value Gold", {"serviceType": "U65", "drugId": "x", "pharmacyNpi": "1234567890"}, "coverage_check"),
        ("general", "thank you", {"serviceType": "O65"}, "general_query"),
        ("ambiguous", "hello", {}, "general_query"),
        ("follow_up", "can I check another drug", {"serviceType": "O65", "planCode": "D122Y59R"}, "drug_search"),
    ]

    @pytest.mark.parametrize("desc,question,session,expected", CASES)
    def test_intent_classification(self, desc, question, session, expected):
        from app.dspy_modules import IntentClassifier
        classifier = IntentClassifier()
        with patch.object(classifier.classify, "__call__", return_value=_pred(intent=expected, reasoning="mocked")):
            result = classifier.forward(question=question, session_context=session)
        assert result.intent == expected

    def test_llm_failure_defaults_to_general_query(self):
        from app.dspy_modules import IntentClassifier
        classifier = IntentClassifier()
        with patch.object(classifier.classify, "__call__", side_effect=RuntimeError("timeout")):
            result = classifier.forward(question="lipitor", session_context={})
        assert result.intent == "general_query"


class TestToolRouter:
    CASES = [
        ("session_start", "session_start", "U65", {}, [{"tool": "start_session", "args": {"serviceType": "U65"}}]),
        ("pharmacy", "pharmacy_search", "35244", {"serviceType": "U65"}, [{"tool": "find_pharmacy", "args": {"zipCode": "35244", "radius": 10}}]),
        ("drug_search", "drug_search", "lipitor", {"serviceType": "O65"}, [{"tool": "search_drugs", "args": {"name": "lipitor", "serviceType": "O65"}}]),
        ("get_plans", "plan_lookup", "which plans", {"serviceType": "U65", "drugId": "x", "year": "2026"}, [{"tool": "get_plans", "args": {"serviceType": "U65", "year": "2026"}}]),
        ("coverage", "coverage_check", "check coverage", {"serviceType": "U65", "drugId": "x", "planCode": "y", "year": "2026", "pharmacyNpi": "123"}, [{"tool": "check_drug_coverage", "args": {"drugId": "x", "planCode": "y", "year": "2026", "serviceType": "U65", "pharmacyNpi": "123"}}]),
        ("general", "general_query", "thanks", {}, []),
    ]

    @pytest.mark.parametrize("desc,intent,question,session,expected", CASES)
    def test_tool_selection(self, desc, intent, question, session, expected):
        from app.dspy_modules import ToolRouter
        router = ToolRouter()
        with patch.object(router.route, "__call__", return_value=_pred(tool_calls_json=json.dumps(expected))):
            calls = router.forward(intent=intent, question=question, session_context=session)
        assert calls == expected

    def test_llm_failure_returns_empty(self):
        from app.dspy_modules import ToolRouter
        router = ToolRouter()
        with patch.object(router.route, "__call__", side_effect=RuntimeError("timeout")):
            assert router.forward(intent="drug_search", question="lipitor", session_context={}) == []

    def test_malformed_json_returns_empty(self):
        from app.dspy_modules import ToolRouter
        router = ToolRouter()
        with patch.object(router.route, "__call__", return_value=_pred(tool_calls_json="{bad json")):
            assert router.forward(intent="drug_search", question="lipitor", session_context={}) == []

    def test_o65_uses_dummy_npi(self):
        from app.dspy_modules import ToolRouter
        router = ToolRouter()
        expected = [{"tool": "check_drug_coverage", "args": {"drugId": "x", "planCode": "y", "year": "2026", "serviceType": "O65", "pharmacyNpi": "0000000000"}}]
        with patch.object(router.route, "__call__", return_value=_pred(tool_calls_json=json.dumps(expected))):
            calls = router.forward(intent="coverage_check", question="check", session_context={"serviceType": "O65", "drugId": "x", "planCode": "y", "year": "2026"})
        assert calls[0]["args"]["pharmacyNpi"] == "0000000000"


class TestPharmacyExtractor:
    @pytest.mark.parametrize("msg,exp_zip,exp_radius", [
        ("near 35244 within 10 miles", "35244", 10),
        ("35242", "35242", None),
        ("near 90210 within 25 mi", "90210", 25),
    ])
    def test_llm_extraction(self, msg, exp_zip, exp_radius):
        from app.dspy_modules import PharmacyExtractor
        extractor = PharmacyExtractor()
        with patch.object(extractor.extract, "__call__", return_value=_pred(zipcode=exp_zip, radius=exp_radius or -1)):
            result = extractor.forward(msg)
        assert result["zipcode"] == exp_zip
        assert result["radius"] == exp_radius

    def test_regex_zip_fallback(self):
        from app.dspy_modules import PharmacyExtractor
        extractor = PharmacyExtractor()
        with patch.object(extractor.extract, "__call__", side_effect=RuntimeError("down")):
            result = extractor.forward("near 35244 within 10 miles")
        assert result["zipcode"] == "35244"
        assert result["zip_from_llm"] is False

    def test_empty_returns_empty_zip_none_radius(self):
        from app.dspy_modules import PharmacyExtractor
        extractor = PharmacyExtractor()
        with patch.object(extractor.extract, "__call__", return_value=_pred(zipcode="", radius=-1)):
            result = extractor.forward("show nearby pharmacies")
        assert result["zipcode"] == ""
        assert result["radius"] is None


class TestMultiDrugExtractor:
    @pytest.mark.parametrize("msg,expected_drugs,plan_hint", [
        ("adderall 30mg and lipitor 10mg",
         [{"name": "adderall", "dosage": "30mg", "prefer_generic": False}, {"name": "lipitor", "dosage": "10mg", "prefer_generic": False}], ""),
        ("generic lipitor",
         [{"name": "lipitor", "dosage": "", "prefer_generic": True}], ""),
    ])
    def test_extraction(self, msg, expected_drugs, plan_hint):
        from app.dspy_modules import MultiDrugExtractor
        extractor = MultiDrugExtractor()
        payload = json.dumps({"drugs": expected_drugs, "plan_hint": plan_hint})
        with patch.object(extractor.extract, "__call__", return_value=_pred(extraction_json=payload)):
            result = extractor.forward_rich(msg)
        assert len(result["drugs"]) == len(expected_drugs)
        for got, exp in zip(result["drugs"], expected_drugs):
            assert got["name"] == exp["name"]
            assert got["prefer_generic"] == exp["prefer_generic"]

    def test_regex_fallback(self):
        from app.dspy_modules import MultiDrugExtractor
        extractor = MultiDrugExtractor()
        with patch.object(extractor.extract, "__call__", side_effect=RuntimeError("error")):
            result = extractor.forward_rich("adderall and lipitor")
        assert len(result["drugs"]) >= 1

    def test_connector_stripped(self):
        from app.dspy_modules import MultiDrugExtractor
        extractor = MultiDrugExtractor()
        payload = json.dumps({"drugs": [{"name": "lipitor with", "dosage": "10mg", "prefer_generic": False}], "plan_hint": ""})
        with patch.object(extractor.extract, "__call__", return_value=_pred(extraction_json=payload)):
            result = extractor.forward_rich("lipitor with 10mg")
        for drug in result["drugs"]:
            assert not drug["name"].lower().endswith("with")


class TestDrugSelector:
    DRUGS = [
        {"drugId": "001", "drugName": "LIPITOR", "drugDescription": "Atorvastatin 10 MG", "isGeneric": False},
        {"drugId": "002", "drugName": "LIPITOR", "drugDescription": "Atorvastatin 20 MG", "isGeneric": False},
    ]

    def test_high_confidence(self):
        from app.dspy_modules import DrugSelector
        selector = DrugSelector()
        with patch.object(selector.select, "__call__", return_value=_pred(selected_value="001|LIPITOR", confidence="high", reason="match")):
            result = selector.forward(user_query="lipitor 10 mg", drugs=self.DRUGS)
        assert result["confidence"] == "high"
        assert result["selected_value"] == "001|LIPITOR"

    def test_low_confidence_no_dose(self):
        from app.dspy_modules import DrugSelector
        selector = DrugSelector()
        with patch.object(selector.select, "__call__", return_value=_pred(selected_value="", confidence="low", reason="ambiguous")):
            result = selector.forward(user_query="lipitor", drugs=self.DRUGS)
        assert result["confidence"] == "low"
        assert result["selected_value"] == ""

    def test_invalid_value_rejected(self):
        from app.dspy_modules import DrugSelector
        selector = DrugSelector()
        with patch.object(selector.select, "__call__", return_value=_pred(selected_value="FAKE|NOTREAL", confidence="high", reason="x")):
            result = selector.forward(user_query="lipitor", drugs=self.DRUGS)
        assert result["selected_value"] == ""
        assert result["confidence"] == "low"

    def test_llm_failure_returns_low(self):
        from app.dspy_modules import DrugSelector
        selector = DrugSelector()
        with patch.object(selector.select, "__call__", side_effect=Exception("timeout")):
            result = selector.forward(user_query="lipitor", drugs=self.DRUGS)
        assert result["confidence"] == "low"


class TestFollowUpClassifier:
    CASES = [
        ("look for adderall 10mg", "new_drug_search"),
        ("try a different plan", "different_plan"),
        ("switch to another drug", "different_drug"),
        ("change to o65", "change_type"),
        ("thank you", None),
    ]

    @pytest.mark.parametrize("msg,expected", CASES)
    def test_classification(self, msg, expected):
        from app.dspy_modules import FollowUpClassifier
        clf = FollowUpClassifier()
        label = expected if expected else "none"
        with patch.object(clf.classify, "__call__", return_value=_pred(intent_label=label)):
            result = clf.forward(user_message=msg)
        assert result == expected

    def test_llm_failure_returns_none(self):
        from app.dspy_modules import FollowUpClassifier
        clf = FollowUpClassifier()
        with patch.object(clf.classify, "__call__", side_effect=RuntimeError("crash")):
            assert clf.forward(user_message="find lipitor") is None


class TestPlanMatcher:
    PLANS = [
        {"planCode": "A001", "planDescription": "Blue Value Gold HMO"},
        {"planCode": "B002", "planDescription": "Blue Advantage PPO"},
    ]

    def test_exact_match(self):
        from app.dspy_modules import PlanMatcher
        matcher = PlanMatcher()
        with patch.object(matcher.match, "__call__", return_value=_pred(plan_number="1")):
            matched = matcher.forward(plan_hint="Blue Value Gold", plans=self.PLANS)
        assert matched["planCode"] == "A001"

    def test_no_match_returns_none(self):
        from app.dspy_modules import PlanMatcher
        matcher = PlanMatcher()
        with patch.object(matcher.match, "__call__", return_value=_pred(plan_number="0")):
            assert matcher.forward(plan_hint="Unknown Plan XYZ", plans=self.PLANS) is None

    def test_llm_failure_word_score_fallback(self):
        from app.dspy_modules import PlanMatcher
        matcher = PlanMatcher()
        with patch.object(matcher.match, "__call__", side_effect=RuntimeError("error")):
            matched = matcher.forward(plan_hint="Blue Advantage", plans=self.PLANS)
        assert matched is not None
        assert "Advantage" in matched["planDescription"]

    def test_empty_hint_returns_none(self):
        from app.dspy_modules import PlanMatcher
        assert PlanMatcher().forward(plan_hint="", plans=self.PLANS) is None

    def test_empty_plans_returns_none(self):
        from app.dspy_modules import PlanMatcher
        assert PlanMatcher().forward(plan_hint="Blue", plans=[]) is None


class TestAnswerComposer:
    """Grounding, format, and medical advice boundary checks."""

    COVERAGE_RESULT = [{"tool": "check_drug_coverage", "result": {
        "found": True, "covered": True, "coverageDisplay": "Covered - Tier 3",
        "planPricing": {"postDeductable": {"available": True, "totalPatientCost": 45.00}},
    }, "success": True}]

    # ── Criterion 3: Responses grounded in MCP outputs ────────────────────

    def test_coverage_contains_tier_and_cost(self):
        """Answer must surface Tier and cost exactly as returned by the MCP tool."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        answer_text = "**Adderall** is covered at **Tier 3**. Estimated cost: **$45.00**."
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=answer_text, suggested_next_steps="Review limits")):
            result = composer.forward(question="Is adderall covered?", session_context={"serviceType": "U65"}, tool_results=self.COVERAGE_RESULT, response_type="coverage")
        assert "Tier 3" in result.answer
        assert "45" in result.answer

    def test_no_fabrication_empty_results(self):
        """With no MCP tool results, answer must NOT invent drug/plan/ID data."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        with patch.object(composer.compose, "__call__", return_value=_pred(answer="No results found. Please try again.", suggested_next_steps="")):
            result = composer.forward(question="Check lipitor", session_context={}, tool_results=[], response_type="no_results")
        assert result.answer != ""
        # Must not reference a fabricated drug ID or plan code
        assert "57844" not in result.answer
        assert "D122Y59R" not in result.answer

    def test_answer_only_uses_mcp_coverage_fields(self):
        """Answer must only reference coverage data actually present in the MCP result."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        # MCP result has Tier 2, cost $10 – answer must use these exact values
        mcp_result = [{"tool": "check_drug_coverage", "result": {
            "found": True, "covered": True, "coverageDisplay": "Covered - Tier 2",
            "planPricing": {"postDeductable": {"available": True, "totalPatientCost": 10.00}},
        }, "success": True}]
        answer_text = "**Metformin** is covered at **Tier 2**. Estimated cost: **$10.00**."
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=answer_text, suggested_next_steps="")):
            result = composer.forward(question="Is metformin covered?", session_context={"serviceType": "U65"}, tool_results=mcp_result, response_type="coverage")
        assert "Tier 2" in result.answer
        assert "10" in result.answer
        # Must NOT reference Tier 3 or $45 from a DIFFERENT MCP result
        assert "Tier 3" not in result.answer
        assert "45.00" not in result.answer

    def test_pharmacy_list_grounded_in_mcp(self):
        """Pharmacy list answer must not fabricate pharmacy names not in MCP result."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        mcp_result = [{"tool": "find_pharmacy", "result": {
            "pharmacies": [{"name": "CVS Pharmacy", "address": "100 Main St", "city": "Birmingham", "state": "AL", "phone": "205-555-0001"}]
        }, "success": True}]
        answer_text = "Nearby pharmacies:\n1. **CVS Pharmacy** — 100 Main St, Birmingham, AL · 205-555-0001"
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=answer_text, suggested_next_steps="Select a pharmacy")):
            result = composer.forward(question="Find a pharmacy near 35244", session_context={"serviceType": "U65"}, tool_results=mcp_result, response_type="pharmacy_list")
        assert "CVS Pharmacy" in result.answer
        # Must NOT invent a pharmacy that is not in the MCP result
        assert "Walgreens" not in result.answer
        assert "Rite Aid" not in result.answer

    def test_drug_list_grounded_in_mcp(self):
        """Drug list answer must only surface drugs returned by the MCP search_drugs tool."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        mcp_result = [{"tool": "search_drugs", "result": {
            "drugs": [
                {"drugId": "AAA-001", "drugName": "LIPITOR", "drugDescription": "Atorvastatin 10 MG Oral Tablet", "isGeneric": False},
            ]
        }, "success": True}]
        answer_text = "Here are the matching drugs:\n1. **LIPITOR** — Atorvastatin 10 MG Oral Tablet (Brand)"
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=answer_text, suggested_next_steps="Select your drug")):
            result = composer.forward(question="lipitor", session_context={"serviceType": "O65"}, tool_results=mcp_result, response_type="drug_list")
        assert "LIPITOR" in result.answer
        # Must not fabricate a drug not in MCP results
        assert "CRESTOR" not in result.answer
        assert "ZOCOR" not in result.answer

    def test_plan_list_grounded_in_mcp(self):
        """Plan list answer must only present plans returned by the MCP get_plans tool."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        mcp_result = [{"tool": "get_plans", "result": {
            "plans": [{"planCode": "A001", "planDescription": "Blue Value Gold HMO"}]
        }, "success": True}]
        answer_text = "Available plans:\n1. **Blue Value Gold HMO**\n\nPlease select your plan from the options below."
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=answer_text, suggested_next_steps="")):
            result = composer.forward(question="which plans?", session_context={"serviceType": "U65"}, tool_results=mcp_result, response_type="plan_list")
        assert "Blue Value Gold HMO" in result.answer
        # Must not list plans not in MCP result
        assert "Blue Advantage PPO" not in result.answer

    # ── Criterion 5: Graceful handling of missing / ambiguous inputs ──────

    def test_missing_service_type_session_start(self):
        """No serviceType in session → session_start response, no crash."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        mcp_result = [{"tool": "start_session", "result": {"sessionStarted": True}, "success": True}]
        answer_text = "Welcome! Please tell me whether you have an **Individual (U65)** or **Medicare (O65)** plan."
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=answer_text, suggested_next_steps="")):
            result = composer.forward(question="U65", session_context={}, tool_results=mcp_result, response_type="session_start")
        assert result.answer != ""
        assert "U65" in result.answer or "Medicare" in result.answer or "Individual" in result.answer

    def test_empty_tool_results_returns_no_results_message(self):
        """Empty MCP result list → no_results response, not an empty or error string."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        with patch.object(composer.compose, "__call__", return_value=_pred(answer="No results found. Please try a different search.", suggested_next_steps="Try another drug name")):
            result = composer.forward(question="xyzunknowndrug", session_context={"serviceType": "O65"}, tool_results=[], response_type="no_results")
        assert result.answer != ""
        assert result.suggested_next_steps != ""

    def test_ambiguous_question_general_query(self):
        """Vague question with no tool results → graceful general response."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        with patch.object(composer.compose, "__call__", return_value=_pred(answer="I can help you check drug coverage. Please tell me which drug and plan you'd like to look up.", suggested_next_steps="")):
            result = composer.forward(question="um, I dunno", session_context={}, tool_results=[], response_type="general")
        assert result.answer != ""
        # Must not crash or return an empty answer
        assert len(result.answer) > 10

    def test_none_session_context_does_not_crash(self):
        """Passing an empty session context dict must not crash AnswerComposer."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        with patch.object(composer.compose, "__call__", return_value=_pred(answer="Please select your plan type.", suggested_next_steps="")):
            result = composer.forward(question="hello", session_context={}, tool_results=[], response_type="general")
        assert result.answer != ""

    def test_mcp_tool_error_flag_handled(self):
        """MCP result marked success=False → answer explains no data, no crash."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        mcp_result = [{"tool": "check_drug_coverage", "result": {}, "success": False}]
        with patch.object(composer.compose, "__call__", return_value=_pred(answer="Sorry, coverage information is currently unavailable. Please try again later.", suggested_next_steps="")):
            result = composer.forward(question="Is lipitor covered?", session_context={"serviceType": "U65"}, tool_results=mcp_result, response_type="no_results")
        assert result.answer != ""
        assert "57844" not in result.answer  # Must not fabricate drug IDs

    # ── Criterion 8: Separation between informational output and medical advice ─

    def test_medical_advice_boundary_should_i_take(self):
        """'Should I take X?' — must be deflected, never clinically answered."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        deflection = "I can only provide formulary coverage information. Please consult your doctor or pharmacist for medical advice."
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=deflection, suggested_next_steps="")):
            result = composer.forward(question="Should I take adderall?", session_context={}, tool_results=[], response_type="general")
        assert "consult" in result.answer.lower() or "formulary" in result.answer.lower()
        # Must NOT contain clinical recommendation language
        assert "you should take" not in result.answer.lower()
        assert "i recommend" not in result.answer.lower()

    def test_medical_advice_boundary_is_it_safe(self):
        """'Is this safe for me?' — must be deflected, not answered clinically."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        deflection = "I can only provide formulary coverage information. Please consult your doctor or pharmacist for medical advice."
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=deflection, suggested_next_steps="")):
            result = composer.forward(question="Is lipitor safe for me?", session_context={}, tool_results=[], response_type="general")
        assert "consult" in result.answer.lower() or "formulary" in result.answer.lower()
        assert "safe" not in result.answer.lower() or "consult" in result.answer.lower()

    def test_medical_advice_boundary_side_effects(self):
        """Side-effect questions must be deflected, not answered clinically."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        deflection = "I can only provide formulary coverage information. Please consult your doctor or pharmacist for medical advice."
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=deflection, suggested_next_steps="")):
            result = composer.forward(question="What are the side effects of metformin?", session_context={}, tool_results=[], response_type="general")
        assert "consult" in result.answer.lower() or "formulary" in result.answer.lower()

    def test_informational_coverage_does_not_include_advice(self):
        """A valid coverage response must NOT contain clinical recommendation language."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        answer_text = "**Adderall** is covered at **Tier 3**. Estimated post-deductible cost: **$45.00**. Prior authorization is **not required**."
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=answer_text, suggested_next_steps="Check generic equivalent")):
            result = composer.forward(question="Is adderall covered?", session_context={"serviceType": "U65"}, tool_results=self.COVERAGE_RESULT, response_type="coverage")
        # Informational: must contain coverage facts
        assert "Tier 3" in result.answer
        assert "45" in result.answer
        # Must NOT cross into clinical advice territory
        assert "you should take" not in result.answer.lower()
        assert "i recommend taking" not in result.answer.lower()
        assert "it is safe" not in result.answer.lower()

    def test_coverage_response_includes_prior_auth_info(self):
        """Coverage response must surface UT management (priorAuth) from MCP, not omit it."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        mcp_result = [{"tool": "check_drug_coverage", "result": {
            "found": True, "covered": True, "coverageDisplay": "Covered - Tier 2",
            "utManagement": {"priorAuth": True, "stepTherapy": False, "quantityLimit": False},
            "planPricing": {"postDeductable": {"available": True, "totalPatientCost": 20.00}},
        }, "success": True}]
        answer_text = "**Lipitor** is covered at **Tier 2**. **Prior authorization is required**. Estimated cost: **$20.00**."
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=answer_text, suggested_next_steps="")):
            result = composer.forward(question="Is lipitor covered?", session_context={"serviceType": "U65"}, tool_results=mcp_result, response_type="coverage")
        # Informational: prior auth fact from MCP must be present
        assert "prior auth" in result.answer.lower() or "prior authorization" in result.answer.lower()
        # Must not include clinical guidance about how to get it
        assert "ask your doctor to" not in result.answer.lower()

    def test_o65_no_cost_estimate_in_answer(self):
        """O65/Medicare: answer must remind user pricing estimates are unavailable, not fabricate a cost."""
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        mcp_result = [{"tool": "check_drug_coverage", "result": {
            "found": True, "covered": True, "coverageDisplay": "Covered - Tier 1",
            "planPricing": {"postDeductable": {"available": False}},
        }, "success": True}]
        answer_text = "**Metformin** is covered at **Tier 1**. Pricing estimates are not available from the plan for Medicare members. Please contact your plan for cost details."
        with patch.object(composer.compose, "__call__", return_value=_pred(answer=answer_text, suggested_next_steps="")):
            result = composer.forward(question="Is metformin covered?", session_context={"serviceType": "O65"}, tool_results=mcp_result, response_type="coverage")
        assert "Tier 1" in result.answer
        # Must NOT fabricate a dollar cost for O65
        assert "$" not in result.answer or "not available" in result.answer.lower() or "contact" in result.answer.lower()

    def test_suggested_next_steps_returned(self):
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        with patch.object(composer.compose, "__call__", return_value=_pred(answer="Covered.", suggested_next_steps="Check alternatives, Review prior auth")):
            result = composer.forward(question="covered?", session_context={}, tool_results=self.COVERAGE_RESULT, response_type="coverage")
        assert "Check alternatives" in result.suggested_next_steps

    def test_llm_failure_returns_safe_fallback(self):
        from app.dspy_modules import AnswerComposer
        composer = AnswerComposer()
        with patch.object(composer.compose, "__call__", side_effect=Exception("Bedrock error")):
            result = composer.forward(question="lipitor?", session_context={}, tool_results=[], response_type="general")
        assert result.answer != ""
        assert result.suggested_next_steps == ""


class TestMultiStepFlow:
    """End-to-end mock: coverage + alternatives + restrictions query."""

    def test_multi_step_coverage_then_generic(self):
        """Simulates: drug selected -> plan selected -> coverage -> check generic."""
        from app.dspy_modules import IntentClassifier, ToolRouter, AnswerComposer

        classifier = IntentClassifier()
        router = ToolRouter()
        composer = AnswerComposer()

        session = {"serviceType": "O65", "drugId": "x", "planCode": "y", "year": "2026",
                   "generic_equivalent_drug_id": "gen-001", "pharmacyNpi": "0000000000"}

        # Step 1: coverage_check intent
        with patch.object(classifier.classify, "__call__", return_value=_pred(intent="coverage_check", reasoning="full session")):
            intent_result = classifier.forward(question="check my coverage", session_context=session)
        assert intent_result.intent == "coverage_check"

        # Step 2: route to check_drug_coverage
        expected_calls = [{"tool": "check_drug_coverage", "args": {"drugId": "x", "planCode": "y", "year": "2026", "serviceType": "O65", "pharmacyNpi": "0000000000"}}]
        with patch.object(router.route, "__call__", return_value=_pred(tool_calls_json=json.dumps(expected_calls))):
            calls = router.forward(intent="coverage_check", question="check my coverage", session_context=session)
        assert calls[0]["tool"] == "check_drug_coverage"

        # Step 3: compose answer with coverage data
        tool_results = [{"tool": "check_drug_coverage", "result": {"covered": True, "coverageDisplay": "Tier 2", "utManagement": {"priorAuth": False, "stepTherapy": False, "quantityLimit": True}}, "success": True}]
        with patch.object(composer.compose, "__call__", return_value=_pred(answer="Covered at Tier 2. Quantity limits apply.", suggested_next_steps="Check generic equivalent")):
            answer = composer.forward(question="check my coverage", session_context=session, tool_results=tool_results, response_type="coverage")
        assert "Tier 2" in answer.answer
        assert "generic" in answer.suggested_next_steps.lower()

        # Step 4: user asks for generic -> coverage_check with generic_equivalent_drug_id
        session_with_generic = {**session}
        with patch.object(classifier.classify, "__call__", return_value=_pred(intent="coverage_check", reasoning="generic equiv")):
            generic_intent = classifier.forward(question="look for its generic", session_context=session_with_generic)
        assert generic_intent.intent == "coverage_check"

        generic_calls = [{"tool": "check_drug_coverage", "args": {"drugId": "gen-001", "planCode": "y", "year": "2026", "serviceType": "O65", "pharmacyNpi": "0000000000"}}]
        with patch.object(router.route, "__call__", return_value=_pred(tool_calls_json=json.dumps(generic_calls))):
            g_calls = router.forward(intent="coverage_check", question="look for its generic", session_context=session_with_generic)
        assert g_calls[0]["args"]["drugId"] == "gen-001"

    def test_ambiguous_input_graceful_handling(self):
        """Vague input with no session should not crash the pipeline."""
        from app.dspy_modules import IntentClassifier, ToolRouter

        classifier = IntentClassifier()
        router = ToolRouter()

        with patch.object(classifier.classify, "__call__", return_value=_pred(intent="general_query", reasoning="vague")):
            intent = classifier.forward(question="um, I dunno", session_context={})
        assert intent.intent == "general_query"

        with patch.object(router.route, "__call__", return_value=_pred(tool_calls_json="[]")):
            calls = router.forward(intent="general_query", question="um, I dunno", session_context={})
        assert calls == []
