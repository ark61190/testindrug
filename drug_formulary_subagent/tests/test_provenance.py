import pytest
from drug_agent.mcp.provenance import ProvenanceRegistry

def test_rejects_unproven_ids():
    r=ProvenanceRegistry(); r.record_plan("P"); r.record_drug("D")
    with pytest.raises(ValueError): r.assert_coverage_args(drug_id="D",plan_code="P",service_type="U65",pharmacy_npi="9999999999")

def test_o65_rejects_npi():
    r=ProvenanceRegistry(); r.record_plan("P"); r.record_drug("D")
    with pytest.raises(ValueError): r.assert_coverage_args(drug_id="D",plan_code="P",service_type="O65",pharmacy_npi="1234567890")
