import pytest
from drug_agent.service import DrugAgentService
from drug_agent.models import QueryRequest
from drug_agent.models import ParsedRequest, DrugMention
from .fakes import FakeJavaMCP

class FixedInterpreter:
    def __init__(self, parsed): self.parsed=parsed
    def __call__(self,*args): return self.parsed

@pytest.mark.asyncio
async def test_multiple_drugs_and_multiple_pharmacies_cartesian_batch():
    mcp=FakeJavaMCP("U65")
    parsed=ParsedRequest(intent="pricing",drugs=[DrugMention(name="Jardiance",strength="10 mg"),DrugMention(name="Eliquis",strength="5 mg")],pharmacy_names=["CVS","Walgreens"],zip_code="35244")
    service=DrugAgentService(mcp,interpreter=FixedInterpreter(parsed))
    r=await service.handle(QueryRequest(session_id="s1",user_id="u",message="compare",plan_name="Blue Value Gold",year="2026"))
    assert r.status=="completed"
    coverage=[c for c in mcp.calls if c[0]=="check_drug_coverage"]
    assert len(coverage)==4
    assert len(r.results)==4
    assert "CVS" in r.answer and "Walgreens" in r.answer

@pytest.mark.asyncio
async def test_o65_skips_pharmacy_and_omits_npi():
    mcp=FakeJavaMCP("O65")
    parsed=ParsedRequest(intent="pricing",drugs=[DrugMention(name="Jardiance",strength="10 mg")],zip_code="35244")
    service=DrugAgentService(mcp,interpreter=FixedInterpreter(parsed))
    r=await service.handle(QueryRequest(session_id="s2",user_id="u",message="price",plan_name="Blue Value Gold",year="2026"))
    assert r.status=="completed"
    assert not [c for c in mcp.calls if c[0]=="find_pharmacy"]
    args=[c[1] for c in mcp.calls if c[0]=="check_drug_coverage"][0]
    assert "pharmacyNpi" not in args
