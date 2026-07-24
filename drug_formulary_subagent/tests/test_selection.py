import pytest
from drug_agent.service import DrugAgentService
from drug_agent.models import QueryRequest, ParsedRequest, DrugMention
from .fakes import FakeJavaMCP

class QueueInterpreter:
    def __init__(self, items): self.items=iter(items)
    def __call__(self,*args): return next(self.items)

@pytest.mark.asyncio
async def test_ambiguous_drug_waits_then_resumes():
    mcp=FakeJavaMCP("O65")
    interpreter=QueueInterpreter([
      ParsedRequest(intent="coverage",drugs=[DrugMention(name="Metformin")]),
      ParsedRequest(request_type="clarification_answer",intent="coverage",selected_option_numbers=[1])
    ])
    service=DrugAgentService(mcp,interpreter=interpreter)
    first=await service.handle(QueryRequest(session_id="s3",user_id="u",message="Metformin",plan_name="Blue Value Gold",year="2026"))
    assert first.status=="needs_input" and first.pending_selection.kind=="drug"
    assert not [c for c in mcp.calls if c[0]=="check_drug_coverage"]
    second=await service.handle(QueryRequest(session_id="s3",user_id="u",message="1",plan_name="Blue Value Gold",year="2026"))
    assert second.status=="completed"
    assert len([c for c in mcp.calls if c[0]=="check_drug_coverage"])==1
