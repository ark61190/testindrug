from functools import lru_cache
from .config import get_settings
from .mcp.client import JavaMCPClient
from .service import DrugAgentService
from .session import InMemorySessionStore
from .dspy_modules import ClarificationGenerator, ErrorRecoveryAdvisor, RequestInterpreter, ResponseSynthesizer, ToolPlanAdvisor
from .llm.dspy_bedrock import create_dspy_bedrock_lm

@lru_cache
def get_service():
    s=get_settings()
    lm = create_dspy_bedrock_lm(s.bedrock_model_id, s.aws_region) if s.enable_llm else None
    return DrugAgentService(
        JavaMCPClient(s.java_mcp_url, s.mcp_timeout_seconds),
        interpreter=RequestInterpreter(lm),
        synthesizer=ResponseSynthesizer(lm),
        planner=ToolPlanAdvisor(lm),
        clarification_generator=ClarificationGenerator(lm),
        error_recovery=ErrorRecoveryAdvisor(lm),
        sessions=InMemorySessionStore(ttl_seconds=s.session_ttl_seconds, max_sessions=s.max_sessions),
        default_radius=s.default_pharmacy_radius,
        default_u65_pharmacy_npi=s.default_u65_pharmacy_npi,
    )
