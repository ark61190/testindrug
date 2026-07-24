from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    java_mcp_url: str = "http://localhost:8080/mcp"
    aws_region: str = "us-east-1"
    bedrock_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"
    default_plan_year: str = "2026"
    default_pharmacy_radius: int = 5
    default_u65_pharmacy_npi: str = "1234567890"
    enable_llm: bool = True
    mcp_timeout_seconds: float = 20.0
    session_ttl_seconds: int = 1800
    max_sessions: int = 10000

@lru_cache
def get_settings() -> Settings:
    return Settings()
