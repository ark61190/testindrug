"""Centralised configuration from environment variables.

Tool endpoint resolution:
  1. When USE_KONG=true  → all tool calls routed through Kong at KONG_BASE_URL
  2. When USE_KONG=false → tool calls go directly to MCP_BASE_URL (Java Spring Boot)

To migrate to Kong: set USE_KONG=true and KONG_BASE_URL in the environment.
No code changes required — only environment variable changes.

Kong-specific variables:
  KONG_BASE_URL       URL of the Kong gateway (e.g. https://api.example.com)
  KONG_API_KEY        API key injected into each request header (optional)
  KONG_API_KEY_HEADER Header name for the API key (default: apikey)

MCP client tuning:
  MCP_TOOL_PATH       Path suffix appended to base URL for tool calls
                      (default: /prime-drug-rest-api/mcp/tools/call)
  MCP_REQUEST_TIMEOUT Per-request timeout in seconds (default: 20)
  MCP_MAX_RETRIES     Max retry attempts on transient errors (default: 3)
"""

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

_DEFAULT_BEDROCK_MODEL_ID = (
    "arn:aws:bedrock:us-east-1:829454406896:"
    "application-inference-profile/wi5r2vn01z53"
)
_TRUE_VALUES = {"1", "true", "yes", "y", "on"}


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in _TRUE_VALUES


def _env_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    return int(raw_value) if raw_value not in (None, "") else default


def _env_optional_int(name: str) -> int | None:
    raw_value = os.getenv(name)
    return int(raw_value) if raw_value not in (None, "") else None


def _env_csv(name: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


class Settings:
    def __init__(self) -> None:
        # ── AWS / Bedrock ─────────────────────────────────────────────────────
        self.aws_region: str = os.getenv("AWS_REGION", "us-east-1")
        self.aws_access_key_id: str | None = os.getenv("AWS_ACCESS_KEY_ID")
        self.aws_secret_access_key: str | None = os.getenv("AWS_SECRET_ACCESS_KEY")
        self.aws_session_token: str | None = os.getenv("AWS_SESSION_TOKEN")
        self.bedrock_model_id: str = os.getenv("BEDROCK_MODEL_ID", _DEFAULT_BEDROCK_MODEL_ID)
        self.bedrock_failover_model_ids: list[str] = _env_csv("BEDROCK_FAILOVER_MODEL_IDS")
        self.default_year: str | None = os.getenv("DEFAULT_COVERAGE_YEAR") or None

        # ── Java MCP server (direct, no Kong) ────────────────────────────────
        # Full MCP base URL — includes the /prime-drug-rest-api/mcp path prefix
        self.mcp_base_url: str = os.getenv(
            "MCP_BASE_URL",
            "http://bclrsalappd1003:8080/prime-drug-rest-api/mcp",
        )

        # ── Kong gateway ──────────────────────────────────────────────────────
        # When USE_KONG=true, all MCP requests are sent through Kong.
        # Kong passthrough URL: https://apidev.bcbsal.org/prime-drug/mcp
        self.use_kong: bool = _env_bool("USE_KONG")
        self.kong_base_url: str = os.getenv(
            "KONG_BASE_URL",
            "https://apidev.bcbsal.org/prime-drug/mcp",
        )

        # Kong auth — set KONG_API_KEY to inject the API key on every request.
        # Set KONG_API_KEY_HEADER to override the header name (default: apikey).
        self.kong_api_key: str = os.getenv("KONG_API_KEY", "")
        self.kong_api_key_header: str = os.getenv("KONG_API_KEY_HEADER", "apikey")

        # ── MCP client settings ───────────────────────────────────────────────
        # Path appended to the base URL for MCP tool/call requests.
        self.mcp_tool_path: str = os.getenv(
            "MCP_TOOL_PATH",
            "/prime-drug-rest-api/mcp",
        )
        # Per-request timeout in seconds.
        self.mcp_request_timeout: int = _env_int("MCP_REQUEST_TIMEOUT", 20)

        # Max retry attempts on transient HTTP errors (5xx, timeouts).
        self.mcp_max_retries: int = _env_int("MCP_MAX_RETRIES", 3)
        self.mcp_discovery_required: bool = _env_bool("MCP_DISCOVERY_REQUIRED")
        self.tool_search_drugs: str = os.getenv("TOOL_SEARCH_DRUGS", "search_drugs")
        self.tool_get_plans: str = os.getenv("TOOL_GET_PLANS", "get_plans")
        self.tool_find_pharmacy: str = os.getenv("TOOL_FIND_PHARMACY", "find_pharmacy")
        self.tool_check_coverage: str = os.getenv(
            "TOOL_CHECK_COVERAGE",
            "check_drug_coverage",
        )

        # ── Parent orchestrator FastMCP surface ──────────────────────────────
        self.drug_agent_mcp_host: str = os.getenv("DRUG_AGENT_MCP_HOST", "127.0.0.1")
        self.drug_agent_mcp_port: int = _env_int("DRUG_AGENT_MCP_PORT", 8000)
        self.drug_agent_mcp_path: str = os.getenv("DRUG_AGENT_MCP_PATH", "/prime-drug/mcp")

        # ── Pharmacy search defaults ──────────────────────────────────────────
        # Set DEFAULT_PHARMACY_RADIUS in env to override.
        # If not set, a missing radius triggers user prompt.
        self.default_pharmacy_radius: int | None = _env_optional_int("DEFAULT_PHARMACY_RADIUS")
        self.o65_default_pharmacy_npi: str = os.getenv(
            "O65_DEFAULT_PHARMACY_NPI",
            "0000000000",
        )
        self.u65_fallback_pharmacy_npi: str = os.getenv("U65_FALLBACK_PHARMACY_NPI", "0000000000")

        # ── App ───────────────────────────────────────────────────────────────
        self.log_level: str = os.getenv("LOG_LEVEL", "INFO")
        self.app_env: str = os.getenv("APP_ENV", "development")
        self.enable_direct_tool_endpoint: bool = _env_bool(
            "ENABLE_DIRECT_TOOL_ENDPOINT",
            self.app_env != "production",
        )
        self.agentic_max_tool_rounds: int = _env_int("AGENTIC_MAX_TOOL_ROUNDS", 4)
        self.dspy_fast_mode: bool = _env_bool("DSPY_FAST_MODE", True)
        self.dspy_context_builder_enabled: bool = _env_bool("DSPY_CONTEXT_BUILDER_ENABLED")
        self.dspy_execution_planner_enabled: bool = _env_bool("DSPY_EXECUTION_PLANNER_ENABLED")
        self.dspy_capability_cache_enabled: bool = _env_bool("DSPY_CAPABILITY_CACHE_ENABLED", True)

    @property
    def tool_base_url(self) -> str:
        """Active MCP base URL — Kong or direct, depending on USE_KONG."""
        return self.kong_base_url if self.use_kong else self.mcp_base_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
