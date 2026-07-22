"""FastMCP surface for parent-orchestrator integration."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from app.config import get_settings
from app.drug_agent.api.entrypoint import handle_drug_coverage_request

settings = get_settings()
mcp = FastMCP(
    "Prime Drug Coverage Subagent",
    host=settings.drug_agent_mcp_host,
    port=settings.drug_agent_mcp_port,
    streamable_http_path=settings.drug_agent_mcp_path,
)

async def _run_subagent(
    session_id: str,
    user_message: str,
    plan_name: str,
    benefit_year: int,
    user_id: str | None = None,
    mcp_server_url: str | None = None,
) -> dict[str, Any]:
    response = await handle_drug_coverage_request(
        session_id=session_id,
        user_id=user_id,
        user_message=user_message,
        plan_name=plan_name,
        benefit_year=benefit_year,
        mcp_server_url=mcp_server_url,
    )
    return response.model_dump()


@mcp.tool(
    name="drug_formulary_lookup",
    description=(
        "Primary parent-orchestrator tool for Prime drug formulary questions. "
        "Pass session_id, user_message, plan_name, benefit_year, and optional "
        "Java MCP server URL. The subagent owns all session_context internally "
        "by session_id and never requires the orchestrator to echo it back."
    ),
)
async def drug_formulary_lookup(
    session_id: str,
    user_message: str,
    plan_name: str,
    benefit_year: int,
    user_id: str | None = None,
    mcp_server_url: str | None = None,
) -> dict[str, Any]:
    """Run the coverage subagent using the compact orchestrator contract."""

    return await _run_subagent(
        session_id=session_id,
        user_message=user_message,
        plan_name=plan_name,
        benefit_year=benefit_year,
        user_id=user_id,
        mcp_server_url=mcp_server_url,
    )


@mcp.tool(
    name="run_drug_coverage_subagent",
    description=(
        "Compatibility alias for drug_formulary_lookup. It has the same compact "
        "contract and keeps session_context private inside the subagent."
    ),
)
async def run_drug_coverage_subagent(
    session_id: str,
    user_message: str,
    plan_name: str,
    benefit_year: int,
    user_id: str | None = None,
    mcp_server_url: str | None = None,
) -> dict[str, Any]:
    """
    Parent-orchestrator tool contract.

    `mcp_server_url` should be the Java MCP base URL, for example
    `http://host:8080/prime-drug-rest-api/mcp`. If omitted, the subagent uses
    the configured `MCP_BASE_URL`/Kong settings.
    """

    return await _run_subagent(
        session_id=session_id,
        user_message=user_message,
        plan_name=plan_name,
        benefit_year=benefit_year,
        user_id=user_id,
        mcp_server_url=mcp_server_url,
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
