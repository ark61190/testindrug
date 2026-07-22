"""FastMCP surface for parent-orchestrator integration."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from app.drug_agent.api.entrypoint import handle_drug_coverage_request

mcp = FastMCP("Prime Drug Coverage Subagent")


@mcp.tool(
    name="run_drug_coverage_subagent",
    description=(
        "Run the Prime drug coverage subagent for formulary coverage, tier, "
        "restriction, and supported U65 pricing questions. The tool resolves "
        "the supplied plan name through the Java MCP server URL, keeps MCP as "
        "the source of truth, and returns a structured response for the parent "
        "orchestrator."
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

    response = await handle_drug_coverage_request(
        session_id=session_id,
        user_id=user_id,
        user_message=user_message,
        plan_name=plan_name,
        benefit_year=benefit_year,
        mcp_server_url=mcp_server_url,
    )
    return response.model_dump()


if __name__ == "__main__":
    mcp.run()
