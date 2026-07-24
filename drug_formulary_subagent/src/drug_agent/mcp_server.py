from fastmcp import FastMCP

from .dependencies import get_service
from .models import QueryRequest

mcp = FastMCP("drug-formulary-subagent")


@mcp.tool
async def drug_formulary_lookup(
    user_message: str,
    session_id: str,
    plan_name: str | None = None,
    year: str = "2026",
) -> dict:
    """Answer a formulary question using private state tied to session_id.

    The parent orchestrator must pass the same ephemeral session_id for all
    turns in one page lifecycle. It must create a new session_id when the page
    is refreshed. No session context or internal Java MCP identifiers are
    returned to the parent.
    """
    response = await get_service().handle(
        QueryRequest(
            session_id=session_id,
            user_message=user_message,
            plan_name=plan_name,
            year=year,
        )
    )
    return response.model_dump()


@mcp.tool
async def clear_drug_formulary_session(session_id: str) -> dict:
    """Explicitly discard private formulary state for a page/session."""
    await get_service().sessions.clear(session_id)
    return {"cleared": True}


if __name__ == "__main__":
    mcp.run()
