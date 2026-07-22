"""Executable FastMCP entrypoint for the drug coverage subagent."""

from app.drug_agent.fastmcp_server import mcp


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
