# ADR 0002: Remove Chat UI Behavior From The Sub-Agent

## Status

Superseded

## Decision

The plain UI chat route has been removed from the production app. The parent
orchestrator owns the user experience and calls the FastMCP
`run_drug_coverage_subagent` tool.

## Rationale

The parent orchestrator owns the main chat experience. This project is the
sub-agent between that orchestrator and the Java MCP server. Behavior should be
driven by LangGraph, DSPy, session context, and MCP capability metadata.

## Alternatives Considered

- Keep U65/O65 buttons in `/chat/start`: convenient for local demos, but makes
  an app-local chat surface a behavior owner.
- Remove `/chat/start`: cleaner production surface for a subagent.

## Consequences

`/chat/start` is no longer registered in the production app.
