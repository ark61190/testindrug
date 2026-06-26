# ADR 0002: Keep Chat UI Behavior Out Of The Sub-Agent

## Status

Accepted

## Decision

The chat UI and FastAPI chat route are plain transport layers. They do not
preselect plan type, route tools, or encode formulary workflow steps.

## Rationale

The parent orchestrator owns the main chat experience. This project is the
sub-agent between that UI and the MCP server. Behavior should be driven by
DSPy, session context, and MCP capability metadata.

## Alternatives Considered

- Keep U65/O65 buttons in `/chat/start`: convenient for local demos, but makes
  the UI a behavior owner.
- Remove `/chat/start`: cleaner, but the existing endpoint is useful for local
  smoke tests and session creation.

## Consequences

`/chat/start` now returns a plain session-ready response with no domain choices.

