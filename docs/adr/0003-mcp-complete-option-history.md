# ADR 0003: MCP Tools Return Complete Option Sets

## Status

Accepted

## Decision

MCP tools should return all selectable drug, plan, and pharmacy options. The
agent may compact context sent to the LLM, but it must keep complete option
history in session state.

## Rationale

Users can choose later options after a broad search, for example "option 28".
If the MCP server truncates options, the agent cannot recover that selection.

## Alternatives Considered

- Return only the first N options: lower payload size, but breaks later
  selections and forces repeated searches.
- Add pagination immediately: useful later, but it requires stronger backend
  support and a pagination-aware agent policy.

## Consequences

The Java MCP reference no longer uses `MAX_AGENT_OPTIONS` and no longer calls
`.limit(...)` for response options.

