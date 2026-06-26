# ADR 0001: Separate Framework Runtime From Formulary Domain Policy

## Status

Accepted

## Decision

Generic agent mechanics live in `app/framework`, while formulary-specific
context, option history, coverage fields, and MCP result interpretation live in
`app/domains/formulary`.

## Rationale

Future agents should replace DSPy signatures, MCP tools, and domain models
without rewriting session, JSON, MCP, Bedrock, or orchestration mechanics.

## Alternatives Considered

- Keep all logic in `agentic_workflow.py`: fastest short term, but preserves
  framework/domain coupling.
- Create many micro-packages immediately: cleaner on paper, but too much churn
  for the current service size.

## Consequences

The current workflow remains compatible, but the largest source of domain
coupling has moved behind a typed policy interface.

