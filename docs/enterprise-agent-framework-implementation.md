# Enterprise Agent Framework Implementation

Date: 2026-06-26

## Implemented Architecture

The project now treats the Drug Formulary Agent as one domain implementation
on top of reusable framework boundaries.

```mermaid
flowchart LR
    PARENT["Parent Orchestrator"] --> MCPTOOL["FastMCP Tool"]
    MCPTOOL --> ENTRY["Drug Coverage Entrypoint"]
    ENTRY --> GRAPH["DrugCoverageGraphWorkflow"]
    GRAPH --> WF["DSPyAgenticWorkflow"]
    WF --> DSPY["DSPy Signatures and Modules"]
    WF --> POLICY["FormularyDomainPolicy"]
    WF --> MCP["Framework MCP Boundary"]
    MCP --> JAVA["Java MCP Server"]
    JAVA --> APIs["Prime Drug / Coverage / Pricing / Pharmacy APIs"]
    DSPY --> BEDROCK["AWS Bedrock LM"]
```

## Key Boundaries

- `app/framework/agent_contracts.py`: reusable runtime contracts.
- `app/framework/json_utils.py`: generic JSON parsing and path access.
- `app/framework/session_state.py`: reusable API/session state translation.
- `app/framework/mcp.py`: framework MCP boundary.
- `app/domains/formulary/policy.py`: formulary-specific result compaction,
  context updates, option history, citations, fallback answers, and placeholder
  resolution sources.
- `app/drug_agent/graph/builder.py`: deterministic LangGraph routing, session
  gating, and policy enforcement around DSPy.
- `app/agent/agentic_workflow.py`: DSPy-first plan/execute/respond loop.

## Plain UI Rule

The chat UI is intentionally not a behavior layer. The runtime flow is:

```text
Plain chat UI or parent orchestrator
Parent orchestrator
-> FastMCP drug_formulary_lookup
-> Drug coverage entrypoint
-> LangGraph workflow
-> DSPy workflow
-> MCP registry/client
-> Java MCP tools
```

The plain UI chat endpoint has been removed from the production app. Parent
orchestrators call the FastMCP `drug_formulary_lookup` tool at
`http://127.0.0.1:8000/prime-drug/mcp` and can pass the Java MCP base URL as
`mcp_server_url` when they need a scoped backend. The subagent owns
`session_context` internally by `session_id`.

## MCP Tool Contract Updates

The Java MCP reference now:

- supports both GET and POST for `/mcp/tools/list`
- returns all drug, plan, and pharmacy `responseOptions`
- avoids truncating options at the MCP layer
- keeps structured `agent.contextUpdates`, `agent.responseOptions`, and
  `agent.nextActions`

Returning all options is important because the user may later choose any item,
for example "option 28". The agent can compact what it sends to the LLM, but
session memory must retain the complete option history.

## How To Add A New Agent

1. Create a package under `app/domains/<domain>/`.
2. Implement an `AgentDomainPolicy`.
3. Add domain DSPy signatures/modules or reuse the generic ones.
4. Expose backend capabilities as MCP tools.
5. Add capability metadata to the MCP server discovery response.
6. Add scenario/evaluation tests for planning, tool calls, and response quality.

No FastAPI route, Bedrock adapter, memory store, or MCP transport rewrite should
be required.

## How To Add A New MCP Tool

1. Add the Java MCP tool method and schema in `/tools/list`.
2. Include a precise description, `inputSchema`, `outputSchema`, examples,
   `x-agent-hints`, and `x-display` metadata.
3. Return an `agent` object with status, context updates, response options, and
   candidate next actions.
4. Add a mock MCP response in tests.
5. Add a scenario test proving DSPy can select it from capability metadata.

## Verification

The framework split is covered by `tests/test_framework_boundaries.py` in
addition to the existing API, scenario, full conversation, and performance
tests.
