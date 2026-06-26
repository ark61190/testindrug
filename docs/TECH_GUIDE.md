# Prime Drug Agent Technical Guide

## Purpose

This guide explains how DSPy, LLMs, AWS Bedrock, LangChain, MCP, Java REST APIs, and the plain chat UI fit together in the Drug Formulary Chat Agent.

## DSPy

DSPy is the primary reasoning layer. It is used for structured reasoning, prompt optimization, signatures, modules, intent parsing, entity extraction, clarification planning, MCP tool planning, response synthesis, and evaluation.

Key modules:

- `IntentParser`: determines whether the user asks about coverage, pricing, restrictions, alternatives, prior authorization, plan comparison, or general formulary help.
- `EntityExtractor`: extracts drug names, U65/O65 service type, year, ZIP, radius, plan hints, and flags such as pricing or alternatives requested.
- `ClarificationPlanner`: determines missing required fields and asks focused follow-up questions.
- `ToolPlanner`: chooses MCP capabilities from discovered tool metadata.
- `ToolExecutionPlanner`: optional deeper DSPy pass for executable tool-call refinement when enabled.
- `CoverageReasoner`: interprets coverage tool output.
- `ResponseSynthesizer`: produces grounded human-readable and structured responses.

DSPy programs live in `app/dspy_programs/`. Legacy deterministic compatibility modules have been removed from the production path.

Latency-sensitive deployments should keep `DSPY_FAST_MODE=true`, which uses concise DSPy `Predict` modules for structured reasoning. Set `DSPY_FAST_MODE=false` to use Chain-of-Thought modules when deeper reasoning is worth the extra Bedrock latency.

## LLM

The LLM understands natural language, extracts structured entities, plans tool usage, and generates user-friendly responses. It should not be treated as a source of formulary truth. Formulary facts must come from MCP tool outputs.

The default fast path keeps LLM calls for intent classification, MCP tool selection, and grounded response generation. Mechanical context assembly and execution-plan pass-through are local by default and can be re-enabled with `DSPY_CONTEXT_BUILDER_ENABLED=true` and `DSPY_EXECUTION_PLANNER_ENABLED=true`.

## AWS Bedrock

AWS Bedrock is the managed LLM provider. The Bedrock runtime client, provider
abstraction, health check, and DSPy LM adapter are centralized in
`app/llm/bedrock.py`.

Configuration:

- `AWS_REGION`
- `BEDROCK_MODEL_ID`
- `BEDROCK_FAILOVER_MODEL_IDS`
- `LLM_PROVIDER=bedrock`

Future Bedrock models should be added through configuration and provider abstractions, not scattered through business logic.

## LangChain

LangChain is used only where useful for tool wrappers, MCP integration, and agent plumbing. It should not contain business logic. DSPy owns reasoning; deterministic code is limited to transport validation, schema validation, security policy, error handling, and context merging.

## MCP

MCP is the tool layer between the AI agent and backend formulary systems. The agent discovers tools from the MCP server and invokes them through the registry.

Core files:

- `app/mcp_client.py`: HTTP MCP transport, retry, timeout, correlation IDs, response unwrapping.
- `app/tools/registry.py`: capability registry, metadata, health, invocation, fallback definitions.

## Java REST APIs

Existing Java REST APIs should be wrapped or exposed as MCP tools. The agent should not call Java REST endpoints directly from UI or business logic. Once exposed through MCP, each tool becomes a capability with metadata and schema.

## Required MCP Tools

### Search Drugs Tool

Purpose: find the correct `drugId` for a drug name and service type.

Inputs:

- drug name
- service type (`U65` or `O65`)

Outputs:

- `drugId`
- normalized drug name
- drug metadata returned by the backend

### Get Plans Tool

Purpose: find plans for service type and year.

Inputs:

- `serviceType`
- `year`

Outputs:

- `planCode`
- plan name
- year
- service type

### Pharmacy Tool

Purpose: resolve pharmacies and pharmacy NPIs for U65 pricing.

Inputs:

- ZIP code
- radius

Outputs:

- `pharmacyNpi`
- pharmacy name
- address/distance
- pricing-related metadata when available

Rules:

- Use only for U65.
- Do not call for O65.
- U65 coverage/pricing should use the pharmacy NPI returned by this tool.

### Coverage Tool

Purpose: final source of truth for drug coverage.

Inputs:

- `drugId`
- `year`
- `planCode`
- `serviceType`
- `pharmacyNpi`

Outputs:

- coverage status
- tier
- restrictions
- prior authorization
- step therapy
- quantity limits
- pricing when available
- alternatives when available
- raw fields used for grounding

## Coverage Lookup

Coverage lookup depends on resolved identifiers:

1. Drug name must resolve to `drugId`.
2. Service type and year must resolve to a plan or plan list.
3. U65 requires a pharmacy NPI from Pharmacy Tool.
4. O65 uses configured `O65_DEFAULT_PHARMACY_NPI`.
5. Coverage Tool returns the grounded answer facts.

## Multiple Drug Lookup

For multiple drugs:

1. Extract every drug name.
2. Search each drug independently.
3. Call Coverage Tool once per resolved drug.
4. Preserve each result separately.
5. Return partial success when one drug succeeds and another fails.
6. Do not merge drug IDs, coverage fields, or pricing across drugs.

## Missing Inputs

The planner should ask for missing required fields before calling tools:

- Missing service type: ask U65 or O65.
- Missing drug name: ask for the drug.
- Missing year with no default: ask for year.
- U65 missing ZIP/radius: ask for pharmacy search details.
- Invalid ZIP: ask for a valid 5-digit ZIP.

## Grounding

The LLM may format and explain results, but it must not invent:

- coverage status
- tier
- restrictions
- prior authorization
- step therapy
- quantity limits
- pricing
- alternatives
- plan codes
- drug IDs
- pharmacy NPIs

If MCP does not return a field, the response should say that the information was not returned.

## Plain Chat UI

The UI in `chat_ui/index.html` is intentionally simple and is not a behavior
layer. It sends messages to FastAPI and displays agent output. Plan-type
selection, clarification, tool selection, and response generation belong to
DSPy, the agent runtime, and MCP capability metadata.

## Observability

Use structured logs and trace events for:

- request ID
- parsed intent
- extracted entities
- selected tools
- sanitized tool inputs
- tool success/failure
- response metadata

Avoid logging PHI, secrets, tokens, raw credentials, or unnecessary sensitive details.

## Scenario Regression Tests

Scenario regressions live in `tests/test_formulary_chat_scenarios.py`, with MCP-shaped mock data in `tests/mock_formulary_mcp.py`.

The tests validate:

- expected tool call sequence
- multi-turn option resolution
- same-location follow-up questions
- U65 pharmacy pricing flows
- O65 no-pharmacy-pricing flows
- multi-drug and multi-pharmacy coverage calls

Run:

```bash
pytest tests/test_formulary_chat_scenarios.py -q
```

## Local Run

```bash
python -m venv .venv-mac
source .venv-mac/bin/activate
pip install -r requirements.txt
cp .env.example .env
fastapi dev service.py
```

## Next Production Steps

1. Evaluate the live DSPy agentic workflow against curated U65/O65 scenarios.
2. Move source Java MCP tool descriptions to capability-first metadata, matching the Python registry enrichment.
3. Add a durable memory store.
4. Add vector retrieval for plan documents and formulary policies.
5. Compile DSPy programs against curated examples.
6. Add LangSmith or OpenTelemetry export for traces.
