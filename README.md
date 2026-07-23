# Prime Drug Coverage Subagent

Prime Drug Coverage Subagent is a FastMCP, FastAPI, LangGraph, DSPy, AWS Bedrock, and MCP-based subagent for prescription drug formulary questions. It helps users check drug coverage, plan availability, tiers, utilization restrictions, pharmacy-based U65 pricing, and formulary alternatives using MCP tool outputs as the source of truth.

This is not a clinical or medical advice chatbot. Responses are limited to formulary and coverage decision support.

## What This Project Does

The production integration point is a single FastMCP tool named `drug_formulary_lookup` at `http://127.0.0.1:8000/prime-drug/mcp`. The tool accepts a parent-orchestrator request, uses a LangGraph-controlled formulary workflow for deterministic state handling, delegates bounded reasoning to DSPy modules, executes tools against the Java-backed MCP server URL, and returns a grounded structured JSON response.

The production architecture is documented in `docs/production-hybrid-architecture.md`.
Detailed U65/O65 user flows with DSPy extraction, planning, tool calls, and
responses are documented in `docs/dspy-user-flow-examples.md`.

## Drug Formulary Chat Agent

A drug formulary chat agent answers questions such as:

- Is a drug covered?
- What tier is it on?
- Does it require prior authorization, step therapy, or quantity limits?
- What plans cover it?
- What will it cost for a U65 member at a selected pharmacy?
- Are formulary alternatives returned by the coverage tool?

The agent must not recommend treatment, diagnose conditions, or advise a member to take or stop medication.

## U65 And O65

`U65` means Individual or Under-65 coverage. U65 pricing is pharmacy-based, so pricing and pharmacy-comparison requests must resolve a pharmacy. Coverage-only, tier, prior authorization, step therapy, and quantity-limit questions can call coverage with the configured `U65_FALLBACK_PHARMACY_NPI` and should not force a pharmacy search.

`O65` means Medicare or Over-65 coverage. O65 does not use the Pharmacy Tool. The Python agent omits `pharmacyNpi` for O65 coverage calls; the Java MCP server applies its configured `O65_DEFAULT_PHARMACY_NPI` internally. O65 member pricing requests are blocked deterministically; O65 coverage responses should not invent pricing.

## Tool Orchestration Flow

### U65 Flow

1. Parse user request with DSPy.
2. Extract drug names, dose/form hints, year, plan name, ZIP code, radius, and pharmacy hints.
3. If only a plan name is known, call Get Plans Tool once with `planName` and `year`; Java MCP resolves `planCode` and `serviceType`.
4. Ask a follow-up if required fields are missing.
5. Call Pharmacy Tool with ZIP/radius only when the user asks for U65 pricing, pharmacy comparison, or a specific/different pharmacy.
6. Call Search Drugs Tool once per drug using the resolved `serviceType`.
7. If the user supplied a dose/form, apply it only as a constraint against Java-returned options. If it uniquely matches one option, continue; otherwise ask the user to select the exact drug option before coverage.
8. Call Coverage Tool once per drug with `drugId`, `planCode`, `year`, `serviceType=U65`, and either a user-selected `pharmacyNpi` for pricing flows or the configured fallback NPI for non-pricing coverage-detail flows.
9. Generate a grounded response with structured JSON metadata.

### O65 Flow

1. Parse user request with DSPy.
2. Extract drug names, year, and plan name.
3. If only a plan name is known, call Get Plans Tool once with `planName` and `year`; Java MCP resolves `planCode` and `serviceType`.
4. Ask a follow-up if required fields are missing.
5. Call Search Drugs Tool once per drug using the resolved `serviceType`.
6. If Search Drugs returns multiple strengths, dosage forms, package sizes, or routes for the same drug, ask the user to select the exact drug option before coverage.
7. Do not call Pharmacy Tool.
8. Call Coverage Tool once per drug and omit `pharmacyNpi`; Java applies configured `O65_DEFAULT_PHARMACY_NPI` internally.
9. Generate a grounded response without invented pricing.

### Multiple Drug Flow

For multi-drug queries, the planner searches each drug and checks coverage separately. Partial failures are preserved so one failed drug lookup does not hide successful results for other drugs.

Each drug can have multiple dosages, strengths, dosage forms, package sizes, or routes. The agent searches by bare drug name, stores dose/form hints internally, and treats Java `search_drugs` options as authoritative. It should not choose one by default unless the user's request or prior selection uniquely identifies exactly one returned option.

## MCP Tools

The Java REST APIs are exposed to the agent through MCP tools. The agent treats MCP tools as capabilities discovered from `/tools/list` and invoked through `/tools/call`.

Required tools:

- Search Drugs Tool: resolves `drugId` from a drug name and service type.
- Get Plans Tool: resolves `planCode` and `serviceType` from `planName` and `year`, or lists plans for legacy `serviceType`/`year` requests.
- Pharmacy Tool: resolves `pharmacyNpi` from ZIP/radius for U65 only.
- Coverage Tool: returns grounded coverage, tier, restrictions, pricing, and alternatives.

Tool names are configuration-driven:

- `TOOL_SEARCH_DRUGS`
- `TOOL_GET_PLANS`
- `TOOL_FIND_PHARMACY`
- `TOOL_CHECK_COVERAGE`

The registry also normalizes common argument aliases before invoking MCP.

## DSPy Modules

DSPy owns natural-language reasoning and generation. The project includes modules for:

- `IntentParser`: classifies coverage, pricing, restrictions, alternatives, comparison, and general intents.
- `ContextBuilderProgram`: optional context compression when enabled.
- `ToolPlanner`: selects MCP tools from capability metadata.
- `ToolExecutionPlanner`: optional deeper DSPy pass for dependency resolution when enabled.
- `ResponseSynthesizer`: generates grounded human-readable and structured responses.

DSPy programs live in `app/dspy_programs/`. The production chat path is wrapped by `app/drug_agent/graph/builder.py`, which handles session state, plan-name resolution, invalidation, policy gates, and result validation before and after DSPy/MCP execution. Runtime session memory is owned by the subagent `session_context` store keyed by `session_id`.

## FastMCP Tool

Run the subagent as an MCP tool server:

```bash
python mcp_service.py
```

The parent orchestrator should connect to `http://127.0.0.1:8000/prime-drug/mcp` by default and call `drug_formulary_lookup` with:

- `session_id`
- `user_message`
- `plan_name`
- `benefit_year`
- optional `user_id`
- optional `mcp_server_url`

The subagent owns `session_context` internally. It loads and saves that context by `session_id`, so the parent orchestrator does not need to carry drug, pharmacy, plan, or pending-clarification state between turns.

`mcp_server_url` is the Java MCP base URL, for example `http://host:8080/prime-drug-rest-api/mcp`. If it is omitted, the agent uses the configured `MCP_BASE_URL` or Kong settings.

## AWS Bedrock Usage

AWS Bedrock is the managed LLM provider. DSPy uses `BedrockLM` in `app/llm/bedrock.py`. Model settings and failover candidates are configuration-driven.

## Grounding And Safety

Final answers must be grounded in MCP outputs. If a field is not returned by MCP, the agent should say it is unavailable rather than inventing it.

Every response should include this boundary:

> This response is for formulary and coverage decision support only and is not medical advice.

## Missing Inputs

The agent asks focused follow-ups for missing data:

- Missing service type: ask U65 or O65.
- Missing drug name: ask which drug to check.
- Missing year with no default configured: ask for plan year.
- Missing U65 ZIP/radius: ask for pharmacy search details.
- Invalid ZIP: ask for a valid 5-digit ZIP.

## Project Structure

```text
app/
  main.py                      FastAPI app factory
  agent/
    agentic_workflow.py        DSPy plan/execute/respond loop
  drug_agent/
    api/                       Main-orchestrator subagent contract
    fastmcp_server.py          FastMCP parent-orchestrator tool
    graph/                     LangGraph workflow and route guards
    policies/                  Pricing, invalidation, and result validation
  framework/
    agent_contracts.py         Reusable runtime contracts
    json_utils.py              Generic JSON parsing helpers
    mcp.py                     Framework MCP boundary
    session_state.py           Subagent/session state translation
  domains/
    formulary/
      policy.py                Formulary-specific context/result policy
  dspy_programs/
    signatures.py              Compact DSPy signatures
    modules.py                 Modular DSPy programs
  llm/
    base.py                    LLM provider contracts
    bedrock.py                 Bedrock provider
  routers/
    tools.py                   MCP capability endpoints
    health.py                  Health endpoint
  tools/
    registry.py                MCP tool capability registry
docs/
  architecture-assessment.md
  enterprise-agent-framework-review.md
  enterprise-agent-framework-implementation.md
  adr/
  TECH_GUIDE.md
tests/
```

## Run Locally

```bash
cd /Users/ranjithkumaradepu/Documents/AI_APPS/prime-drug-agent
python -m venv .venv-mac
source .venv-mac/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`, then run:

```bash
python mcp_service.py
```

For local API health and tool metadata checks, run the FastAPI shell separately:

```bash
fastapi dev service.py
```

Open:

- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

## Environment Variables

| Variable | Purpose |
|---|---|
| `AWS_REGION` | Bedrock region |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN` | AWS credentials for local development |
| `BEDROCK_MODEL_ID` | Primary Bedrock model |
| `BEDROCK_FAILOVER_MODEL_IDS` | Optional comma-separated failover model IDs |
| `DEFAULT_COVERAGE_YEAR` | Optional default year; if absent, agent should ask when year is required |
| `MCP_BASE_URL` | Direct MCP base URL |
| `USE_KONG` / `KONG_BASE_URL` / `KONG_API_KEY` | Kong routing and auth |
| `MCP_REQUEST_TIMEOUT` | Tool timeout |
| `MCP_MAX_RETRIES` | Tool retries |
| `MCP_DISCOVERY_REQUIRED` | Fail startup if tool discovery fails |
| `TOOL_SEARCH_DRUGS` | MCP Search Drugs tool name |
| `TOOL_GET_PLANS` | MCP Get Plans tool name |
| `TOOL_FIND_PHARMACY` | MCP Pharmacy tool name |
| `TOOL_CHECK_COVERAGE` | MCP Coverage tool name |
| `DRUG_AGENT_MCP_HOST` | FastMCP host for the parent orchestrator tool server |
| `DRUG_AGENT_MCP_PORT` | FastMCP port for the parent orchestrator tool server |
| `DRUG_AGENT_MCP_PATH` | FastMCP path; default `/prime-drug/mcp` |
| `DEFAULT_PHARMACY_RADIUS` | Optional U65 pharmacy radius default |
| `O65_DEFAULT_PHARMACY_NPI` | Configured O65 coverage NPI |
| `U65_FALLBACK_PHARMACY_NPI` | U65 fallback used only for non-pricing coverage/tier/PA/ST/quantity checks |
| `ENABLE_DIRECT_TOOL_ENDPOINT` | Enable `/tools/call` for local/admin testing |
| `AGENTIC_MAX_TOOL_ROUNDS` | Maximum DSPy tool-planning/execution rounds per turn |
| `DSPY_FAST_MODE` | Use concise DSPy `Predict` modules instead of Chain-of-Thought for lower latency |
| `DSPY_CONTEXT_BUILDER_ENABLED` | Enable the optional LLM context-compression step; default keeps context assembly local |
| `DSPY_EXECUTION_PLANNER_ENABLED` | Enable the optional LLM execution-plan refinement step; default validates and executes the DSPy tool plan directly |
| `DSPY_CAPABILITY_CACHE_ENABLED` | Cache discovered MCP capability metadata inside the workflow instance |
| `LOG_LEVEL` | Logging level |
| `APP_ENV` | Runtime environment |

## Performance Tuning

The default runtime keeps DSPy/LLM reasoning for intent, tool selection, and response generation while avoiding extra Bedrock calls for mechanical steps. For the fastest production path, keep:

```bash
DSPY_FAST_MODE=true
DSPY_CONTEXT_BUILDER_ENABLED=false
DSPY_EXECUTION_PLANNER_ENABLED=false
DSPY_CAPABILITY_CACHE_ENABLED=true
```

Turn `DSPY_FAST_MODE=false`, `DSPY_CONTEXT_BUILDER_ENABLED=true`, or `DSPY_EXECUTION_PLANNER_ENABLED=true` only when you want deeper reasoning at the cost of extra latency.

## Run Tests

```bash
pytest -q
```

## Add A New MCP Tool

1. Expose the backend capability through the MCP server.
2. Confirm it appears in `/tools/list`.
3. Add or override the tool name in `.env` if needed.
4. Update MCP capability metadata and DSPy signatures if the new tool introduces new arguments or result shapes.
5. Add scenario tests that verify when the DSPy planner should and should not call the tool.

No direct UI or API code should invoke tools.

## Add A New Evaluation Query

1. Add or extend a subagent scenario test in `tests/test_formulary_chat_scenarios.py` or `tests/test_drug_agent_langgraph.py`.
2. Add MCP-shaped mock data in `tests/mock_formulary_mcp.py` when the scenario needs a new drug, plan, pharmacy, or coverage profile.
3. Assert the expected selected MCP tool calls and session context updates.
4. Later, add curated DSPy examples for optimizer training once production traces are available.

## Current Migration Notes

The live parent-orchestrator entrypoint is the FastMCP `drug_formulary_lookup` tool. It routes through the LangGraph drug coverage workflow, which delegates bounded reasoning to `DSPyAgenticWorkflow`. MCP tool usage is proposed by DSPy from discovered capability metadata, then validated by deterministic Python before execution.
