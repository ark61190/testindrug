# Prime Drug Formulary Chat Agent

Prime Drug Formulary Chat Agent is a FastAPI, DSPy, AWS Bedrock, and MCP-based chat agent for prescription drug formulary questions. It helps users check drug coverage, plan availability, tiers, utilization restrictions, pharmacy-based U65 pricing, and formulary alternatives using MCP tool outputs as the source of truth.

This is not a clinical or medical advice chatbot. Responses are limited to formulary and coverage decision support.

## What This Project Does

The application accepts chat messages, uses DSPy modules to interpret intent and entities, plans MCP tool calls, executes tools against the Java-backed MCP server, and returns grounded answers. It supports human-readable chat responses and structured JSON responses for parent orchestrators or API clients.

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

`U65` means Individual or Under-65 coverage. U65 pricing is pharmacy-based, so the agent must resolve a pharmacy before asking for coverage/pricing.

`O65` means Medicare or Over-65 coverage. O65 does not use the Pharmacy Tool. The coverage tool still requires a `pharmacyNpi`, so the agent injects `O65_DEFAULT_PHARMACY_NPI` from configuration. O65 responses should not show pricing unless the Coverage Tool explicitly returns valid pricing.

## Tool Orchestration Flow

### U65 Flow

1. Parse user request with DSPy.
2. Extract drug names, year, service type, ZIP code, radius, and plan hints.
3. Ask a follow-up if required fields are missing.
4. Call Pharmacy Tool with ZIP/radius.
5. Call Search Drugs Tool once per drug.
6. Call Get Plans Tool for service type and year.
7. Call Coverage Tool once per drug with `drugId`, `planCode`, `year`, `serviceType=U65`, and `pharmacyNpi` from the Pharmacy Tool.
8. Generate a grounded response with structured JSON metadata.

### O65 Flow

1. Parse user request with DSPy.
2. Extract drug names, year, service type, and plan hints.
3. Ask a follow-up if required fields are missing.
4. Call Search Drugs Tool once per drug.
5. Call Get Plans Tool for service type and year.
6. Do not call Pharmacy Tool.
7. Call Coverage Tool once per drug with configured `O65_DEFAULT_PHARMACY_NPI`.
8. Generate a grounded response without invented pricing.

### Multiple Drug Flow

For multi-drug queries, the planner searches each drug and checks coverage separately. Partial failures are preserved so one failed drug lookup does not hide successful results for other drugs.

## MCP Tools

The Java REST APIs are exposed to the agent through MCP tools. The agent treats MCP tools as capabilities discovered from `/tools/list` and invoked through `/tools/call`.

Required tools:

- Search Drugs Tool: resolves `drugId` from a drug name and service type.
- Get Plans Tool: resolves available plans for `serviceType` and `year`.
- Pharmacy Tool: resolves `pharmacyNpi` from ZIP/radius for U65 only.
- Coverage Tool: returns grounded coverage, tier, restrictions, pricing, and alternatives.

Tool names are configuration-driven:

- `TOOL_SEARCH_DRUGS`
- `TOOL_GET_PLANS`
- `TOOL_FIND_PHARMACY`
- `TOOL_CHECK_COVERAGE`
- `TOOL_START_SESSION`

The registry also normalizes common argument aliases before invoking MCP.

## DSPy Modules

DSPy owns natural-language reasoning and generation. The project includes modules for:

- `IntentParser`: classifies coverage, pricing, restrictions, alternatives, comparison, and general intents.
- `EntityExtractor`: extracts drug names, service type, year, ZIP, radius, plan hints, and request flags.
- `ClarificationPlanner`: asks focused follow-ups for missing fields.
- `ToolPlanner`: selects MCP tools from capability metadata.
- `ToolExecutionPlanner`: resolves planned tool dependencies.
- `CoverageReasoner`: reasons over coverage outputs.
- `ResponseSynthesizer`: generates grounded human-readable and structured responses.
- `FollowUpProgram`: proposes safe next actions.

Legacy compatibility modules remain in `app/dspy_modules.py` while new modular programs live in `app/dspy_programs/`.

## LangChain Usage

LangChain is used only where useful for tool wrappers and integration plumbing. Business reasoning stays in DSPy and domain policy layers.

## AWS Bedrock Usage

AWS Bedrock is the managed LLM provider. DSPy uses `BedrockLM`, which routes through the provider factory in `app/llm/`. Model settings and failover candidates are configuration-driven.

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
    orchestrator.py            Central sub-agent turn boundary
    formulary_planner.py       Structured MCP tool planning
  dspy_programs/
    signatures.py              Compact DSPy signatures
    modules.py                 Modular DSPy programs
    optimizers.py              DSPy optimizer hooks
  graph/
    workflow.py                Legacy-compatible sequential workflow
    state.py                   Agent state schema
  llm/
    base.py                    LLM provider contracts
    bedrock.py                 Bedrock provider
    factory.py                 Provider factory
  memory/
    store.py                   Memory abstraction
  knowledge/
    retrieval.py               RAG abstraction
  observability/
    tracing.py                 Trace context
  orchestration/
    plan_type_gate.py          U65/O65 policy gate
  routers/
    chat.py                    UI chat endpoint
    structured_chat.py         Structured /chat endpoint
    tools.py                   MCP capability endpoints
    health.py                  Health endpoint
  tools/
    registry.py                MCP tool capability registry
docs/
  architecture-assessment.md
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
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

or:

```bash
python run.py
```

Open:

- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health
- Structured chat: `POST /chat`
- UI chat: `POST /prime-drug-rest-api/druglookup/chat`

## Environment Variables

| Variable | Purpose |
|---|---|
| `AWS_REGION` | Bedrock region |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN` | AWS credentials for local development |
| `BEDROCK_MODEL_ID` | Primary Bedrock model |
| `BEDROCK_FAILOVER_MODEL_IDS` | Optional comma-separated failover model IDs |
| `LLM_PROVIDER` | Defaults to `bedrock` |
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
| `TOOL_START_SESSION` | MCP session tool name |
| `DEFAULT_PHARMACY_RADIUS` | Optional U65 pharmacy radius default |
| `O65_DEFAULT_PHARMACY_NPI` | Configured O65 coverage NPI |
| `U65_FALLBACK_PHARMACY_NPI` | Optional dev-only U65 fallback NPI; leave blank in production |
| `ENABLE_DIRECT_TOOL_ENDPOINT` | Enable `/tools/call` for local/admin testing |
| `LANGSMITH_TRACING` | Enables tracing correlation when configured |
| `LOG_LEVEL` | Logging level |
| `APP_ENV` | Runtime environment |

## Run Tests

```bash
pytest -q
```

The evaluation-style planner tests are in `tests/test_formulary_planner.py`.

## Add A New MCP Tool

1. Expose the backend capability through the MCP server.
2. Confirm it appears in `/tools/list`.
3. Add or override the tool name in `.env` if needed.
4. Update DSPy capability planning examples/evaluations.
5. Add evaluation scenarios that verify when the tool should and should not be called.

No direct UI or API code should invoke tools.

## Add A New Evaluation Query

1. Add an `EvaluationScenario` in `app/evaluation/scenarios.py`.
2. Provide the expected structured entities, expected tools, forbidden tools, and clarification fields.
3. Add assertions in `tests/test_formulary_planner.py` if the case introduces new behavior.
4. Later, add DSPy examples for optimizer training once a curated dataset is available.

## Current Migration Notes

The repository now has a production platform spine around the legacy workflow. The next migration step is to route the live chat endpoint through the new DSPy entity extractor and structured planner directly, then retire duplicated legacy routing logic after parity tests pass.
