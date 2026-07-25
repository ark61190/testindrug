# Drug Formulary Python Subagent

Production-oriented sample showing a controlled **LangGraph** workflow, **DSPy** interpretation and response modules, **Amazon Bedrock**, **FastAPI**, and a **FastMCP** tool that calls the supplied Java MCP server.

## Important design choices

- Java MCP responses are authoritative for plan codes, service type, drug IDs, pharmacy NPIs, coverage, tier, restrictions, and price.
- DSPy interprets language and generates grounded responses; it does not invent identifiers or benefit facts.
- Python validates state changes, identifier provenance, U65/O65 rules, batching, and stale-state invalidation.
- Multiple drugs and multiple pharmacies are modeled as a Cartesian coverage batch after all selections are confirmed.
- Ambiguous drug/pharmacy results are collected together and returned in one response; coverage waits until every required selection is resolved.
- O65 never calls `find_pharmacy` and never sends a pharmacy NPI to `check_drug_coverage`.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
pytest
uvicorn drug_agent.api.app:app --reload --port 8000
```

FastMCP server:

```bash
python -m drug_agent.mcp_server
```

## FastAPI request

```bash
curl -X POST http://localhost:8000/v1/drug-agent/query \
  -H 'content-type: application/json' \
  -d '{
    "session_id":"demo-1",
    "user_id":"member-1",
    "message":"Compare Jardiance 10 mg and Eliquis 5 mg at CVS and Walgreens near 35244",
    "plan_name":"Blue Value Gold",
    "year":"2026"
  }'
```

## Main contract

The Python subagent exposes one operation: `query_drug_formulary`. The parent orchestrator supplies authenticated plan context. Internal identifiers are never returned in the user-facing `answer`; structured internal results are available only to trusted callers.

## Tests

Tests use an in-memory fake Java MCP client, so AWS and Java are not required. Integration tests validate U65, O65, multi-drug, multi-pharmacy, ambiguous selection, mid-session reuse, identifier provenance, strict drug extraction, and DSPy plan validation.

## Expanded flow verification

The sample includes 50 numbered end-to-end user-request flows and additional
parser, API, selection, and provenance tests. See `docs/TEST_MATRIX.md`.

```bash
pytest -q
# 113 passed
```

## Private mid-session context

The API and FastMCP public response excludes `session_context`, raw tool payloads, and internal IDs. The subagent stores resolved plan, active drugs, cached coverage, pharmacies, prices, and pending input privately in memory under `session_id`. Coverage-only U65 requests use `DEFAULT_U65_PHARMACY_NPI` and do not call the pharmacy-search tool. ZIP and pharmacy selection are collected only for price/cost intents.

Configure the default U65 coverage NPI in `.env`:

```env
DEFAULT_U65_PHARMACY_NPI=1234567890
```

The included test suite verifies plan collection, drug-strength selection, cached PA/ST/QL/tier follow-ups, price escalation, and plan/drug/pharmacy invalidation.

## Main-orchestrator FastMCP contract

```python
result = await drug_formulary_lookup(
    user_message=user_message,
    session_id=page_session_id,
)
```

Do not pass `session_context` into this tool. Do not expect context back. The
subagent maintains private, in-memory state using `session_id` as its lookup key.
Generate a fresh `page_session_id` whenever the chat page loads or refreshes.

Optional cleanup:

```python
await clear_drug_formulary_session(session_id=page_session_id)
```

Public output deliberately excludes raw coverage payloads and all internal IDs.
See `docs/ARCHITECTURE.md` for lifecycle and deployment constraints.

## Java MCP JSON-RPC wiring

Set `JAVA_MCP_URL` to the Java controller's JSON-RPC endpoint, normally
`http://localhost:8080/mcp`. The Python subagent performs `initialize`,
`notifications/initialized`, `tools/list`, and then `tools/call`. It validates
each call against the live tool schema returned by Java. See
`docs/JAVA_MCP_WIRING.md` for the request envelopes and the required two-line
`get_plans` Java correction.

## Expanded DSPy usage

DSPy is now used for intent classification, entity extraction, follow-up resolution, drug-name repair, advisory tool planning, clarification wording, sanitized error recovery, tool-result interpretation, and grounded final responses. Python validates every proposed plan against the live Java `tools/list` schema and remains authoritative for session mutation, business policy, identifier provenance, and MCP execution.

See `docs/EXPANDED_DSPY_ARCHITECTURE.md`. An offline `MIPROv2` compilation example and starter trainset are under `optimization/`.
