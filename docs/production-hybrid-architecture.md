# Drug Coverage Subagent Production Architecture

## Boundary

The main orchestrator remains the owner of routing into this subagent. In production it should connect to `http://127.0.0.1:8000/prime-drug/mcp` by default and call the FastMCP tool `drug_formulary_lookup`:

```json
{
  "session_id": "member-session-id",
  "user_id": "optional-user-id",
  "user_message": "Is Eliquis covered?",
  "plan_name": "Blue Advantage Complete",
  "benefit_year": 2026,
  "mcp_server_url": "http://host:8080/prime-drug-rest-api/mcp"
}
```

The Python function `handle_drug_coverage_request` remains the in-process implementation behind that tool. The subagent owns `session_context` internally and stores it by `session_id`; the parent orchestrator only needs to send the current message, plan name, benefit year, and Java MCP URL. The subagent accepts a plan name, not a pre-classified U65/O65 service type. `get_plans` is called once with `planName` and `year`; the Java MCP server at `mcp_server_url` determines whether the plan is U65 or O65 and returns `serviceType`, `planCode`, and plan confirmation context.

Only `drug_formulary_lookup` is exposed to the parent orchestrator. It does not accept or return `session_context`; that state stays inside the subagent store and is keyed by `session_id`.

## Runtime Split

The target production split is about 65-75% deterministic Python and LangGraph, 25-35% DSPy/LLM.

Deterministic Python and LangGraph own:

- Session load, normalization, and final state shaping.
- Plan-name-first resolution through `get_plans`.
- Dependency invalidation when the user changes plan, drug, ZIP, or pharmacy.
- U65/O65 policy gates, including deterministic O65 pricing refusal and U65 fallback-NPI coverage checks for non-pricing detail questions.
- Required field validation before MCP calls.
- MCP result validation so coverage results match the active plan/year/service type.
- Error shaping and typed response status.

DSPy/LLM owns:

- Intent nuance when a user phrase is ambiguous.
- Drug/pharmacy disambiguation wording.
- MCP tool planning within tool definitions and deterministic policy repair.
- Grounded response composition from Java MCP results.
- Offline prompt/program optimization with the JSONL eval seed set.

The LLM is never authoritative for `drugId`, `planCode`, `pharmacyNpi`, coverage status, tier, restrictions, or pricing. Those facts must come from Java MCP responses.

## LangGraph Flow

The production graph is implemented in `app/drug_agent/graph/builder.py` with these nodes:

```mermaid
flowchart TD
    A["load_session_state"] --> B["interpret_request"]
    B --> C["resolve_pending_clarification"]
    C --> D["apply_state_update"]
    D --> E["resolve_plan"]
    E --> F["validate_plan"]
    F --> G["validate_request_policy"]
    G -->|continue| H["resolve_drug"]
    G -->|respond| M["generate_response"]
    G -->|error| L["handle_error"]
    H --> I["resolve_multiple_drugs"]
    I --> J["resolve_pharmacy"]
    J --> K["call_coverage"]
    K --> N["validate_tool_results"]
    N -->|respond| M
    N -->|error| L
    L --> M
    M --> O["finalize_state"]
```

`call_coverage` delegates to the existing `DSPyAgenticWorkflow`, so current MCP planning behavior is preserved behind stronger state gates.

## Common Flow Examples

1. U65, single drug, no ZIP, coverage-only: plan name resolves once through Java MCP, drug search runs, and coverage can run with `U65_FALLBACK_PHARMACY_NPI`.
2. U65, single drug with ZIP: plan resolves, drug search runs, `find_pharmacy` runs, then the user selects a pharmacy before coverage.
3. U65, multiple drugs, no ZIP: each drug is searched independently; non-pricing coverage details use fallback NPI, while price waits for pharmacy.
4. U65, multiple drugs with ZIP: each drug is searched, pharmacy options are fetched, and coverage calls require selected drug and pharmacy IDs.
5. U65, multiple pharmacies: pharmacy names plus ZIP drive `find_pharmacy`; the agent presents authoritative options rather than inventing NPIs.
6. U65, no dosage: `search_drugs` may return multiple strengths, dosage forms, package sizes, or routes; the user selects the exact drug option before downstream coverage.
7. O65 coverage: plan resolves by name, drug resolves, and coverage can run without pharmacy.
8. O65 pricing: after plan resolves to O65, pricing/cost requests are blocked deterministically because O65 member pricing is unsupported.
9. Mid-session different pharmacy: previous pharmacy IDs are cleared; current drug/plan are retained only when still valid.
10. Mid-session different drug and pharmacy: previous drug and pharmacy IDs are moved to previous context fields and not reused for a new coverage call.

Drug-name resolution is not the same as drug-option resolution. A single drug
name can map to multiple MCP drug options because dosage, strength, form, route,
or package size differs. The subagent must preserve those options and ask the
user to choose the exact option before calling coverage.

## Tool Definitions And Hints

Tool definitions are used by DSPy/LLM as the allowed action surface. They provide:

- JSON input schemas so the model knows required and optional arguments.
- Output schemas and `agent.contextUpdates` hints so deterministic Python can merge state safely.
- Examples for common utterances.
- Guardrail hints such as "call `get_plans` once with `planName` and `year`", "skip `find_pharmacy` for U65 PA/tier/ST/quantity-only questions", and "require real pharmacy selection for U65 pricing."

The hints help the LLM plan correctly, but Python policy still repairs or blocks unsafe plans before MCP execution.

## Validation And Safety

- `app/drug_agent/policies/invalidation.py` clears stale IDs after user changes.
- `app/drug_agent/policies/pricing.py` blocks unsupported O65 pricing.
- `app/drug_agent/policies/validation.py` rejects coverage results that do not match active plan, year, or service type.
- `app/domains/formulary/policy.py` remains the main deterministic MCP call repair layer for search, plan, pharmacy, and coverage dependencies.

## Tests And Evals

Focused LangGraph tests are in `tests/test_drug_agent_langgraph.py`.

FastMCP contract and scoped MCP URL tests are in `tests/test_fastmcp_subagent_contract.py`.

The DSPy optimization seed set is `tests/dspy_eval/drug_agent_eval_cases.jsonl`. It now includes 75 curated U65/O65 examples covering single and multiple drugs, requests with and without dose/form hints, mixed dose/no-dose multi-drug requests, missing ZIP, multiple pharmacies, multi-drug plus multi-pharmacy comparisons, plan-name resolution, O65 pricing blocks, and mid-session corrections. It is intended for offline DSPy evaluation or optimization only; production execution should not optimize prompts at runtime.

## Production Notes

Runtime session memory is stored by the subagent `session_context` store keyed by `session_id`. If sessions need to survive process restarts, persist that store or replace it with a durable implementation; the graph no longer keeps a separate default `MemorySaver` checkpoint because that duplicated state can replay stale turns.

Instrument node transitions, MCP tool envelopes, selected calls, and final response status. Do not log raw PHI/PII or full user messages in production logs; log trace IDs, tool names, status, and safe metadata instead.

Keep Java MCP as the source of truth. If Java returns malformed or conflicting context, fail closed with a clarification or error response rather than allowing the LLM to fill the gap.
