# Architecture

## Layers

1. Parent orchestrator calls the Python FastMCP tool or FastAPI endpoint.
2. `DrugAgentService` loads session state and parses the latest message through a DSPy module (with a deterministic fallback for tests).
3. Python calls Java `get_plans`; Java returns authoritative `serviceType` and `planCode`.
4. Drug searches run concurrently, one call per bare drug name.
5. If any drug is ambiguous, all ambiguous option groups are returned together. No coverage call occurs.
6. U65 pharmacy search occurs only after drugs are resolved. Multiple named pharmacies can be kept as a comparison batch; an unscoped list requires user selection.
7. Coverage is a Cartesian batch: every resolved drug × every confirmed pharmacy for U65; one call per drug for O65.
8. A provenance registry rejects identifiers not observed from the correct Java tool during the current run.
9. DSPy response synthesis receives only validated results and Java response hints. User-facing text excludes IDs.

## Java contract mapping

| Java tool | Python use |
|---|---|
| `get_plans(year, planName?)` | Resolve planCode and authoritative U65/O65 service type |
| `search_drugs(name, serviceType)` | Resolve each bare drug name; collect strength/form choices |
| `find_pharmacy(zipCode, radius, pharmacyName?)` | Resolve one or many U65 pharmacy NPIs |
| `resolve_location(locationDescription, suggestedZipCode?)` | Extension point when city/state is provided without a ZIP |
| `validate_coverage_readiness(...)` | Optional production guard before core coverage call |
| `check_drug_coverage(...)` | Coverage, tier, restrictions, and U65 pricing |

## Mid-session behavior

The in-memory store is intentionally replaceable. Production should use a durable LangGraph checkpointer (Postgres or another approved store). Confirmed plan and pharmacy are reused unless the user explicitly changes them. A new drug invalidates drug-specific coverage but not the plan. A changed pharmacy invalidates pharmacy-specific prices.

## Bedrock/DSPy

`BedrockConverseLM` uses the AWS Bedrock Converse API. `RequestInterpreter` and `ResponseSynthesizer` are DSPy programs when configured with an LM; tests use the deterministic fallback. In production, configure DSPy with the organization-approved Bedrock model and optimize against the included conversation/evaluation cases.

## Stateful mid-session context

Every response now includes a structured `session_context` for the parent orchestrator. The member-facing `answer` never displays internal identifiers, but the context retains the confirmed values needed for later MCP calls:

- resolved plan name, `planCode`, `serviceType`, year, and confirmation status
- active selected drugs and their confirmed `drugId` values
- complete per-drug coverage responses, including coverage status, tier, prior authorization, step therapy, quantity limits, equivalents, and other MCP fields
- pharmacy-specific pricing results keyed by confirmed pharmacy NPI
- last confirmed pharmacy ZIP, selected pharmacies, and pending selections

### Coverage-only flow

1. Ask for the plan name when the session does not contain a confirmed plan.
2. Call `get_plans`; store `planCode` and `serviceType`.
3. Call `search_drugs`; when multiple strengths/forms are returned, present all options and wait for selection.
4. Store the confirmed `drugId`.
5. For U65 coverage-only requests, call `check_drug_coverage` with `DEFAULT_U65_PHARMACY_NPI`. Do not call `find_pharmacy`.
6. Remove pharmacy-specific pricing from the member-facing coverage result and store the complete non-price coverage context for future questions.

### Mid-session coverage questions

Questions such as “What tier is it?”, “Does it require prior authorization?”, “Does it have step therapy?”, and “Is there a quantity limit?” are answered from the stored authoritative coverage response. The subagent does not repeat `get_plans`, `search_drugs`, or `check_drug_coverage` while the plan and active drug remain unchanged.

### Mid-session price flow

When the user later asks for cost or price:

1. Reuse the confirmed plan and active drug IDs.
2. Ask for a five-digit ZIP when no confirmed pharmacy ZIP exists.
3. Call `find_pharmacy` and present the returned options.
4. Store the selected pharmacy NPI.
5. Call `check_drug_coverage` once per selected drug and pharmacy.
6. Store pricing under `drug_contexts[drugId].pricing_by_pharmacy`.

### Deterministic invalidation

- New plan: clear active plan, drugs, coverage, pricing, and pharmacy state because all downstream facts are plan-dependent.
- New drug: clear active drug selection and active results, retain the confirmed plan, and preserve historical per-drug contexts.
- Pharmacy change: clear selected pharmacy and pharmacy-specific pricing only; preserve plan, drug, and base coverage details.

## Private ephemeral session ownership

The main orchestrator calls the subagent with only:

```python
drug_formulary_lookup(
    user_message="What tier is it?",
    session_id="<ephemeral page-session id>",
)
```

The subagent owns all conversational state. The parent does **not** send or
receive `session_context`. Internally, the state may contain plan codes, service
type, resolved drug IDs, pharmacy NPIs, complete coverage responses, pricing by
pharmacy, pending selections, and response-option history. Those values remain
inside the Python process and are used only for subsequent calls carrying the
same `session_id`.

The public FastMCP/FastAPI response contains only safe response metadata:

```json
{
  "status": "completed",
  "answer": "Lipitor is covered ...",
  "request_type": "new_request",
  "intent": "coverage",
  "service_type": "U65",
  "requires_user_input": false,
  "error_code": null,
  "trace_id": "..."
}
```

`results`, `pending_selection`, and `session_context` are internal model fields
excluded from serialization. Therefore drug IDs, plan codes, pharmacy NPIs, and
raw Java responses cannot be returned to the main orchestrator accidentally.

### Page refresh behavior

A backend subagent cannot independently observe a browser refresh. The main
orchestrator must create a new cryptographically random `session_id` whenever a
new page lifecycle begins. It must not persist the previous page-session ID in
local storage, cookies, a user profile, or a durable conversation record.

Recommended lifecycle:

1. On initial page load, generate a UUID/secure random session ID.
2. Reuse it for every formulary turn while that page remains open.
3. On refresh/navigation, generate a different ID.
4. Optionally call `clear_drug_formulary_session(old_session_id)` before replacing
   it when the old ID is available.

The subagent store is process-local and in-memory. State is also removed when:

- `clear_drug_formulary_session` is called;
- `DELETE /v1/drug-agent/sessions/{session_id}` is called;
- the inactivity TTL expires (`SESSION_TTL_SECONDS`, default 1800);
- the subagent process restarts.

This sample is intentionally not backed by Redis, a database, LangGraph durable
checkpointing, or a filesystem because the requirement is refresh-scoped,
ephemeral state.

### Horizontal scaling warning

Process-local sessions require sticky routing if more than one subagent instance
is running. For strict refresh-loss semantics, keep a single instance or use
session affinity. A shared durable store would preserve state across instances
and therefore changes the stated privacy/lifecycle behavior.
