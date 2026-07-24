# User Flow Test Matrix

The project includes 50 numbered end-to-end conversation-flow tests in
`tests/test_50_user_flows.py` plus parser, API, provenance, and regression tests.

## Coverage areas

- U65 and O65 plan routing
- Requests with an explicit dose and requests without a dose
- Exact dose matching (`5 mg` does not match `2.5 mg`)
- Single-result automatic drug resolution
- Ambiguous strength/form selection
- Multiple ambiguous drugs collected in one turn
- One drug at one, two, or all nearby pharmacies
- Multiple drugs at multiple pharmacies (`N × M` batching)
- Coverage, pricing, tier, prior authorization, step therapy, quantity limits, and restrictions
- Missing plan, ZIP, pharmacy, and drug information
- ZIP-only and numeric-selection clarification responses
- Combined drug-selection and ZIP responses
- Mid-session drug additions, dose corrections, pharmacy changes, and plan changes
- Reuse of confirmed plan and pharmacy state
- Removal of a drug from an active multi-drug request
- O65 omission of `pharmacyNpi`
- Tool failures and safe error responses
- Identifier provenance and prevention of internal-ID leakage
- Covered and not-covered results in the same batch
- General formulary-term explanations without unnecessary MCP calls

## Running the suite

```bash
pytest -q
```

Expected result for this sample version:

```text
67 passed
```

The Java MCP service is mocked in these automated tests. Before production use,
run an additional contract suite against a deployed non-production Java MCP
server to verify its real payloads, authentication, timeouts, and error mapping.

## Session-context and mid-session tests

Additional tests in `tests/test_session_context_mid_session.py` verify:

- missing plan name -> plan prompt -> resolved plan stored and reused
- ambiguous strength selection -> confirmed drug ID stored
- coverage-only U65 flow uses the configured default NPI and never calls `find_pharmacy`
- default-NPI pricing is not exposed as a member-specific price
- complete coverage details are stored per drug
- cached tier, prior authorization, step therapy, quantity limit, and restriction follow-ups make no repeated MCP lookup
- mid-session price request triggers ZIP and pharmacy selection
- pharmacy-specific prices are stored by pharmacy NPI
- new-drug invalidation preserves plan and historical drug context
- pharmacy-change invalidation preserves base coverage and clears only pricing

## Private session and refresh lifecycle tests

Additional tests verify:

- same `session_id` reuses plan/drug/coverage state internally;
- a new page `session_id` cannot access prior state;
- public FastAPI serialization excludes session context, raw results, pending
  selections, NDC/drug IDs, plan codes, and pharmacy NPIs;
- explicit session clearing removes all state;
- inactivity TTL removes abandoned sessions.
