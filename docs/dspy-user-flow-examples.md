# DSPy User Flow Examples For U65 And O65

This document shows how a parent orchestrator calls the drug coverage subagent,
how the subagent uses LangGraph and DSPy, which Java MCP tools are called, and
what kind of response returns to the user.

The important boundary is:

- The parent orchestrator calls the FastMCP tool `run_drug_coverage_subagent`.
- The parent sends the current message, `session_id`, plan name, benefit year,
  and optional Java MCP server URL.
- The subagent owns `session_context` internally by `session_id`.
- Java MCP remains authoritative for `serviceType`, `planCode`, `drugId`,
  `pharmacyNpi`, coverage, tier, restrictions, and pricing.

## Runtime Responsibilities

| Layer | What It Does At Runtime |
|---|---|
| LangGraph | Controls nodes, session load/save, state routing, policy gates, stale-state invalidation, and error handling. |
| Deterministic Python | Extracts obvious fields, validates required fields, blocks unsupported flows, validates MCP result context, and prevents unsupported tool calls. |
| DSPy/LLM | Classifies intent, interprets ambiguous phrasing, proposes allowed MCP tool calls from tool metadata, optionally refines executable plans, and writes grounded responses. |
| Java MCP | Returns all authoritative formulary facts. |

DSPy does not optimize prompts during a production user turn. Runtime uses
`dspy.Predict` by default, or `dspy.ChainOfThought` when `DSPY_FAST_MODE=false`.
DSPy optimization should happen offline against curated examples such as
`tests/dspy_eval/drug_agent_eval_cases.jsonl`, then compiled artifacts can be
versioned and loaded later.

## DSPy Runtime Stages

```mermaid
sequenceDiagram
    participant Parent as Parent Orchestrator
    participant MCPTool as FastMCP Tool
    participant Graph as LangGraph
    participant DSPy as DSPy Modules
    participant Policy as Python Policy
    participant Java as Java MCP

    Parent->>MCPTool: run_drug_coverage_subagent
    MCPTool->>Graph: session_id + message + plan_name + year
    Graph->>Graph: load stored session_context
    Graph->>Policy: normalize request and invalidate stale IDs
    Graph->>Java: get_plans(planName, year)
    Java-->>Graph: planCode + serviceType
    Graph->>Policy: validate U65/O65 rules
    Graph->>DSPy: IntentParser
    DSPy-->>Graph: intent + rationale
    Graph->>DSPy: ToolPlanner with capabilities JSON
    DSPy-->>Graph: proposed MCP calls JSON
    Graph->>Policy: validate/repair tool plan
    Graph->>Java: approved MCP tool calls
    Java-->>Graph: authoritative tool results
    Graph->>DSPy: ResponseSynthesizer with validated results
    DSPy-->>Graph: answer + metadata
    Graph->>Graph: save session_context by session_id
    MCPTool-->>Parent: structured subagent response
```

## Example 1: U65 Coverage Without ZIP

Parent call:

```json
{
  "session_id": "sess-u65-001",
  "user_id": "member-123",
  "user_message": "Is Eliquis covered?",
  "plan_name": "Blue Standardized Bronze",
  "benefit_year": 2026,
  "mcp_server_url": "http://host:8080/prime-drug-rest-api/mcp"
}
```

Flow:

| Stage | Behavior |
|---|---|
| LangGraph load | Loads stored `session_context` for `sess-u65-001`; empty on first turn. |
| Python extraction | Detects drug-like term `Eliquis`; stores it as pending drug context. |
| Java MCP plan lookup | Calls `get_plans` once with `planName=Blue Standardized Bronze` and `year=2026`. |
| Java response | Returns `serviceType=U65` and the authoritative `planCode`. |
| DSPy intent | Classifies this as coverage/formulary intent. |
| DSPy tool plan | Proposes `search_drugs` for Eliquis. It does not propose coverage yet because U65 requires pharmacy NPI. |
| Java MCP drug search | Calls `search_drugs` using the resolved `serviceType=U65`. |
| Drug-option check | If Java returns multiple Eliquis options by strength, dosage form, package size, or route, the subagent asks the user to select one. |
| Python policy | Sees no ZIP/pharmacy NPI for U65 coverage, so it blocks `check_drug_coverage`. |
| Response | Asks for the missing pharmacy search detail only. |

Possible response:

```json
{
  "status": "needs_input",
  "answer": "Eliquis can be checked on your U65 plan, but I need a pharmacy location before I can check coverage and pricing. What 5-digit ZIP code should I use?",
  "request_type": "new_request",
  "intent": "coverage",
  "service_type": "U65",
  "requires_user_input": true,
  "clarification_field": "zipcode",
  "clarification_question": "What 5-digit ZIP code should I use?"
}
```

Stored session context after the turn includes the resolved plan and pending
drug details. The parent does not need to send that context back.

## Example 2: U65 Multiple Dosages Need Selection

Parent call:

```json
{
  "session_id": "sess-u65-dosage-001",
  "user_message": "Is Adderall covered?",
  "plan_name": "Blue Standardized Bronze",
  "benefit_year": 2026
}
```

Flow:

| Stage | Behavior |
|---|---|
| Java MCP plan lookup | Resolves the plan by name and returns `serviceType=U65`. |
| DSPy intent | Classifies the request as coverage. |
| DSPy tool plan | Proposes `search_drugs` for Adderall. |
| Java MCP drug search | Returns multiple authoritative Adderall options, for example different strengths, dosage forms, package sizes, or routes. |
| Python validation | Does not pick a default `drugId`; stores returned options in `session_context.lastResponseOptions` and `optionHistory`. |
| Response | Asks the user to select the exact option. |

Possible response:

```json
{
  "status": "needs_input",
  "answer": "I found multiple Adderall options. Which one should I check: 5 mg tablet, 10 mg tablet, 20 mg tablet, or extended-release capsule?",
  "request_type": "new_request",
  "intent": "coverage",
  "service_type": "U65",
  "requires_user_input": true,
  "clarification_field": "drug_id"
}
```

Follow-up user message:

```json
{
  "session_id": "sess-u65-dosage-001",
  "user_message": "the 10 mg tablet",
  "plan_name": "Blue Standardized Bronze",
  "benefit_year": 2026
}
```

Follow-up flow:

| Stage | Behavior |
|---|---|
| LangGraph load | Loads stored drug options by `session_id`. |
| Python/DSPy reference resolution | Resolves "10 mg tablet" against the stored MCP options. |
| Python validation | Uses only the selected option's authoritative `drugId`. |
| Next step | For U65, continues to pharmacy resolution if no pharmacy NPI is confirmed. |

The same rule applies to O65. O65 can skip pharmacy search, but it still must
resolve the exact drug option before calling coverage.

## Example 3: U65 Pricing With Pharmacy

Parent call:

```json
{
  "session_id": "sess-u65-002",
  "user_message": "How much is metformin at CVS in 35244?",
  "plan_name": "Blue Standardized Bronze",
  "benefit_year": 2026
}
```

Flow:

| Stage | Behavior |
|---|---|
| Python extraction | Detects pricing intent, drug `metformin`, pharmacy name `CVS`, and ZIP `35244`. |
| Java MCP plan lookup | Calls `get_plans(planName, year)` once; Java returns `serviceType=U65`. |
| DSPy intent | Classifies as pricing or coverage-and-pricing. |
| DSPy tool plan round 1 | Proposes `search_drugs` and `find_pharmacy`. |
| Java MCP calls | `search_drugs` resolves possible metformin drug IDs; `find_pharmacy` returns CVS options near `35244`. |
| Python validation | If either drug or pharmacy is ambiguous, returns selectable options instead of inventing IDs. |
| DSPy response | Explains which option must be selected, using `agent.responseOptions` from MCP results. |

If Java returns multiple CVS pharmacies, possible response:

```json
{
  "status": "needs_input",
  "answer": "I found more than one CVS near 35244. Which pharmacy should I use?",
  "service_type": "U65",
  "requires_user_input": true,
  "clarification_field": "pharmacy_npi"
}
```

Follow-up user message:

```json
{
  "session_id": "sess-u65-002",
  "user_message": "Use the CVS on Highway 31",
  "plan_name": "Blue Standardized Bronze",
  "benefit_year": 2026
}
```

Follow-up flow:

| Stage | Behavior |
|---|---|
| LangGraph load | Loads prior plan, drug options, pharmacy options, and pending clarification by `session_id`. |
| Python/DSPy reference resolution | Resolves "CVS on Highway 31" from stored `lastResponseOptions` or `optionHistory`. |
| DSPy tool plan | Proposes `check_drug_coverage` only after `drugId`, `planCode`, `serviceType=U65`, `year`, and `pharmacyNpi` are confirmed. |
| Java MCP coverage | Calls `check_drug_coverage`. |
| Python validation | Verifies returned result matches active plan/year/service type. |
| DSPy response | Generates answer from the validated coverage/pricing result. |

Possible final response:

```json
{
  "status": "ok",
  "answer": "Metformin is covered on your U65 plan at the selected CVS. The returned tier, restrictions, quantity, days supply, and estimated member price are based on the Java MCP coverage result.",
  "request_type": "clarification_answer",
  "intent": "pricing",
  "service_type": "U65",
  "requires_user_input": false,
  "results": [
    {
      "drugName": "metformin",
      "serviceType": "U65",
      "planCode": "EAKTQCCBR",
      "pharmacyNpi": "authoritative-npi-from-mcp",
      "covered": true
    }
  ]
}
```

## Example 4: U65 Mid-Session Different Drug And Pharmacy

Assume `sess-u65-003` already has Eliquis, a resolved U65 plan, and a selected
pharmacy stored internally.

Parent call:

```json
{
  "session_id": "sess-u65-003",
  "user_message": "check for adderal at different pharmacy",
  "plan_name": "Blue Standardized Bronze",
  "benefit_year": 2026
}
```

Flow:

| Stage | Behavior |
|---|---|
| LangGraph load | Loads prior Eliquis and pharmacy context by `session_id`. |
| Python extraction | Detects new drug `adderal` and pharmacy-change language. |
| Invalidation policy | Moves previous drug/pharmacy IDs to previous-context fields and clears active `drugId` and `pharmacyNpi`. |
| DSPy intent | Keeps the turn in coverage/pricing formulary flow. |
| DSPy tool plan | Proposes `search_drugs` for the new drug. It should not reuse Eliquis drug ID or old pharmacy NPI. |
| Python policy | If no ZIP/new pharmacy location exists, asks only for the missing ZIP/pharmacy detail. |

Possible response:

```json
{
  "status": "needs_input",
  "answer": "I can check Adderall at a different pharmacy. What 5-digit ZIP code should I use to find the pharmacy?",
  "request_type": "modify_existing_request",
  "intent": "coverage",
  "service_type": "U65",
  "requires_user_input": true,
  "clarification_field": "zipcode"
}
```

This is the critical stale-state behavior: the old drug and old pharmacy are
not reused for the new coverage call.

## Example 5: O65 Coverage

Parent call:

```json
{
  "session_id": "sess-o65-001",
  "user_message": "Is Eliquis covered?",
  "plan_name": "Blue Advantage Complete",
  "benefit_year": 2026
}
```

Flow:

| Stage | Behavior |
|---|---|
| Java MCP plan lookup | Calls `get_plans(planName=Blue Advantage Complete, year=2026)` once. |
| Java response | Returns `serviceType=O65` and authoritative `planCode`. |
| Python policy | Confirms coverage is supported for O65. |
| DSPy intent | Classifies the user request as coverage/formulary. |
| DSPy tool plan | Proposes `search_drugs` and then `check_drug_coverage`. |
| Python policy | Does not call `find_pharmacy`; O65 does not use the Pharmacy Tool. |
| Coverage call | Calls `check_drug_coverage` with configured `O65_DEFAULT_PHARMACY_NPI` only if the coverage API requires a pharmacy NPI. |
| DSPy response | Explains coverage, tier, prior authorization, step therapy, quantity limits, and other restrictions from MCP output. |

Possible response:

```json
{
  "status": "ok",
  "answer": "Eliquis is covered on your O65 plan. The tier and any prior authorization, step therapy, or quantity limit details are based on the Java MCP coverage result.",
  "request_type": "new_request",
  "intent": "coverage",
  "service_type": "O65",
  "requires_user_input": false,
  "results": [
    {
      "drugName": "Eliquis",
      "serviceType": "O65",
      "covered": true,
      "tier": "value returned by MCP"
    }
  ]
}
```

## Example 6: O65 Pricing Is Blocked

Parent call:

```json
{
  "session_id": "sess-o65-002",
  "user_message": "How much is Eliquis?",
  "plan_name": "Blue Advantage Complete",
  "benefit_year": 2026
}
```

Flow:

| Stage | Behavior |
|---|---|
| Java MCP plan lookup | Calls `get_plans(planName, year)` once. |
| Java response | Returns `serviceType=O65`. |
| Python policy | Blocks pricing deterministically because O65 member pricing is unsupported. |
| DSPy tool planning | Not allowed to proceed into pharmacy or pricing tool flow. |
| Java MCP calls skipped | No `find_pharmacy`; no unsupported U65-style pricing path. |
| Response | Explains that O65 can check coverage/tier/restrictions but not member price. |

Possible response:

```json
{
  "status": "unsupported",
  "answer": "Your O65 coverage service can confirm whether Eliquis is covered and show its tier and restrictions, but it does not provide member pricing.",
  "request_type": "new_request",
  "intent": "pricing",
  "service_type": "O65",
  "requires_user_input": false,
  "error_code": "unsupported_o65_pricing"
}
```

## How DSPy Extracts And Plans

The runtime DSPy stages consume structured context rather than raw chat history
alone:

```json
{
  "message": "How much is metformin at CVS in 35244?",
  "session_context": {
    "planName": "Blue Standardized Bronze",
    "pendingPlanName": "Blue Standardized Bronze",
    "year": "2026",
    "pendingDrugNames": ["metformin"],
    "pendingPharmacyNames": ["CVS"],
    "pendingPharmacyZipCode": "35244"
  },
  "tools": [
    {"name": "get_plans", "inputSchema": "..."},
    {"name": "search_drugs", "inputSchema": "..."},
    {"name": "find_pharmacy", "inputSchema": "..."},
    {"name": "check_drug_coverage", "inputSchema": "..."}
  ]
}
```

DSPy then returns structured outputs, for example:

```json
{
  "intent": "pricing",
  "rationale": "The user asked how much a drug costs at a pharmacy.",
  "tool_plan_json": {
    "calls": [
      {
        "tool": "search_drugs",
        "args": {"drugName": "metformin", "serviceType": "U65"},
        "rationale": "Resolve authoritative drug ID before coverage."
      },
      {
        "tool": "find_pharmacy",
        "args": {"zipCode": "35244", "pharmacyName": "CVS", "radius": 10},
        "rationale": "Resolve authoritative pharmacy NPI for U65 pricing."
      }
    ],
    "done": false
  }
}
```

Python then validates and normalizes the plan. If a proposed call is missing a
required argument, uses a stale ID, calls an unsupported tool, or violates
U65/O65 policy, it is repaired or blocked before Java MCP is called.

## How DSPy Is Optimized

Runtime extraction and planning are not the same as DSPy optimization.

At runtime:

- `IntentParser` classifies the turn.
- `ContextBuilderProgram` optionally compresses session and memory context.
- `ToolPlanner` proposes allowed MCP calls from current context and tool schemas.
- `ToolExecutionPlanner` optionally resolves dependencies from prior tool
  results.
- `ResponseSynthesizer` writes the grounded answer and metadata.

Offline optimization:

- Uses curated examples from `tests/dspy_eval/drug_agent_eval_cases.jsonl`.
- Scores whether DSPy produced the expected intent, request type, tool calls,
  clarification behavior, and safe response shape.
- Can compile improved DSPy programs/prompts for deployment.
- Should not run live optimization during member requests because it is slower,
  less predictable, and harder to audit.

Good optimization examples include:

| Example | Expected Learning |
|---|---|
| `u65_single_no_zip_001` | Do not call U65 coverage without pharmacy context. |
| `u65_multi_no_zip_011` | Search each requested drug independently. |
| `u65_mid_new_drug_diff_pharmacy_023` | Clear stale drug/pharmacy IDs on mid-session changes. |
| `o65_single_coverage_031` | O65 coverage can run without pharmacy search. |
| `o65_single_price_032` | O65 pricing must be blocked deterministically. |

## Safety Rules In Every Flow

- Do not infer U65 or O65 from plan-name text; call `get_plans`.
- Do not invent `drugId`, `planCode`, `pharmacyNpi`, tier, coverage, restriction,
  or price.
- Do not choose a drug option by default when `search_drugs` returns multiple
  dosages, strengths, dosage forms, package sizes, or routes.
- Do not call `find_pharmacy` for O65.
- Do not call U65 coverage/pricing without an authoritative pharmacy NPI.
- Ask focused clarification questions for missing ZIP, ambiguous drug form, or
  ambiguous plan/pharmacy.
- Validate coverage results against active plan, year, and service type before
  generating the final answer.
