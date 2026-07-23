# DSPy User Flow Examples For U65 And O65

This document shows how a parent orchestrator calls the drug coverage subagent,
how the subagent uses LangGraph and DSPy, which Java MCP tools are called, and
what kind of response returns to the user.

The important boundary is:

- The parent orchestrator calls the FastMCP tool `drug_formulary_lookup` at `http://127.0.0.1:8000/prime-drug/mcp`.
- The parent sends the current message, `session_id`, plan name, benefit year,
  and optional Java MCP server URL.
- The subagent owns `session_context` internally by `session_id`.
- `drug_formulary_lookup` is the only FastMCP tool exposed for this subagent.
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

    Parent->>MCPTool: drug_formulary_lookup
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
| DSPy tool plan | Proposes `search_drugs` for Eliquis. |
| Java MCP drug search | Calls `search_drugs` using the resolved `serviceType=U65`. |
| Drug-option check | If Java returns multiple Eliquis options by strength, dosage form, package size, or route, the subagent asks the user to select one. |
| Python policy | For coverage-only U65 with no pharmacy need, injects configured `U65_FALLBACK_PHARMACY_NPI` and allows `check_drug_coverage`. |
| Response | Returns full coverage facts from Java: covered/not covered, tier, prior authorization, step therapy, quantity limits, equivalents, and a note that pharmacy pricing needs a selected pharmacy. |

Possible response:

```json
{
  "status": "ok",
  "answer": "Eliquis is covered under Blue Standardized Bronze. Tier: Preferred Brand. Prior authorization: not required. Step therapy: not required. Quantity limits: do not apply. U65 pricing can be checked after the member selects a pharmacy.",
  "request_type": "new_request",
  "intent": "coverage",
  "service_type": "U65",
  "requires_user_input": false
}
```

Stored session context after the turn includes the resolved plan and pending
drug details. The parent does not need to send that context back.

## Example 1A: U65 Prior Authorization Only

Parent call:

```json
{
  "session_id": "sess-u65-pa-001",
  "user_message": "Is prior authorization required for Lipitor drug?",
  "plan_name": "Blue Standardized Bronze",
  "benefit_year": 2026
}
```

Flow:

| Stage | Behavior |
|---|---|
| Python extraction | Classifies `prior_authorization` and extracts the bare drug name `lipitor`. |
| Java MCP plan lookup | Calls `get_plans(planName, year)` once; Java returns U65 plan context. |
| DSPy tool plan | Proposes `search_drugs` if `drugId` is not already known. |
| Python policy | Skips `find_pharmacy` because PA is not a pricing intent. It injects `U65_FALLBACK_PHARMACY_NPI` only to satisfy the coverage API. |
| Java MCP coverage | Calls `check_drug_coverage` and reads `utilizationManagement.priorAuthorizationRequired`. |
| Response shaper | Returns only the PA answer, then offers other available details such as coverage, tier, step therapy, quantity limits, or U65 pricing. |

Possible response:

```json
{
  "status": "ok",
  "answer": "Lipitor Oral Tablet 10 MG: prior authorization is not required under Blue Standardized Bronze. I can also provide coverage status, tier, step therapy, quantity limits, or U65 pharmacy pricing.",
  "intent": "prior_authorization",
  "service_type": "U65",
  "requires_user_input": false
}
```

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
      "planDescription": "Blue Standardized Bronze",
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
| Coverage call | Calls `check_drug_coverage` without `pharmacyNpi`; Java applies its configured O65 default internally. |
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

## Additional Flow Matrix

These examples use the same FastMCP contract: the parent sends `session_id`,
`user_message`, `plan_name`, and `benefit_year`; the subagent keeps
`session_context` internally. Java MCP remains the source of truth for every
identifier and coverage fact.

| Flow | Example User Message | DSPy/Python Extraction | Expected Tool Path | Response Shape |
|---|---|---|---|---|
| U65 single drug, dose, no ZIP | `Is Lipitor 10 mg covered?` | `pendingDrugNames=["lipitor"]`, `pendingDrugDoseHints.lipitor.strengthHints=["10 mg"]`, intent `coverage` | `get_plans(planName,year)` -> `search_drugs(name="lipitor")` -> auto-select unique 10 MG Java option -> `check_drug_coverage` with fallback NPI | Full coverage: covered/not covered, tier, PA, ST, QL, alternatives; pricing only offered as optional next info. |
| U65 single drug, no dose, no ZIP | `Is Lipitor covered?` | `pendingDrugNames=["lipitor"]`, no dose hint | `get_plans` -> `search_drugs`; if Java returns 10 MG and 20 MG, stop for selection | Ask the user which strength/form to use. |
| U65 multiple drugs, all with dose, no ZIP | `Are Lipitor 10 mg and metformin 500 mg covered?` | Two pending drugs, two dose hints | `get_plans` -> one `search_drugs` per drug -> one coverage call per uniquely matched drug with fallback NPI | Full coverage line per drug; no pharmacy search. |
| U65 multiple drugs, mixed dose/no dose, no ZIP | `Are Lipitor 10 mg and Adderall covered?` | Lipitor has 10 mg hint; Adderall has no hint | `get_plans` -> `search_drugs("lipitor")` -> `search_drugs("adderall")`; coverage only for uniquely resolved drugs | Ask for Adderall strength/form before completing any ambiguous coverage. |
| U65 multiple drugs, mixed dose, ZIP | `Check Lipitor 10 mg and Adderall at CVS near 35244` | Drug hints plus `pendingPharmacyNames=["CVS"]`, ZIP `35244` | `get_plans` -> two drug searches -> `find_pharmacy(CVS,35244)` | Ask for the exact Adderall option or exact CVS option when Java returns multiple choices. |
| U65 one drug, multiple pharmacies | `Compare Lipitor 10 mg prices at CVS and Walgreens in 35244` | Pricing intent, one drug dose hint, two pharmacy names | `get_plans` -> `search_drugs("lipitor")` -> `find_pharmacy(CVS,35244)` and `find_pharmacy(Walgreens,35244)` -> coverage/pricing per selected NPI | Price comparison by pharmacy after confirmed NPIs; highlight only data returned by Java. |
| U65 multiple drugs, multiple pharmacies, all doses | `Compare Lipitor 10 mg and metformin 500 mg at CVS and Walgreens in 35244` | Two exact drug constraints, two pharmacy names | `get_plans` -> two drug searches -> two pharmacy searches -> coverage matrix after IDs are confirmed | Matrix-style answer: drug, pharmacy, covered, tier, restrictions, estimated U65 price. |
| U65 multiple drugs, multiple pharmacies, mixed dose | `Compare Lipitor 10 mg and Adderall at CVS and Walgreens in 35244` | Lipitor exact, Adderall ambiguous, two pharmacy names | Same as above, but stop before final matrix if Adderall or pharmacy options remain ambiguous | Ask for the unresolved drug/pharmacy selection; preserve resolved items in session context. |
| U65 PA with dose and pharmacy text | `Does Lipitor 10 mg need prior authorization at CVS in 35244?` | Intent `prior_authorization`; pharmacy words are not pricing intent | `get_plans` -> `search_drugs("lipitor")` -> auto-select 10 MG -> `check_drug_coverage` with fallback NPI | Answer only PA required/not required; offer coverage, tier, ST, QL, or pricing. |
| U65 mid-session new drug same pharmacy | `Now check Lipitor 10 mg at the same pharmacy` | Clear previous active drug, keep confirmed plan/pharmacy | `search_drugs("lipitor")` -> auto-select 10 MG -> `check_drug_coverage` with stored pharmacy NPI | Full coverage/pricing if stored pharmacy is confirmed. |
| U65 mid-session mixed drugs same pharmacy | `Also check Lipitor 10 mg and Adderall at the same pharmacy` | Extend request; one exact drug, one ambiguous drug | `search_drugs("lipitor")` and `search_drugs("adderall")`; use stored pharmacy only after drug IDs are confirmed | Ask for Adderall option if needed, then continue using same pharmacy. |
| U65 mid-session multiple pharmacies | `Compare that same drug at CVS and Publix in 35244` | Keep current drug/plan, set pharmacy comparison intent | `find_pharmacy(CVS,35244)` and `find_pharmacy(Publix,35244)` -> coverage/pricing per selected NPI | Pharmacy comparison for the stored drug. |
| O65 single drug with dose | `Is Eliquis 5 mg covered?` | `pendingDrugNames=["eliquis"]`, dose hint `5 mg` | `get_plans` -> `search_drugs("eliquis")` -> auto-select 5 MG -> `check_drug_coverage` without pharmacy NPI | Full O65 coverage, tier, PA, ST, QL; no pricing. |
| O65 multiple drugs, mixed dose | `Are Eliquis 5 mg and Adderall covered?` | Eliquis exact, Adderall ambiguous | `get_plans` -> two drug searches; coverage only after each drug ID is confirmed | Ask for Adderall strength/form when multiple options remain. |
| O65 pharmacy mentioned | `Check Eliquis 5 mg at Walgreens in 35244` | O65 coverage intent; pharmacy text ignored for tool planning | `get_plans` -> `search_drugs("eliquis")` -> `check_drug_coverage` without `pharmacyNpi` | Explain O65 coverage; do not call pharmacy tool and do not invent pricing. |

## Exact Prompt Coverage Set

These are the exact production-style prompts added to the DSPy evaluation set.
They cover the real wording shapes that tend to break brittle extraction:
`near me`, `selected earlier`, dose correction, multiple pharmacies, multiple
drugs, restriction-only questions, and mid-session plan change.

| User Prompt | Intent | Key Extraction | Tool Behavior | Response Behavior |
|---|---|---|---|---|
| `Is Jardiance covered under my plan?` | `coverage` | drug `jardiance`; plan from parent `plan_name` | `get_plans` once, `search_drugs`, then coverage if unique | Full coverage, tier, PA, ST, QL; no pharmacy pricing unless requested. |
| `What tier is Eliquis?` | `tier` | drug `eliquis` | U65 uses fallback NPI; O65 omits pharmacy | Tier-only answer, then offer coverage/pricing/restrictions. |
| `How much will I pay for Ozempic?` | `pricing` | drug `ozempic`; no ZIP/pharmacy | Resolve plan and drug; ask ZIP/pharmacy before U65 pricing | Does not invent pharmacy or price. |
| `Does Jardiance require prior authorization?` | `prior_authorization` | drug `jardiance` | Coverage tool only; skip pharmacy search for U65 | PA-only answer plus optional next details. |
| `Is there any step therapy requirement for Eliquis?` | `step_therapy` | drug `eliquis` from `for Eliquis` | Coverage tool only; skip pharmacy search for U65 | Step-therapy-only answer. |
| `Does my plan have a quantity limit for Ozempic?` | `quantity_limit` | drug `ozempic`, not `my plan` | Coverage tool only; skip pharmacy search for U65 | Quantity-limit-only answer with detail when returned. |
| `How much is Jardiance at CVS near ZIP code 35244?` | `pricing` | drug `jardiance`, pharmacy `CVS`, ZIP `35244` | `find_pharmacy` before coverage/pricing | Ask for exact CVS if multiple are returned, then price. |
| `Check the price of Eliquis at Walgreens near me.` | `pricing` | drug `eliquis`, pharmacy `Walgreens`, no trusted ZIP | Resolve drug; ask for ZIP unless session already has trusted location | No fabricated location from `near me`. |
| `Is Metformin covered, and what tier is it?` | `coverage` | drug `metformin`; tier requested in wording | Coverage tool | Coverage answer includes tier. |
| `Are Jardiance, Eliquis, and Ozempic covered under my plan?` | `coverage` | three pending drug names | One `search_drugs` per drug; coverage only for uniquely resolved options | Multi-drug answer or focused selection prompt. |
| `Compare the price of Jardiance at CVS and Walgreens.` | `pricing` | drug `jardiance`, pharmacies `CVS` and `Walgreens`, no ZIP | Ask ZIP before pharmacy lookup | No NPI or price invented. |
| `Which nearby pharmacy has the lowest price for Eliquis?` | `pricing` | drug `eliquis`; cheapest-pharmacy intent | Ask ZIP/radius before pharmacy comparison | Compares only returned pharmacy pricing. |
| `Is Jardiance 10 mg covered?` | `coverage` | drug `jardiance`, dose hint `10 mg` | Search bare drug; auto-select only one exact Java match | Coverage for exact matched strength or ask selection. |
| `What about Jardiance 25 mg?` | `coverage` | follow-up drug `jardiance`, dose hint `25 mg` | Clears stale drug ID and searches current dose | Continues mid-session without losing plan context. |
| `Does the injectable form of Ozempic have any restrictions?` | `coverage` | drug `ozempic`, form hint `injectable` | Search bare drug and use form hint to disambiguate | Restrictions are reported from coverage result. |
| `I meant Eliquis 5 mg, not 2.5 mg.` | `coverage` correction | drug `eliquis`, active dose hint `5 mg`; rejected `2.5 mg` ignored | Clears stale drug ID and searches exact corrected dose | Corrected coverage answer or drug-option prompt. |
| `Check Metformin also.` | `coverage` extension | adds drug `metformin` | Search Metformin; reuse confirmed plan/pharmacy only when valid | Adds result to current session. |
| `How much will it cost at the pharmacy I selected earlier?` | `pricing` follow-up | uses stored confirmed drug/plan/pharmacy by `session_id` | Coverage/pricing call with stored NPI | Pricing answer; no session context exposed to parent. |
| `What does prior authorization mean?` | `explain_term` | definition-only, no drug required | No plan, drug, pharmacy, or coverage tools | Plain formulary explanation, not a coverage lookup. |
| `My plan changed. Can you check Jardiance coverage under my new Gold plan?` | `coverage` correction | drug `jardiance`, pending plan `gold plan` | Clear stale plan/drug/coverage IDs; `get_plans` resolves the new plan | Coverage after new plan and drug are confirmed. |
| `Is adderal covered under my insurance?` | `coverage` | drug `adderal`, no dose | `get_plans` -> `search_drugs`; stop if Java returns multiple strengths/forms | Ask the user to select the exact Adderall strength/form; do not call pharmacy or coverage using an unselected option. |
| `now check the price for that drug` after a step-therapy answer | `pricing` follow-up | stored drug/plan, fallback NPI cleared | Ask ZIP/pharmacy before pricing | The fallback NPI from the prior restriction check is not reused for pricing. |
| `use the first one` after pharmacy options | `pricing` clarification | selected `pharmacyNpi` resolved from internal `optionHistory` | `check_drug_coverage` with confirmed pharmacy NPI | Price response is based on the selected pharmacy. |

The optimized behavior is intentionally hybrid. DSPy interprets the user's
natural language and proposes tools. Python enforces the fast deterministic
rules: plan lookup happens once by plan name, U65 non-pricing detail calls use
the fallback NPI, O65 never calls pharmacy, and dose hints only auto-select a
drug when exactly one Java option matches.

## How DSPy Extracts And Plans

The runtime DSPy stages consume structured context rather than raw chat history
alone:

```json
{
  "message": "How much is metformin 500 mg at CVS in 35244?",
  "session_context": {
    "planName": "Blue Standardized Bronze",
    "pendingPlanName": "Blue Standardized Bronze",
    "year": "2026",
    "pendingDrugNames": ["metformin"],
    "pendingDrugDoseHints": {
      "metformin": {
        "strengthHints": ["500 mg"]
      }
    },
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
        "args": {"name": "metformin", "serviceType": "U65"},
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
| `u65_single_no_zip_001` | Use fallback NPI for U65 coverage-only questions without pharmacy context. |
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
- Do not call U65 pricing or pharmacy comparison without an authoritative user-selected pharmacy NPI.
- For U65 coverage-only, tier, PA, step therapy, or quantity-limit checks, use only the configured fallback NPI and do not present it as the member's selected pharmacy.
- Ask focused clarification questions for missing ZIP, ambiguous drug form, or
  ambiguous plan/pharmacy.
- Validate coverage results against active plan, year, and service type before
  generating the final answer.
