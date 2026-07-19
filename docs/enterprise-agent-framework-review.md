# Enterprise AI Agent Framework Review

Date: 2026-06-26

Implementation update: the first migration slice has been applied. Reusable
framework contracts/helpers now live under `app/framework`, formulary-specific
context/result behavior lives under `app/domains/formulary`, the chat start
endpoint is plain transport only, and the Java MCP reference no longer
truncates selectable options.

## Executive Summary

The current project is a functional Drug Formulary sub-agent, but it is not yet
an enterprise reusable AI agent framework. It has the right ingredients:
FastAPI, DSPy, Bedrock, MCP discovery, Java MCP tools, memory interfaces, RAG
interfaces, and tracing. The main architectural issue is
that these pieces are still arranged around one drug formulary implementation.

The target architecture should separate:

- **Agent framework**: reusable turn lifecycle, DSPy runtime, MCP capability
  registry/executor, LLM providers, memory, retrieval, observability, policy,
  config, and evaluation.
- **Domain implementation**: formulary DSPy signatures, domain result models,
  MCP tool catalog metadata, safety boundaries, and evaluation examples.
- **Application shell**: FastAPI routes, auth/session integration, deployment,
  and parent-orchestrator contract.

The end state should allow another team to build a new enterprise agent by
adding only:

1. DSPy Signatures/Modules
2. MCP Tools and capability metadata
3. Domain models and evaluation examples

No framework code should change for new domains.

## Current Architecture Facts

### Runtime Flow

```mermaid
sequenceDiagram
    participant User
    participant API as FastAPI Router
    participant Orchestrator as AgentOrchestrator
    participant Memory as MemoryStore
    participant RAG as KnowledgeRetriever
    participant DSPy as DSPyAgenticWorkflow
    participant Registry as ToolRegistry
    participant MCP as Java MCP Server
    participant Bedrock as AWS Bedrock

    User->>API: POST chat message + session_context
    API->>API: restore in-memory session
    API->>Orchestrator: AgentTurnRequest
    Orchestrator->>Memory: load session memory
    Orchestrator->>RAG: retrieve context
    Orchestrator->>DSPy: invoke(initial_state)
    DSPy->>Bedrock: intent classification
    DSPy->>Bedrock: tool planning
    DSPy->>Registry: invoke_many(tool calls)
    Registry->>MCP: /tools/call
    MCP-->>Registry: MCP envelope
    Registry-->>DSPy: tool result envelopes
    DSPy->>Bedrock: response generation
    DSPy-->>Orchestrator: final_state
    Orchestrator->>Memory: append assistant response
    API->>API: persist session dict
    API-->>User: reply, options, context, tool summary
```

### Current Module Map

| Area | Current Files | Assessment |
|---|---|---|
| API shell | `app/main.py`, `service.py`, `app/routers/*` | Functional, but duplicate chat routes and in-memory session logic live in routers. |
| Agent orchestration | `app/agent/orchestrator.py`, `app/agent/agentic_workflow.py`, `app/framework/*`, `app/domains/formulary/*` | Framework contracts/session helpers now live under `app/framework`; formulary-specific context/result behavior lives under `app/domains/formulary`. |
| DSPy | `app/dspy_programs/signatures.py`, `modules.py` | Runtime signatures and modules are centralized; curated eval examples remain future work. |
| Bedrock/LLM | baseline: `app/bedrock_client.py`, `app/dspy_bedrock.py`, `app/llm/*`; current: `app/llm/bedrock.py` | Baseline had duplicated abstraction layers; current code consolidates Bedrock invocation, DSPy configuration, model failover, and provider usage capture. Streaming and full provider-agnostic DSPy contracts remain future work. |
| MCP | `app/mcp_client.py`, `app/tools/registry.py` | Correct boundary, but sync HTTP, local schema overrides, and registry/tool execution responsibilities are mixed. |
| Memory | `app/memory/store.py` | Good interface, in-memory only, no retention/redaction policy. |
| Knowledge/RAG | `app/knowledge/retrieval.py` | Placeholder only. |
| Observability | `app/observability/tracing.py` | Lightweight trace events only; not OpenTelemetry/LangSmith complete. |
| Java MCP reference | `java_mcp_reference/*` | Useful MCP/tool-contract reference; legacy deterministic Java chat controller files have been removed. |
| Tests | `tests/*` | Good regression mechanics, but no live DSPy evals, MCP contract tests, load tests, or security tests. |

## Key Findings

### 1. Framework And Domain Are Coupled

`app/agent/agentic_workflow.py` contains generic agent loop concerns and
formulary-specific concerns in one file:

- generic: context assembly, planning loop, tool execution, result compaction,
  placeholder resolution, response generation
- domain: `drugId`, `planCode`, `pharmacyNpi`, `coverageDisplay`,
  `lastCoverageDisplay`, `genericEquivalent`, `brandEquivalent`
- UI: `responseOptions`, `ui_state`, `SELECTION_REQUIRED`, option history

Impact:

- new agents would inherit formulary concepts
- changes for one domain can break the framework
- tests must patch private workflow helpers

Recommendation:

- create a small reusable `AgentRuntime`
- move formulary field extraction/context merge behavior into a domain adapter
- make UI option behavior part of a generic selection protocol

### 2. Tool Capability Metadata Is Duplicated

Tool descriptions, schemas, examples, output schemas, and hints exist in both:

- Java MCP `/tools/list`
- Python `app/tools/registry.py` overrides

Impact:

- LLM sees a Python-modified contract that can diverge from Java reality
- each new tool requires Python changes
- “no code changes for new tools” is not currently true

Recommendation:

- MCP server owns the canonical schema
- Python may load optional domain overlays from configuration files
- overlay files should be data, not Python code

### 3. DSPy Is Present But Not Yet Fully DSPy-First

Production path uses intent, tool planning, and response generation. Other
defined modules are not fully composed into the runtime:

- entity extraction
- clarification planning
- coverage reasoning
- clinical boundary
- follow-up generation
- evaluators/optimizers

Impact:

- declarative DSPy design exists on paper but not fully in runtime
- response quality depends heavily on one generic tool planner and response
  synthesizer
- no compiled DSPy artifacts or quality metrics

Recommendation:

- define a domain `DSPyProgramPack`
- use a generic runtime that can run configured DSPy stages
- add DSPy evaluations before optimizer compilation

### 4. LLM Provider Layer Is Fragmented

At baseline there were overlapping layers:

- `app/bedrock_client.py`: boto3 Converse client
- `app/llm/*`: provider abstraction
- `app/dspy_bedrock.py`: DSPy adapter that calls `get_llm_provider("bedrock")`

Impact:

- failover config was present but not implemented
- no streaming path
- token metrics were estimated only, not provider sourced
- health check is separate from provider lifecycle

First cleanup completed:

- consolidated the boto3 Converse client, Bedrock provider, DSPy LM adapter,
  DSPy configuration, and Bedrock health check into `app/llm/bedrock.py`
- implemented configured Bedrock model failover
- captured provider token usage when Bedrock returns usage metrics
- removed `app/bedrock_client.py`
- removed `app/dspy_bedrock.py`
- updated imports and tests to use the single LLM boundary

Recommendation:

- consolidate provider interface
- make DSPy LM adapter use the same provider
- implement model selection, failover, retries, metrics, and streaming at this
  layer only

### 5. Tool Integration Is Direct

Current tool integration is direct through `MCPClient` and `ToolRegistry`.
There is no separate agent framework wrapping the tool calls.

Decision:

- DSPy remains planner/orchestrator
- do not introduce another orchestration framework unless there is a measurable need for graph-native
  state, checkpointing, or human-in-loop workflows

### 6. Session State Is Not Production-Grade

There are two state concepts:

- router `_sessions` and `_history`
- orchestrator `MemoryStore`

Impact:

- in-memory state is lost on restart
- parent app session context is trusted blindly
- no concurrency control, retention, or PHI redaction

Recommendation:

- one `SessionStore` interface
- durable implementation via Redis/DynamoDB
- signed or server-owned session context for production
- redaction before logs/traces

### 7. RAG Layer Is Placeholder Only

The architecture claims RAG, but production retrieval is a no-op.

Recommendation:

- add document ingestion abstractions
- add retriever, reranker, compressor, and citation generator
- keep RAG facts labeled separately from MCP real-time facts
- retrieve before tool planning when query asks policy/formulary rules

### 8. Observability Is Not Enterprise-Ready

Current tracing is useful but local:

- no OpenTelemetry spans
- no metrics export
- no LangSmith trace capture
- no DSPy program-level trace
- no request correlation propagated to Bedrock and MCP consistently

Recommendation:

- use a `TraceContext` propagated through all framework services
- expose structured logs, metrics, and optional OTEL/LangSmith exporters
- capture per-stage latency, token counts, model ID, tool latency, retries,
  errors, and cost

### 9. Deterministic Intent Workflows Still Exist In Tests And Java Reference

The Python production path is no longer a classic workflow, but:

- tests encode keyword-driven fake planners
- legacy Java chat controller state-machine files have been removed from the reference folder

Recommendation:

- keep Java controller only as historical reference, not architecture
- add DSPy evals with expected tool plans rather than keyword fakes
- use deterministic code only for schema validation, policy enforcement,
  authorization, and safety validation

### 10. City/ZIP Handling Belongs In Reasoning Or MCP, Not Python Workflow

The agent should not always ask for ZIP. If the user says “Pelham”, the system
should resolve a likely ZIP when confidence is high, or ask the user to choose
when multiple ZIPs are plausible.

Correct enterprise options:

1. **Preferred**: Ask the user for a 5-digit ZIP when no trusted ZIP is
   available.
2. **Future option**: Add a real geocoding-backed MCP capability that returns
   `{candidates:[{city,state,zip,confidence}], ambiguous:boolean}`.
3. **Avoid**: Echo-only helper tools that ask the agent to invent a ZIP, and
   Python keyword rules such as `if "pelham" in query`.

This keeps geography behavior dynamic and testable without hardcoded workflow
logic.

## Target Architecture

```mermaid
flowchart TD
    Parent["Parent Chat Orchestrator"] --> API["Agent API Contract"]
    TestUI["Testing UI"] --> API

    API --> Runtime["Reusable Agent Runtime"]
    Runtime --> Session["Session Store"]
    Runtime --> Memory["Memory Service"]
    Runtime --> Retrieval["Knowledge Service"]
    Runtime --> Policy["Policy Service"]
    Runtime --> DSPyPack["Domain DSPy Program Pack"]
    Runtime --> ToolExec["MCP Tool Executor"]
    Runtime --> Response["Response Envelope Builder"]

    DSPyPack --> LLM["LLM Provider Interface"]
    LLM --> Bedrock["AWS Bedrock Models"]
    LLM --> FutureLLM["Future Providers"]

    ToolExec --> Registry["MCP Capability Registry"]
    Registry --> MCP1["Drug Formulary MCP Server"]
    Registry --> MCP2["Future MCP Servers"]
    MCP1 --> APIs["Prime Drug / Coverage / Pricing / Pharmacy APIs"]

    Runtime --> Obs["Observability Service"]
    LLM --> Obs
    ToolExec --> Obs
    Session --> Obs
```

## Target Component Model

### Reusable Framework Components

| Component | Responsibility |
|---|---|
| `AgentRuntime` | Executes one agent turn using configured DSPy programs and tool executor. |
| `AgentDefinition` | Declarative domain registration: name, DSPy pack, policies, tool catalog, context adapter. |
| `DSPyProgramPack` | Holds typed DSPy programs for intent, context, planning, response, and optional evaluators. |
| `CapabilityRegistry` | Discovers MCP tools and exposes sanitized capability metadata. |
| `ToolExecutor` | Validates, authorizes, traces, retries, times out, and executes MCP tool calls. |
| `LLMProvider` | Model-agnostic invocation, streaming, failover, metrics, and token/cost tracking. |
| `MemoryService` | Conversation, semantic, and long-term memory with privacy policy. |
| `KnowledgeService` | Query rewrite, retrieval, rerank, compression, citation generation. |
| `PolicyService` | Prompt-injection checks, tool authorization, PHI/PII rules, output validation. |
| `ObservabilityService` | OTEL-ready traces, metrics, structured logs, LangSmith hooks. |

### Drug Formulary Domain Components

| Component | Responsibility |
|---|---|
| Formulary signatures | Intent, tool planning, coverage analysis, alternatives, plan comparison. |
| Formulary models | Drug, plan, pharmacy, coverage, pricing, restrictions, alternatives. |
| MCP tool metadata | Tool descriptions, schemas, examples, display hints, auth scopes. |
| Domain context adapter | Merge drug/plan/pharmacy fields into session context. |
| Evaluation suite | Curated U65/O65 scenarios and scoring metrics. |

## Recommended Folder Structure

This structure improves separation while keeping file count modest:

```text
app/
  main.py
  config.py
  api.py                  # FastAPI routers and schemas for this small app
  framework/
    runtime.py            # reusable AgentRuntime and turn lifecycle
    dspy.py               # DSPy base contracts, compiler/evaluator hooks
    mcp.py                # MCP client, registry, executor
    llm.py                # provider contract + Bedrock provider + DSPy LM
    memory.py             # memory/session interfaces and in-memory impls
    knowledge.py          # retrieval interfaces and no-op/vector impls
    observability.py      # trace, metrics, logging, LangSmith/OTEL hooks
    policy.py             # input/output/tool policy interfaces
  domains/
    formulary.py          # formulary signatures, models, adapters
    formulary_tools.yaml  # optional MCP metadata overlays, no Python branching
docs/
  enterprise-agent-framework-review.md
  adr/
tests/
  framework/
  domains/formulary/
```

Files to merge/remove over time:

| Current | Target |
|---|---|
| baseline `app/bedrock_client.py`, `app/llm/*`, `app/dspy_bedrock.py` | current `app/llm/bedrock.py`; future `app/framework/llm.py` if the reusable framework package is introduced |
| `app/mcp_client.py`, `app/tools/registry.py` | `app/framework/mcp.py` plus optional domain YAML overlay |
| `app/memory/store.py` | `app/framework/memory.py` |
| `app/knowledge/retrieval.py` | `app/framework/knowledge.py` |
| `app/observability/tracing.py` | `app/framework/observability.py` |
| `app/agent/agentic_workflow.py` | `app/framework/runtime.py` + `app/domains/formulary.py` |
| `app/routers/*`, `app/schemas.py` | `app/api.py` if the app remains small |
| `chat_ui/index.html` | keep only as testing UI or move under `examples/` |

Tradeoff:

- Fewer files reduce navigation overhead.
- Very large single files reduce maintainability.
- The recommended grouping keeps framework concepts cohesive without turning
  every class into a separate file.

## DSPy-First Design

### Required DSPy Programs

```mermaid
flowchart TD
    User["User Message"] --> Context["ContextBuilder"]
    Context --> Intent["IntentClassifier"]
    Intent --> Planner["ToolPlanner"]
    Context --> Planner
    Planner --> Policy["Policy Validation"]
    Policy --> ToolExec["MCP Tool Execution"]
    ToolExec --> NeedMore{"More tools needed?"}
    NeedMore -->|yes| Planner
    NeedMore -->|no| Response["ResponseGenerator"]
    Response --> FollowUp["FollowUpGenerator"]
    FollowUp --> Final["Final Agent Response"]
```

Use DSPy for:

- intent understanding
- entity and parameter extraction
- tool selection and sequencing
- clarification planning
- response synthesis
- follow-up generation
- evaluation and optimization

Do not use DSPy for:

- authentication
- authorization
- schema validation
- transport retries
- PHI redaction
- rate limiting
- audit logging

Those must remain deterministic platform controls.

### DSPy Components And Justification

| DSPy Component | Use | Why |
|---|---|---|
| `Signature` | Define typed inputs/outputs for every reasoning step | Replaces hand-written prompts with declarative contracts. |
| `Predict` | Fast production default for classification/planning/response | Lowest latency while still using DSPy abstractions. |
| `ChainOfThought` | Enable via config for complex reasoning or eval runs | Useful when tool selection quality is weak or ambiguous. |
| `ReAct` | Candidate for tool planning if DSPy version/tool API supports it cleanly | Natural fit for iterative tool reasoning, but only if it reduces custom loop code. |
| `ProgramOfThought` | Plan/cost comparison calculations | Helps structured arithmetic/logic, not needed for every turn. |
| `MultiChainComparison` | Ambiguous drug/plan/location ranking | Useful for comparing candidates before asking user. |
| Optimizers | Offline compile against curated examples | Converts prompt behavior into measured artifacts. |
| Assertions | Validate structured outputs during eval/CI | Useful for tool-plan JSON quality, not runtime-only guardrails. |

## MCP Strategy

MCP should be the domain integration boundary.

### Capability Contract

Every MCP tool should expose:

- name
- version
- description
- input schema
- output schema
- examples
- planning hints
- display hints
- auth scope
- timeout policy
- retry policy
- cacheability
- sensitivity classification
- health status

### Tool Execution Flow

```mermaid
sequenceDiagram
    participant DSPy as DSPy ToolPlanner
    participant Policy as ToolPolicy
    participant Exec as ToolExecutor
    participant Registry as CapabilityRegistry
    participant MCP as MCP Server

    DSPy->>Policy: proposed tool calls
    Policy->>Policy: validate schema, auth, sensitivity, injection risk
    Policy->>Exec: approved calls
    Exec->>Registry: get capability metadata
    Exec->>MCP: invoke tools with correlation ID
    MCP-->>Exec: normalized result
    Exec->>Exec: validate output schema, redact logs
    Exec-->>DSPy: result envelopes
```

### Location Handling Recommendation

The current MCP contract does not include a location resolver. If city/state
lookup becomes required, add a real geocoding-backed MCP capability rather than
an echo-only confirmation helper:

```json
{
  "name": "resolve_zip_code",
  "arguments": {
    "locationText": "Pelham",
    "state": "AL",
    "country": "US"
  },
  "result": {
    "candidates": [
      {"city": "Pelham", "state": "AL", "zipCode": "35124", "confidence": 0.93}
    ],
    "ambiguous": false
  }
}
```

Then DSPy can:

- call `resolve_zip_code`
- if one high-confidence candidate, call `find_pharmacy`
- if many candidates, ask user to choose

This avoids Python keyword workflows and prevents ungrounded geography.

## Bedrock And LLM Strategy

The framework should expose one provider interface:

```python
class LLMProvider(Protocol):
    def invoke(self, request: LLMRequest, trace: TraceContext) -> LLMResponse: ...
    async def stream(self, request: LLMRequest, trace: TraceContext) -> AsyncIterator[str]: ...
```

Bedrock provider requirements:

- model registry by logical role, not model string in business code
- Claude/Nova/Titan support through config
- failover model list
- retry policy
- timeout policy
- streaming support
- real token usage when provider returns it
- estimated cost by model pricing config
- latency/error metrics

## Security Model

| Risk | Current State | Target |
|---|---|---|
| Prompt injection | implicit | explicit input and retrieved-context screening |
| Tool injection | schema validation only | allowlist, auth scope, argument provenance, output validation |
| PHI/PII logs | raw args may be logged | redaction policy for logs/traces |
| Secrets | `.gitignore` present | CI secret scanning and IAM role guidance |
| Direct tool endpoint | enabled by default outside production | admin-only, authenticated, audited |
| Session tampering | client echoes session context | server-owned session or signed context |
| Model leakage | no output validator | response policy checks and citation requirements |

## Observability Strategy

Every turn should produce:

- request ID / trace ID
- session ID
- user ID or anonymous subject ID
- selected model ID
- DSPy program calls
- prompt/input token estimates and provider token usage when available
- tool calls, arguments after redaction, status, retries, latency
- response latency
- error classification
- cost estimate

Target integrations:

- OpenTelemetry traces and metrics
- LangSmith for DSPy/LLM traces when enabled
- structured JSON logs
- `/health`, `/ready`, `/metrics`

## Performance Strategy

### Current Bottlenecks

- multiple serial Bedrock calls per turn
- synchronous `requests` MCP calls
- repeated capability metadata injection
- no compiled DSPy artifacts
- no model routing by task complexity
- no real token/cost telemetry

### Target Optimizations

| Optimization | Expected Impact |
|---|---|
| Cache capability metadata | 50-150 ms saved per turn after startup |
| Keep context builder local by default | one fewer Bedrock call, often 500-2500 ms saved |
| Async MCP execution with bounded concurrency | 30-60% faster multi-tool turns |
| Batch independent drug searches when MCP supports it | 20-50% faster multi-drug queries |
| Smaller tool metadata payload | 10-30% token reduction |
| Offline-compiled DSPy programs | better accuracy with fewer prompt tokens |
| Small model for extraction/planning, strong model for final answer | 20-40% cost reduction depending on traffic |

## Testing Strategy

| Test Type | Purpose |
|---|---|
| Unit tests | schema validation, context merging, response envelope, provider errors |
| Integration tests | FastAPI routes, MCP envelope parsing, tool execution errors |
| Contract tests | MCP `/tools/list` schemas and `/tools/call` response shapes |
| DSPy evals | expected tool plans, clarifications, and grounded answers |
| Regression tests | known U65/O65 conversations and screenshots |
| Security tests | prompt injection, tool injection, PHI redaction |
| Load tests | concurrent chat turns, MCP latency, Bedrock throttling |
| Performance benchmarks | per-stage latency and token budget tracking |

## Architecture Decision Records

### ADR-001: DSPy Owns Reasoning

Decision:

- DSPy is the reasoning/orchestration layer.

Alternatives:

- LangGraph state machine
- custom deterministic workflow
- third-party agent executors

Why:

- DSPy signatures and evals provide declarative behavior and measurable
  improvement paths.
- The user explicitly wants no deterministic routing/workflow logic.

Tradeoff:

- Requires DSPy evals and careful tool metadata.

### ADR-002: MCP Is The Enterprise Integration Boundary

Decision:

- The agent never calls backend REST APIs directly.

Alternatives:

- Python clients for each backend API
- LLM-generated REST calls

Why:

- MCP hides backend changes, centralizes schemas, and creates reusable
  enterprise capability contracts.

Tradeoff:

- MCP server quality becomes critical.

### ADR-003: MCP Registry Is Tool Interop, Not Orchestration

Decision:

- Keep tool interop at the MCP registry boundary unless a clear integration
  need emerges for another framework.

Why:

- Avoid overlapping orchestration responsibilities with DSPy.

### ADR-004: Domain Metadata Is Data, Not Python Branching

Decision:

- Tool hints, display hints, auth scopes, examples, and output schemas should
  come from MCP or domain config files.

Why:

- New tools should not require Python framework changes.

### ADR-005: Location Resolution Requires Authoritative Data

Decision:

- The current MCP contract asks for a user-confirmed 5-digit ZIP before
  `find_pharmacy`.
- If city/location to ZIP resolution is added later, it should use an
  authoritative data source, not Python keyword matching or an agent-supplied
  best guess.

Why:

- Supports high-confidence inference and ambiguity handling without hardcoded
  workflows.

### ADR-006: Deterministic Code Is Allowed For Platform Safety

Decision:

- Schema validation, auth, redaction, rate limits, audit logs, and output
  validation remain deterministic.

Why:

- These are compliance/platform controls, not reasoning.

### ADR-007: Compile DSPy Offline

Decision:

- DSPy optimizers run offline/CI against curated examples and produce versioned
  artifacts.

Why:

- Runtime optimization is expensive and unpredictable.

### ADR-008: One Reusable Runtime, Many Domain Packs

Decision:

- The framework runtime is domain-neutral; formulary is one domain pack.

Why:

- Enables organization-wide reuse.

## Migration Plan

### Phase 0: Preserve Baseline

- Keep current endpoints working.
- Keep all 27 baseline tests green.
- Add architecture documentation and ADRs.

### Phase 1: Consolidate Framework Boundaries

- Introduce reusable runtime interfaces.
- Move formulary-specific context merge keys out of the generic workflow.
- Define `AgentDefinition` and `DomainAdapter`.
- Keep endpoint contracts unchanged.

### Phase 2: Consolidate LLM Layer

- Merge Bedrock client/provider/DSPy adapter into one provider module.
- Implement failover and model-role config.
- Add token/cost/latency metrics.

### Phase 3: Consolidate MCP Layer

- Merge MCP client/registry/executor concepts behind one capability service.
- Move formulary tool overlays to MCP or YAML.
- Add output validation and auth hooks.

### Phase 4: Upgrade DSPy Runtime

- Create a `DSPyProgramPack` for formulary.
- Add optional entity extraction, clarification, coverage reasoning, and
  follow-up generation stages.
- Add DSPy evals and optimizer artifacts.

### Phase 5: Production Services

- Add durable session/memory store.
- Add real RAG implementation.
- Add OTEL/LangSmith exporters.
- Add CI contract/security/load tests.

## Expected Outcomes

| Metric | Expected Change |
|---|---|
| Maintainability | 40-60% improvement from separating framework/domain concerns |
| File count | 20-35% reduction after consolidation |
| Token usage | 10-30% reduction from compact metadata and compiled DSPy programs |
| Latency | 20-50% reduction for multi-tool turns with async/batching/caching |
| New-agent effort | from weeks to days once framework/domain pack boundary exists |
| Test reliability | higher after DSPy evals and MCP contract tests |

## Immediate Recommendation

Do not start by rewriting every file. Start with a narrow architecture-preserving
slice:

1. Add the framework/domain boundary types.
2. Move only the most obvious formulary-specific context logic out of the
   generic workflow.
3. Keep all endpoints and tests unchanged.
4. Add DSPy eval scaffolding.
5. Then consolidate LLM and MCP layers once boundaries are explicit.
