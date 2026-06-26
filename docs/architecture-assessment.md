# Prime Drug Agent Architecture Assessment

Date: 2026-06-17

## Executive Summary

The current application is a FastAPI formulary chat sub-agent that uses AWS Bedrock through DSPy and dynamically discovers MCP tools from the Java `prime-drug-rest-api` server. The previous heavyweight Python workflow has been removed from the API path. The app now routes chat turns through `AgentOrchestrator`, which delegates reasoning, tool planning, and response synthesis to a DSPy-owned agentic loop.

The safest migration path is incremental: keep the working formulary flow intact, then add platform boundaries around it. The first production-grade boundary should be a central agent orchestrator that owns session state, tracing, memory access, DSPy reasoning, MCP execution, and response shaping. UI and API layers should call that orchestrator only. Tool calls should go through a capability registry, and direct tool invocation endpoints should be gated or removed from public surfaces.

This app is intended to operate as a sub-agent under a larger orchestrator chatbot. The recommended sub-agent contract is a small, stable API that accepts a user message plus a session/context envelope and returns a structured agent turn with answer, citations, tool trace, memory updates, and next-action hints.

## Current Architecture

### Runtime Entry Points

- `app/main.py` is the canonical FastAPI application factory.
- `service.py` is the FastAPI CLI entrypoint; start locally with `fastapi dev service.py`.
- `app/routers/chat.py` defines the UI chat router with its in-memory `_sessions` and `_history`.
- `app/routers/health.py` defines a health router.
- Tests import `app.main.create_app`.

### Current Request Flow

```mermaid
flowchart TD
    UI["chat_ui/index.html"] --> API["FastAPI chat endpoint"]
    API --> Session["In-memory session dict"]
    Session --> Agent["AgentOrchestrator"]
    Agent --> Memory["Memory store"]
    Agent --> RAG["Knowledge retriever"]
    Agent --> Trace["Trace context"]
    Agent --> DSPyIntent["DSPy IntentParser"]
    Agent --> DSPyContext["DSPy ContextBuilder"]
    Agent --> DSPyPlanner["DSPy ToolPlanner"]
    DSPyPlanner --> DSPyExecPlan["DSPy ToolExecutionPlanner"]
    DSPyExecPlan --> Exec{"MCP calls?"}
    Exec -->|yes| Registry["ToolRegistry"]
    Registry --> MCPClient["MCPClient"]
    MCPClient --> MCP["Java MCP server /tools/call"]
    Registry --> DSPyPlanner
    Exec -->|no| DSPyAnswer["DSPy ResponseSynthesizer"]
    DSPyPlanner --> DSPyAnswer
    DSPyAnswer --> API
    API --> UI
```

### Current Layers

- UI: `chat_ui/index.html`, plain static JavaScript and CSS for local testing only.
- API/session: `app/main.py`, `service.py` compatibility shim, `app/routers/chat.py`,
  and reusable state helpers in `app/framework/session_state.py`.
- Orchestration: `app/agent/orchestrator.py` and `app/agent/agentic_workflow.py`.
- Framework: `app/framework/*` for reusable contracts, JSON helpers, MCP boundary,
  and session-state translation.
- Formulary domain: `app/domains/formulary/policy.py` for drug/plan/pharmacy
  context updates, option history, and result compaction.
- DSPy: `app/dspy_programs/signatures.py`, `app/dspy_programs/modules.py`, and `app/dspy_programs/optimizers.py`.
- Bedrock: `app/llm/bedrock.py` and the provider factory under `app/llm/`.
- MCP tools: `app/mcp_client.py` and `app/tools/registry.py`.
- Tests: `tests/test_api.py`, `tests/test_full_conversation_simulation.py`, and `tests/test_formulary_chat_scenarios.py`.

## Existing Flow Details

1. The chat UI or parent orchestrator may create a plain session with
   `GET /prime-drug-rest-api/druglookup/chat/start`.
2. The user sends `{message, session_context}` to `POST /prime-drug-rest-api/druglookup/chat`.
3. The API restores or creates an in-memory session keyed by `X-Session-Id`.
4. The API builds a compact state envelope and calls `AgentOrchestrator.handle_turn()`.
5. The orchestrator loads memory, retrieves knowledge context, and invokes `DSPyAgenticWorkflow`.
6. DSPy classifies intent, builds context, selects MCP capabilities from enriched tool metadata, and prepares executable tool calls.
7. `ToolRegistry.invoke_many()` executes approved MCP calls and returns result envelopes.
8. DSPy receives prior tool results for additional planning rounds, then `ResponseSynthesizer` generates the final grounded answer and response metadata.
9. The API persists the updated session context and returns reply, options, state, context, tool summaries, and errors.

## Strengths

- MCP tools are discovered dynamically from `/tools/list`.
- MCP HTTP calls include correlation IDs, retry behavior, timeout handling, Kong header support, and envelope unwrapping.
- Bedrock access is centralized enough that DSPy traffic goes through one adapter.
- DSPy programs cover intent classification, context building, tool planning, execution planning, and response synthesis.
- The plan-type gate isolates some critical U65/O65 rules.
- The UI already supports multi-step state, pharmacy selection, drug selection tables, and session echoing.

## Weaknesses And Risks

### 1. Hardcoded Prompts

- DSPy signatures are now compact and centralized under `app/dspy_programs/signatures.py`.
- Prompt-like behavior should continue moving into MCP capability metadata, optimizer examples, retrieval context, and structured result contracts instead of Python branching.

### 2. Hardcoded Tool Routing Logic

- Java MCP tool descriptions should remain capability-first so the DSPy planner can choose tools dynamically from discovered metadata.

### 3. Hardcoded Workflows

- The heavyweight Python workflow has been removed.
- Remaining deterministic logic should stay limited to transport validation, tool-name validation, and security policy enforcement.
- Future work should evaluate DSPy planning quality against production traces and curated optimizer examples.

### 4. Duplicate Business Logic

- `service.py` has been reduced to a compatibility shim.
- Architecture docs must stay synchronized as the legacy workflow is reduced.
- Some legacy DSPy compatibility modules still duplicate behavior now owned by `app/dspy_programs/`.

### 5. Tight Coupling

- UI option shapes are produced as DSPy response metadata from tool outputs.
- Tool execution goes through the capability registry boundary.
- The router no longer imports graph workflow internals.
- Session memory, UI step state, domain state, and agent state are a shared mutable dict rather than explicit models.

### 6. Poor Prompt Management

- No prompt registry or compiled DSPy program versioning.
- No evaluation set or optimizer artifacts.
- No separation between stable domain rules, safety policies, and model-facing instructions.

### 7. Direct Tool Invocation

- Public `/tools/call` invokes MCP tools directly through `ToolRegistry`.
- Tool execution is centralized in `ToolRegistry`.
- Inline calls inside normalization bypass any centralized planning, tracing, authorization, or policy enforcement.

### 8. Missing Orchestration Layer

- `AgentOrchestrator` now provides the sub-agent turn boundary.
- The structured `/chat` endpoint can be used by a parent orchestrator chatbot.

### 9. Missing Memory/Context Management

- Conversation memory is in process only and lost on restart.
- There is no semantic memory, user preference memory, long-term memory, or retrieval interface.
- No memory access policy exists for PHI/PII handling or retention.

### 10. Error Handling Gaps

- Some exceptions collapse to generic user messages while logs retain detail.
- Tool errors are string lists, not typed events.
- Inline tool failures can partially mutate state.
- Health and startup can fail if MCP discovery fails, with no degraded mode strategy.

### 11. Observability Gaps

- Logs exist, but there is no request-wide trace object.
- No LangSmith integration.
- No DSPy execution trace capture.
- No Bedrock token/cost accounting.
- No per-tool latency histogram or health snapshot exposed to orchestration.

### 12. Performance Bottlenecks

- Several flows call LLM modules serially.
- Multi-drug processing is serial and can call tools repeatedly.
- Inline tool calls inside normalization prevent centralized parallelization.
- Prompt size is large because tool and workflow instructions are repeatedly included in signatures.
- DSPy programs are not compiled or optimized.

### 13. Security Gaps

- `.env`, `bedrock.pem`, bytecode caches, and IDE files are tracked.
- AWS access keys are accepted from environment variables; IAM role-based credentials should be preferred in production.
- Direct tool invocation endpoint is exposed.
- Tool authorization is not implemented per tool/caller/session.
- Prompt injection protection is implicit, not a dedicated layer.
- Session state can be echoed by the browser and trusted on restore.

## Target Architecture

```mermaid
flowchart TD
    Parent["Parent Orchestrator Chatbot"] --> SubAgentAPI["Formulary Sub-Agent API"]
    UI["Chat UI"] --> APILayer["API Layer"]
    APILayer --> Session["Session Manager"]
    SubAgentAPI --> Session
    Session --> Agent["Agent Orchestrator"]

    Agent --> Memory["Memory Layer"]
    Agent --> Reasoning["DSPy Reasoning Programs"]
    Agent --> RAG["Knowledge/RAG Layer"]
    Agent --> Planner["DSPy Tool Planner"]

    RAG --> Vector["Vector Search"]
    RAG --> Docs["Formulary, Plan, Policy Documents"]
    Planner --> ToolPolicy["Tool Policy and Authorization"]
    ToolPolicy --> Registry["MCP Capability Registry"]
    Registry --> MCPClient["MCP Transport Client"]
    MCPClient --> MCPServer["MCP Tool Servers"]

    Reasoning --> LLM["LLM Factory"]
    Planner --> LLM
    LLM --> Bedrock["AWS Bedrock"]

    Agent --> Response["DSPy Response Optimizer"]
    Response --> Observability["Tracing and Metrics"]
    Registry --> Observability
    LLM --> Observability
    Memory --> Observability
    APILayer --> Observability
```

## Target Layer Responsibilities

### Layer 1 - User Interface And API

- Own HTTP/websocket transport, auth, request validation, and response serialization.
- Never call MCP tools directly.
- Never know internal workflow node names.
- Call `AgentOrchestrator.handle_turn()`.

### Layer 2 - Agent Orchestrator

- Own the full turn lifecycle: validate input, load memory, build context, call DSPy programs, plan tool usage, execute tools, update memory, generate final response.
- Expose a sub-agent interface for parent chatbot integration.
- Enforce domain and safety policies before tool execution.

### Layer 3 - DSPy Reasoning Layer

Create DSPy signatures/modules for:

- Intent Classification
- Context Building
- Drug Formulary Search
- Eligibility Verification
- Coverage Analysis
- Drug Alternative Recommendations
- Plan Comparison
- Clinical Question Boundary Detection
- Tool Selection
- Response Generation
- Follow-up Question Generation

Recommended DSPy modules:

- `ChainOfThought` for intent, response, extraction, and coverage explanation.
- `ReAct` or tool-calling program for tool planning after registry metadata is injected.
- `ProgramOfThought` for structured plan comparison and cost calculations.
- `MultiChainComparison` for ambiguous plan/drug match ranking.
- Optimizers such as BootstrapFewShot or MIPRO-style optimization against curated formulary examples.

### Layer 4 - MCP Tool Layer

- Represent every MCP tool as a capability with name, description, schema, health, auth scope, timeout, and retry policy.
- Tool discovery should refresh dynamically and tolerate partial MCP outages.
- Tool execution should go through one invocation service with tracing, retries, timeout, and authorization.
- Future MCP tools should require no graph changes.

### Layer 5 - Bedrock LLM Layer

- Provide a provider/factory abstraction for Claude, Nova, Titan, and future Bedrock models.
- Hide model-specific request/response details behind a stable protocol.
- Track latency, token usage, estimated cost, retries, errors, and model ID per call.
- Support streaming and failover policies.

### Layer 6 - Knowledge Layer

- Add retrieval before tool invocation where possible.
- Support query rewriting, context compression, re-ranking, citations, and source policy.
- Store formulary documents, plan documents, medical policies, and coverage rules as retrievable corpora.
- Keep RAG facts separate from MCP real-time results and label them clearly in responses.

### Layer 7 - Memory Layer

- Conversation memory: current session and previous messages.
- Semantic memory: preferences, frequently asked drugs, common plans.
- Long-term memory: historical interactions subject to retention and privacy policy.
- Memory access should be available to DSPy modules through a context builder, not direct router logic.

## Recommended Enterprise Folder Structure

```text
prime-drug-agent/
  app/
    main.py
    config.py
    api/
      routers/
      dependencies.py
      schemas.py
    agent/
      orchestrator.py
      subagent_contract.py
      policies.py
      state.py
    dspy_programs/
      signatures.py
      modules.py
      optimizers.py
      evaluators.py
      compiled/
    llm/
      base.py
      bedrock.py
      factory.py
      metrics.py
    tools/
      registry.py
      executor.py
      policy.py
      mcp_transport.py
    knowledge/
      loaders.py
      retrievers.py
      rerankers.py
      citations.py
    memory/
      store.py
      policies.py
      serializers.py
    observability/
      tracing.py
      metrics.py
      logging.py
    domain/
      formulary.py
      plan.py
      coverage.py
      pharmacy.py
  docs/
    architecture-assessment.md
  tests/
```

## Refactoring Plan

### Phase 1 - Stabilize Boundaries

1. `app/main.py` provides the FastAPI app factory and lifespan startup.
2. `AgentOrchestrator` is the sub-agent turn boundary.
3. Routers call the orchestrator and no longer import graph workflow internals.
4. `DSPyAgenticWorkflow` owns intent, context, tool planning, execution planning, and response generation.
5. Continue hardening typed turn input/output models for sub-agent integration.

### Phase 2 - Tool Capability Layer

1. Extend `ToolRegistry` with metadata, health checks, dynamic refresh, and a single `invoke()` method.
2. Keep tool execution centralized through `ToolRegistry.invoke()` / `invoke_many()`.
3. Add tool authorization hooks and deny public direct tool invocation by default.
4. Add parallel execution for independent multi-drug searches.

### Phase 3 - LLM And Observability

1. Add Bedrock provider/factory with model registry and failover configuration.
2. Track token usage, latency, cost, and errors for every Bedrock invocation.
3. Add request trace context propagated through API, DSPy, Bedrock, and MCP.
4. Add LangSmith tracing hooks when environment variables are configured.

### Phase 4 - DSPy Reasoning Upgrade

1. Keep DSPy signatures, modules, and optimizers centralized under `app/dspy_programs/`.
2. Keep tool planning driven by registry-provided MCP capability metadata.
3. Add curated scenario examples and compile optimized DSPy programs.
4. Use deterministic code only for transport validation, schema validation, security policy, and context merging.

### Phase 5 - Knowledge And Memory

1. Add retrieval interfaces and document ingestion.
2. Query rewrite and retrieve before tool planning.
3. Add citation generation for document-grounded answers.
4. Add durable session and memory stores.
5. Add privacy, retention, and redaction policies.

## DSPy Design

The DSPy layer should be organized as reusable programs:

- `IntentProgram`: classifies high-level user intent.
- `ContextBuilderProgram`: merges session, memory, RAG snippets, and current message.
- `ToolPlannerProgram`: selects MCP capabilities from registry metadata.
- `CoverageAnalysisProgram`: interprets coverage tool outputs.
- `AlternativeRecommendationProgram`: identifies covered alternatives without clinical recommendations.
- `PlanComparisonProgram`: compares plans using MCP and RAG facts.
- `ClinicalBoundaryProgram`: blocks medical advice requests.
- `ResponseProgram`: generates grounded final responses with citations.
- `FollowUpProgram`: proposes next best actions.

Tool selection strategy:

1. Build context from current turn, memory, and retrieval.
2. Inject current MCP capability metadata.
3. DSPy planner proposes tool calls with rationale and confidence.
4. Policy layer validates authorization, required fields, plan-type gates, and injection signals.
5. Tool executor invokes approved calls.
6. DSPy response optimizer composes a grounded answer from tool results and citations.

## MCP Tool Strategy

Registry requirements:

- `discover_tools(force=False)`: refresh metadata from MCP servers.
- `list_capabilities()`: return sanitized metadata for DSPy planning.
- `get_tool(name)`: retrieve a capability definition.
- `invoke(name, arguments, context)`: execute through one controlled path.
- `health_check()`: measure registry and tool-server health.
- `invoke_many(calls)`: execute independent calls in parallel with per-tool timeouts.

Tool metadata should include:

- Name
- Description
- Input schema
- Output schema where available
- Required auth scope
- Timeout
- Retry policy
- PII/PHI sensitivity
- Health status
- Last discovery time

## Production Readiness Report

### Scalability

- Replace in-process session dicts with Redis, DynamoDB, or another durable session store.
- Move long-running tool calls to async HTTP with bounded concurrency.
- Use cached tool metadata and background health refresh.
- Compile DSPy programs offline and load compiled artifacts at runtime.

### Reliability

- Add Bedrock failover across configured model profiles.
- Add degraded mode if MCP discovery fails.
- Use typed errors and retry policies per tool.
- Add circuit breakers for unhealthy MCP servers.

### Security

- Remove tracked `.env`, certificate bundles, caches, and IDE artifacts from source control.
- Prefer IAM roles or workload identity over static AWS keys.
- Gate or remove `/tools/call` from public deployments.
- Add input validation, prompt injection screening, and tool authorization.
- Redact PHI/PII in logs and traces.

### Maintainability

- Split workflow responsibilities by layer.
- Replace stringly typed state dicts with Pydantic or dataclass models at boundaries.
- Move UI option rendering data out of orchestration code.
- Use configuration-driven model/tool/retry policies.
- Keep deterministic domain rules as policy validators, not prompt-only behavior.

### Cost Optimization

- Reduce prompt size by injecting compact tool metadata instead of long static instructions.
- Cache stable DSPy outputs for repeated context, plan list, and tool metadata.
- Use cheaper Bedrock models for extraction/classification and stronger models for final reasoning.
- Track tokens and latency by program to identify expensive steps.

## Immediate Implementation Scope

The first code refactor should not rewrite the entire formulary flow. It should add a production platform spine around the current behavior:

- Add `app/main.py` app factory.
- Add `app/agent/orchestrator.py` as the central entry point.
- Add `app/llm` provider/factory abstractions while keeping the existing Bedrock implementation usable.
- Add `app/memory/store.py` with a clear interface and in-memory implementation.
- Add `app/observability/tracing.py` for request/tool/LLM trace events.
- Extend `ToolRegistry` with health and capability metadata methods.

This gives the parent orchestrator chatbot a stable sub-agent boundary while preserving the known working drug coverage flow.
