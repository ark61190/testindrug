# Prime Drug Formulary AI Agent

A **FastAPI + LangGraph + DSPy + AWS Bedrock** agent that answers drug
formulary and coverage questions for BCBS Alabama members.

It wraps the existing Java Spring Boot MCP server
(`prime-drug-rest-api`) and adds AI reasoning on top.

---

## Architecture
User Question (POST /chat)
│
▼
┌─────────────────────────────────────────────────────┐
│                  LangGraph Workflow                  │
│                                                     │
│  1. classify_intent   ← DSPy IntentClassifier       │
│  2. route_tools       ← DSPy ToolRouter             │
│  3. execute_tools     ← ToolRegistry → MCP Server   │
│  4. normalize_results ← session context merge       │
│  5. compose_answer    ← DSPy AnswerComposer          │
└─────────────────────────────────────────────────────┘
│
▼
Structured JSON Response

**All reasoning is in DSPy** (`app/dspy_modules.py`). No hardcoded
prompts exist in graph nodes.

**AWS Bedrock** is the only LLM backend — accessed exclusively via
`boto3` through `app/bedrock_client.py`.

---

## Project Structure
prime-drug-agent/
├── app/
│   ├── main.py              # FastAPI app factory + lifespan
│   ├── config.py            # Settings from .env
│   ├── schemas.py           # Pydantic v2 request/response models
│   ├── bedrock_client.py    # boto3 Bedrock wrapper
│   ├── dspy_bedrock.py      # DSPy LM adapter for Bedrock
│   ├── dspy_modules.py      # DSPy Signatures + Modules (no hardcoded prompts)
│   ├── tools/
│   │   ├── base.py          # Abstract BaseTool
│   │   ├── registry.py      # Singleton ToolRegistry
│   │   ├── start_session.py
│   │   ├── search_drugs.py
│   │   ├── get_plans.py
│   │   ├── find_pharmacy.py
│   │   └── check_drug_coverage.py
│   ├── graph/
│   │   ├── state.py         # AgentState TypedDict
│   │   └── workflow.py      # LangGraph graph definition
│   └── routers/
│       ├── health.py        # GET  /health
│       ├── tools_router.py  # GET  /tools/list, POST /tools/call
│       └── chat.py          # POST /chat
├── tests/
│   ├── test_tools.py
│   ├── test_graph.py
│   └── test_api.py
├── requirements.txt
├── .env.example
├── run.py
└── README.md


---

## Quickstart

### 1. Prerequisites

- Python 3.11+
- Java MCP server running (`prime-drug-rest-api` on port 8080)
- AWS credentials with Bedrock access

### 2. Install

```bash
cd prime-drug-agent
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env
# Edit .env with your AWS credentials and MCP server URL
```

### 4. Run

```bash
python run.py
```

Server starts at `http://localhost:8000`

- Swagger UI: `http://localhost:8000/docs`
- ReDoc:       `http://localhost:8000/redoc`

---

## API Endpoints

| Method | Path           | Description                              |
|--------|----------------|------------------------------------------|
| GET    | `/health`      | Liveness check + Bedrock connectivity    |
| GET    | `/tools/list`  | List all registered tools + schemas      |
| POST   | `/tools/call`  | Invoke any tool directly                 |
| POST   | `/chat`        | Full AI agent conversation turn          |

---

## Chat Request / Response

**Request**
```json
{
  "question": "Is Adderall covered on my Blue Advantage Bronze plan?",
  "session_context": {
    "serviceType": "U65",
    "drugId": "57844-0105-01",
    "planCode": "EAKTQCCBR",
    "year": "2026",
    "pharmacyNpi": "1596487235"
  }
}
```

**Response**
```json
{
  "question": "Is Adderall covered on my Blue Advantage Bronze plan?",
  "intent": "coverage_check",
  "intent_reasoning": "User asked about coverage for a specific drug on a named plan.",
  "tools_called": [
    {
      "tool": "check_drug_coverage",
      "args": { "drugId": "57844-0105-01", "planCode": "EAKTQCCBR", "year": "2026", "serviceType": "U65", "pharmacyNpi": "1596487235" },
      "result": {
        "found": true,
        "covered": true,
        "coverageDisplay": "Covered – Tier 3 (Preferred Brand)",
        "tierCode": "TIER_3",
        "planPricing": { "postDeductable": { "available": true, "totalPatientCost": 45.00 } }
      },
      "success": true
    }
  ],
  "answer": "Great news! Adderall is covered on your Blue Advantage Bronze plan at Tier 3 (Preferred Brand). Your estimated out-of-pocket cost at your selected pharmacy is $45.00.",
  "suggested_next_steps": ["Confirm your pharmacy selection", "Review quantity limit details"],
  "updated_session_context": { "serviceType": "U65", "drugId": "57844-0105-01", "planCode": "EAKTQCCBR" },
  "steps_executed": ["classify_intent", "route_tools", "execute_tools", "normalize_results", "compose_answer"],
  "errors": []
}
```

---

## Conversation Flow

The agent enforces the same flow as the Java MCP server:

**U65 (Individual)**
start_session → find_pharmacy → search_drugs → get_plans → check_drug_coverage

**O65 (Medicare)**
start_session → search_drugs → get_plans → check_drug_coverage


---

## Adding a New Tool

1. Create `app/tools/my_new_tool.py` extending `BaseTool`
2. Set `name`, `description`, `parameters_schema`
3. Implement `execute(args) -> dict`
4. Register it in `app/main.py` inside `lifespan`

No other changes needed — the registry, `/tools/list`, and graph
pick it up automatically.

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Environment Variables

| Variable              | Required | Default                                        | Description                          |
|-----------------------|----------|------------------------------------------------|--------------------------------------|
| `AWS_REGION`          | Yes      | `us-east-1`                                    | AWS region for Bedrock               |
| `AWS_ACCESS_KEY_ID`   | Yes      | —                                              | AWS access key                       |
| `AWS_SECRET_ACCESS_KEY` | Yes    | —                                              | AWS secret key                       |
| `AWS_SESSION_TOKEN`   | No       | —                                              | For temporary credentials            |
| `BEDROCK_MODEL_ID`    | No       | `anthropic.claude-3-5-sonnet-20241022-v2:0`    | Bedrock model to use                 |
| `MCP_BASE_URL`        | Yes      | `http://localhost:8080`                        | Java MCP server base URL             |
| `LOG_LEVEL`           | No       | `INFO`                                         | Python log level                     |
| `APP_ENV`             | No       | `development`                                  | Enables hot-reload when development  |

Key Design Decisions (continued from README)

**DSPy owns all reasoning** — `IntentClassifier`, `ToolRouter`, and `AnswerComposer`
are DSPy `ChainOfThought` modules. Graph nodes contain zero prompt strings.

**ToolRegistry is a singleton** — one import, one instance, zero duplication.
New tools are auto-discovered at startup with no graph changes required.

**BedrockLM wraps boto3 only** — no LangChain Bedrock, no Anthropic SDK.
All LLM traffic goes through `app/bedrock_client.invoke_model()`.

**Session context travels with every turn** — callers pass back the
`updated_session_context` from each response so the agent always knows
serviceType, drugId, planCode, and pharmacyNpi across multi-turn conversations.

**MCP-style extensibility** — any new tool subclassing `BaseTool` is
immediately available on `/tools/list` and callable by the graph.

Complete app/graph/workflow.py — should_execute_tools note
One important clarification: the conditional edge function should_execute_tools correctly skips execute_tools and normalize_results when there are no tool calls. The graph edges are:
route_tools ──[has tools]──► execute_tools ──► normalize_results ──► compose_answer
──[no tools] ──────────────────────────────────────────► compose_answer

This is handled by the add_conditional_edges call in build_workflow() — no changes needed.

#bash
# Terminal 1 — start the Java MCP server (existing Spring Boot app)
cd C:\Projects\prime-drug-rest-api
mvn spring-boot:run

# Terminal 2 — start the Python agent
cd prime-drug-agent
python run.py

# 1. Health check
curl http://localhost:8000/health

# 2. List tools
curl http://localhost:8000/tools/list

# 3. Direct tool call — no AI needed
curl -X POST http://localhost:8000/tools/call \
-H "Content-Type: application/json" \
-d '{"name": "start_session", "arguments": {"serviceType": "U65"}}'

# 4. Full AI agent — single-turn with all context
curl -X POST http://localhost:8000/chat \
-H "Content-Type: application/json" \
-d '{
"question": "Is Adderall covered and what does it cost?",
"session_context": {
"serviceType": "U65",
"drugId": "57844-0105-01",
"planCode": "EAKTQCCBR",
"year": "2026",
"pharmacyNpi": "1596487235"
}
}'

# 5. Run tests
pytest tests/ -v --tb=short

