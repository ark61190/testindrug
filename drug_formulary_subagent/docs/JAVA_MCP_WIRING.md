# Java MCP wiring

## Endpoint used by the Python subagent

`JAVA_MCP_URL` must point to the Java JSON-RPC endpoint itself:

```env
JAVA_MCP_URL=http://localhost:8080/mcp
```

The Python FastMCP endpoint exposed to the main orchestrator is a different URL,
for example `http://127.0.0.1:8000/prime-drug/mcp/`.

The Python subagent performs this MCP sequence:

1. `initialize`
2. `notifications/initialized`
3. `tools/list` (cached after the first successful call)
4. `tools/call` for each domain capability

Example Java request:

```json
{
  "jsonrpc": "2.0",
  "id": 4,
  "method": "tools/call",
  "params": {
    "name": "search_drugs",
    "arguments": {
      "name": "Lipitor",
      "serviceType": "U65"
    }
  }
}
```

The Python client decodes the Java MCP content envelope:

```json
{
  "jsonrpc": "2.0",
  "id": 4,
  "result": {
    "isError": false,
    "content": [
      {
        "type": "text",
        "text": "{...domain result JSON...}"
      }
    ]
  }
}
```

## Required Java correction in `toolGetPlans`

The supplied Java code creates `planList` and `options`, but it does not attach
them to the response. Add these two lines before `response.put("nextStep", ...)`:

```java
response.put("plans", planList);
response.put("responseOptions", options);
```

Without `plans`, a multiple-plan result cannot be mapped safely because the
Python agent has no authoritative `serviceType`, description, and year for each
selected plan. The Python client contains a compatibility fallback only for a
single auto-resolved plan using `agent.contextUpdates`.

## Tool argument mapping

| Java tool | Python arguments |
|---|---|
| `get_plans` | `year`, and `planName` when known; `serviceType` only for browsing |
| `search_drugs` | bare `name`, resolved `serviceType` |
| `find_pharmacy` | `zipCode`, `radius`, optional `pharmacyName` |
| `check_drug_coverage` | `drugId`, `planCode`, `year`, `serviceType`, plus `pharmacyNpi` for U65 |
| `resolve_location` | `locationDescription`, optional confirmed candidate ZIP |
| `validate_coverage_readiness` | `serviceType` plus known IDs |

The client checks tool names and required arguments against the live
`tools/list` document before sending `tools/call`.
