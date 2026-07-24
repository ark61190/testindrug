from __future__ import annotations

import json

import httpx
import pytest

from drug_agent.mcp.client import JavaMCPClient, MCPProtocolError


def rpc_result(request_id, result):
    return httpx.Response(
        200,
        json={"jsonrpc": "2.0", "id": request_id, "result": result},
    )


def tool_envelope(payload, *, is_error=False):
    return {
        "isError": is_error,
        "content": [{"type": "text", "text": json.dumps(payload)}],
    }


@pytest.mark.asyncio
async def test_exact_java_jsonrpc_initialize_list_and_call_wiring():
    seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://java:8080/mcp"
        body = json.loads(request.content)
        seen.append(body)
        method = body["method"]
        if method == "initialize":
            return rpc_result(
                body["id"],
                {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "prime-drug-formulary-mcp", "version": "1.0.0"},
                    "capabilities": {"tools": {"listChanged": False}},
                },
            )
        if method == "notifications/initialized":
            return rpc_result(body["id"], {})
        if method == "tools/list":
            return rpc_result(
                body["id"],
                {
                    "tools": [
                        {
                            "name": "search_drugs",
                            "inputSchema": {
                                "type": "object",
                                "required": ["name", "serviceType"],
                                "additionalProperties": False,
                                "properties": {
                                    "name": {"type": "string"},
                                    "serviceType": {"type": "string"},
                                },
                            },
                        }
                    ],
                    "x-response-hints": ["Never show internal IDs."],
                },
            )
        if method == "tools/call":
            assert body["params"] == {
                "name": "search_drugs",
                "arguments": {"name": "Lipitor", "serviceType": "U65"},
            }
            return rpc_result(
                body["id"],
                tool_envelope(
                    {
                        "found": True,
                        "drugs": [
                            {
                                "drugId": "55555-5555-10",
                                "drugName": "Lipitor",
                                "drugDescription": "Lipitor 10 mg tablet",
                            }
                        ],
                    }
                ),
            )
        raise AssertionError(method)

    client = JavaMCPClient(
        "http://java:8080/mcp/", transport=httpx.MockTransport(handler)
    )
    try:
        result = await client.call_tool(
            "search_drugs", {"name": "Lipitor", "serviceType": "U65"}
        )
    finally:
        await client.aclose()

    assert result["drugs"][0]["drugId"] == "55555-5555-10"
    assert [x["method"] for x in seen] == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
    ]


@pytest.mark.asyncio
async def test_tools_list_is_cached_between_calls():
    counts = {"tools/list": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        method = body["method"]
        if method in {"initialize", "notifications/initialized"}:
            return rpc_result(body["id"], {})
        if method == "tools/list":
            counts[method] += 1
            return rpc_result(
                body["id"],
                {
                    "tools": [
                        {
                            "name": "validate_coverage_readiness",
                            "inputSchema": {
                                "required": ["serviceType"],
                                "additionalProperties": False,
                                "properties": {"serviceType": {"type": "string"}},
                            },
                        }
                    ]
                },
            )
        return rpc_result(body["id"], tool_envelope({"ready": False}))

    client = JavaMCPClient("http://java/mcp", transport=httpx.MockTransport(handler))
    try:
        await client.call_tool("validate_coverage_readiness", {"serviceType": "U65"})
        await client.call_tool("validate_coverage_readiness", {"serviceType": "U65"})
    finally:
        await client.aclose()
    assert counts["tools/list"] == 1


@pytest.mark.asyncio
async def test_call_rejects_tool_not_advertised_by_tools_list():
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["method"] in {"initialize", "notifications/initialized"}:
            return rpc_result(body["id"], {})
        return rpc_result(body["id"], {"tools": []})

    client = JavaMCPClient("http://java/mcp", transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(MCPProtocolError, match="not advertised"):
            await client.call_tool("search_drugs", {"name": "Lipitor", "serviceType": "U65"})
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_get_plans_compatibility_from_agent_context_updates():
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        method = body["method"]
        if method in {"initialize", "notifications/initialized"}:
            return rpc_result(body["id"], {})
        if method == "tools/list":
            return rpc_result(
                body["id"],
                {
                    "tools": [
                        {
                            "name": "get_plans",
                            "inputSchema": {
                                "required": ["year"],
                                "additionalProperties": False,
                                "properties": {
                                    "year": {"type": "string"},
                                    "planName": {"type": "string"},
                                    "serviceType": {"type": "string"},
                                },
                            },
                        }
                    ]
                },
            )
        return rpc_result(
            body["id"],
            tool_envelope(
                {
                    "found": True,
                    "year": "2026",
                    "serviceType": "U65",
                    "totalPlans": 1,
                    "planNameFilter": "Blue Value Gold",
                    "agent": {
                        "contextUpdates": {
                            "year": "2026",
                            "serviceType": "U65",
                            "planCode": "PLAN1",
                            "planDescription": "Blue Value Gold",
                            "planUserConfirmed": True,
                        }
                    },
                }
            ),
        )

    client = JavaMCPClient("http://java/mcp", transport=httpx.MockTransport(handler))
    try:
        result = await client.call_tool(
            "get_plans", {"year": "2026", "planName": "Blue Value Gold"}
        )
    finally:
        await client.aclose()
    assert result["plans"] == [
        {
            "planCode": "PLAN1",
            "planDescription": "Blue Value Gold",
            "serviceType": "U65",
            "year": "2026",
        }
    ]


@pytest.mark.asyncio
async def test_get_plans_multiple_results_without_plans_array_fails_loudly():
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        method = body["method"]
        if method in {"initialize", "notifications/initialized"}:
            return rpc_result(body["id"], {})
        if method == "tools/list":
            return rpc_result(
                body["id"],
                {
                    "tools": [
                        {
                            "name": "get_plans",
                            "inputSchema": {
                                "required": ["year"],
                                "additionalProperties": False,
                                "properties": {
                                    "year": {"type": "string"},
                                    "planName": {"type": "string"},
                                },
                            },
                        }
                    ]
                },
            )
        return rpc_result(
            body["id"],
            tool_envelope(
                {
                    "found": True,
                    "year": "2026",
                    "totalPlans": 2,
                    "agent": {"contextUpdates": {}},
                }
            ),
        )

    client = JavaMCPClient("http://java/mcp", transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(MCPProtocolError, match="omitted the 'plans' array"):
            await client.call_tool("get_plans", {"year": "2026", "planName": "Blue"})
    finally:
        await client.aclose()
