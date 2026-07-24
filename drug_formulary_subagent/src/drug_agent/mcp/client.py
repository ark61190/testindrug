from __future__ import annotations
import json, itertools
from typing import Any, Protocol
import httpx

class MCPClientProtocol(Protocol):
    async def list_tools(self) -> dict[str, Any]: ...
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...

class JavaMCPClient:
    def __init__(self, base_url: str, timeout: float = 20.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._ids = itertools.count(1)

    async def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {"jsonrpc": "2.0", "id": next(self._ids), "method": method}
        if params is not None:
            payload["params"] = params
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self.base_url, json=payload)
            response.raise_for_status()
            body = response.json()
        if "error" in body:
            raise RuntimeError(body["error"].get("message", "Java MCP JSON-RPC error"))
        return body.get("result", {})

    async def list_tools(self) -> dict[str, Any]:
        return await self._rpc("tools/list")

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        envelope = await self._rpc("tools/call", {"name": name, "arguments": arguments})
        if envelope.get("isError"):
            raise RuntimeError(self._decode_content(envelope).get("message", "MCP tool failed"))
        return self._decode_content(envelope)

    @staticmethod
    def _decode_content(envelope: dict[str, Any]) -> dict[str, Any]:
        content = envelope.get("content") or []
        for item in content:
            if item.get("type") == "text":
                text = item.get("text", "{}")
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return {"message": text}
        return envelope
