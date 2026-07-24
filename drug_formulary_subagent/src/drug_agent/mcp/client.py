from __future__ import annotations

import asyncio
import itertools
import json
from typing import Any, Protocol

import httpx


class MCPClientProtocol(Protocol):
    async def initialize(self) -> dict[str, Any]: ...
    async def list_tools(self, *, refresh: bool = False) -> dict[str, Any]: ...
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...
    async def aclose(self) -> None: ...


class MCPProtocolError(RuntimeError):
    """Raised when the Java endpoint does not satisfy the MCP JSON-RPC contract."""


class MCPToolError(RuntimeError):
    """Raised when a Java MCP tool returns isError=true."""

    def __init__(self, message: str, *, code: str | None = None, recoverable: bool = False):
        super().__init__(message)
        self.code = code
        self.recoverable = recoverable


class JavaMCPClient:
    """JSON-RPC MCP client for ``DrugFormularyMCPServer``.

    ``base_url`` must point to the Java JSON-RPC entrypoint, normally
    ``http://<host>:<port>/mcp``. Tool calls are sent as:

    * ``method=tools/list``
    * ``method=tools/call`` with ``params={name, arguments}``

    The Java server returns MCP content envelopes whose first text item contains
    the domain JSON document. This client decodes that text document and returns
    it to the orchestrator service.
    """

    def __init__(
        self,
        base_url: str,
        timeout: float = 20.0,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._ids = itertools.count(1)
        self._client = httpx.AsyncClient(
            timeout=timeout,
            transport=transport,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
        )
        self._initialize_lock = asyncio.Lock()
        self._initialized = False
        self._tool_document: dict[str, Any] | None = None
        self._tool_definitions: dict[str, dict[str, Any]] = {}

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        notification: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notification:
            payload["id"] = next(self._ids)
        if params is not None:
            payload["params"] = params

        response = await self._client.post(self.base_url, json=payload)
        response.raise_for_status()
        try:
            body = response.json()
        except ValueError as exc:
            raise MCPProtocolError("Java MCP server returned non-JSON content.") from exc

        if not isinstance(body, dict):
            raise MCPProtocolError("Java MCP JSON-RPC response must be an object.")
        if body.get("jsonrpc") != "2.0":
            raise MCPProtocolError("Java MCP response is missing jsonrpc='2.0'.")
        if "error" in body:
            error = body.get("error") or {}
            raise MCPProtocolError(
                str(error.get("message") or "Java MCP JSON-RPC request failed.")
            )
        result = body.get("result", {})
        if not isinstance(result, dict):
            raise MCPProtocolError("Java MCP result must be a JSON object.")
        return result

    async def initialize(self) -> dict[str, Any]:
        if self._initialized:
            return {"initialized": True}
        async with self._initialize_lock:
            if self._initialized:
                return {"initialized": True}
            result = await self._rpc(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "drug-formulary-python-subagent",
                        "version": "0.3.0",
                    },
                },
            )
            # The supplied Java controller accepts this as a regular request.
            await self._rpc("notifications/initialized")
            self._initialized = True
            return result

    async def list_tools(self, *, refresh: bool = False) -> dict[str, Any]:
        await self.initialize()
        if self._tool_document is not None and not refresh:
            return self._tool_document

        document = await self._rpc("tools/list")
        tools = document.get("tools")
        if not isinstance(tools, list):
            raise MCPProtocolError("tools/list response is missing the tools array.")

        definitions: dict[str, dict[str, Any]] = {}
        for definition in tools:
            if not isinstance(definition, dict) or not definition.get("name"):
                raise MCPProtocolError("tools/list returned an invalid tool definition.")
            definitions[str(definition["name"])] = definition

        self._tool_document = document
        self._tool_definitions = definitions
        return document

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        await self.list_tools()
        definition = self._tool_definitions.get(name)
        if definition is None:
            raise MCPProtocolError(
                f"Tool '{name}' is not advertised by the Java MCP tools/list response."
            )
        self._validate_required_arguments(name, arguments, definition)

        envelope = await self._rpc(
            "tools/call", {"name": name, "arguments": arguments}
        )
        decoded = self._decode_content(envelope)
        if envelope.get("isError"):
            raise MCPToolError(
                str(decoded.get("message") or f"Java MCP tool '{name}' failed."),
                code=decoded.get("code"),
                recoverable=bool(decoded.get("recoverable")),
            )
        return self._normalize_tool_result(name, decoded)

    @staticmethod
    def _validate_required_arguments(
        name: str,
        arguments: dict[str, Any],
        definition: dict[str, Any],
    ) -> None:
        schema = definition.get("inputSchema") or {}
        for required in schema.get("required") or []:
            value = arguments.get(required)
            if value is None or (isinstance(value, str) and not value.strip()):
                raise ValueError(
                    f"Java MCP tool '{name}' requires argument '{required}'."
                )
        if schema.get("additionalProperties") is False:
            allowed = set((schema.get("properties") or {}).keys())
            extras = set(arguments) - allowed
            if extras:
                raise ValueError(
                    f"Java MCP tool '{name}' received unsupported arguments: "
                    + ", ".join(sorted(extras))
                )

    @staticmethod
    def _decode_content(envelope: dict[str, Any]) -> dict[str, Any]:
        content = envelope.get("content") or []
        if not isinstance(content, list):
            raise MCPProtocolError("MCP tools/call content must be an array.")
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text", "{}")
                try:
                    decoded = json.loads(text)
                except json.JSONDecodeError:
                    return {"message": str(text)}
                if not isinstance(decoded, dict):
                    raise MCPProtocolError("MCP text content must decode to an object.")
                return decoded
        raise MCPProtocolError("MCP tools/call response contains no text result.")

    @staticmethod
    def _normalize_tool_result(name: str, result: dict[str, Any]) -> dict[str, Any]:
        """Handle the supplied Java server's current get_plans omission.

        The Java method constructs ``planList`` and ``options`` but, in the code
        supplied by the user, does not put either ``plans`` or top-level
        ``responseOptions`` on the response. A uniquely resolved plan is still
        recoverable from ``agent.contextUpdates``. Multiple-plan selection is
        not safely recoverable and must be fixed in Java (documented in
        ``docs/JAVA_MCP_WIRING.md``).
        """
        if name != "get_plans" or result.get("plans"):
            return result

        agent = result.get("agent") or {}
        updates = agent.get("contextUpdates") or {}
        plan_code = updates.get("planCode")
        service_type = updates.get("serviceType") or result.get("serviceType")
        if plan_code and service_type:
            result = dict(result)
            result["plans"] = [
                {
                    "planCode": plan_code,
                    "planDescription": updates.get("planDescription")
                    or result.get("planNameFilter")
                    or "Selected plan",
                    "serviceType": service_type,
                    "year": updates.get("year") or result.get("year"),
                }
            ]
            return result

        if int(result.get("totalPlans") or 0) > 0:
            raise MCPProtocolError(
                "Java get_plans returned plans but omitted the 'plans' array. "
                "Add response.put(\"plans\", planList) and "
                "response.put(\"responseOptions\", options) in toolGetPlans()."
            )
        return result
