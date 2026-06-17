"""
Tool Registry — a singleton that holds all registered BaseTool instances.

Tools register themselves at import time by calling `ToolRegistry.register()`.
The LangGraph workflow and the `/tools/list` endpoint both consume this registry,
so there is a single source of truth for available tools.
"""

from __future__ import annotations

import concurrent.futures
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from app.mcp_client import MCPLangChainTool, get_mcp_client
from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolCapability:
    """Sanitized MCP tool metadata for DSPy planning."""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    health: str = "unknown"
    timeout_seconds: int | None = None
    retry_attempts: int | None = None


@dataclass(frozen=True)
class ToolHealth:
    status: str
    tool_count: int
    degraded: bool
    latency_ms: int | None = None
    error: str | None = None


class ToolRegistry:
    """Singleton tool registry."""

    _instance: "ToolRegistry | None" = None
    _lc_tools: dict[str, MCPLangChainTool] = {}
    _tool_defs: list[dict[str, Any]] = []
    _degraded: bool = False
    _last_discovered_at: float | None = None

    def __new__(cls) -> "ToolRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._lc_tools = {}
            cls._instance._tool_defs = []
            cls._instance._degraded = False
            cls._instance._last_discovered_at = None
        return cls._instance

    def _ensure(self) -> None:
        if not self._tool_defs:
            self.bootstrap()

    def bootstrap(self, *, force: bool = False) -> None:
        """Discover all tools from the MCP server and cache as LangChain tools."""
        if self._tool_defs and not force:
            return

        try:
            self._tool_defs = get_mcp_client().tool_definitions()
            discovered = get_mcp_client().langchain_tools()
            self._lc_tools = {t.name: t for t in discovered}
            self._degraded = False
            self._last_discovered_at = time.time()
            logger.info(
                "ToolRegistry bootstrapped: %d tool(s) - %s",
                len(self._tool_defs),
                [t.get("name") for t in self._tool_defs],
            )
        except Exception as exc:
            settings = get_settings()
            if settings.mcp_discovery_required:
                raise
            self._tool_defs = _fallback_tool_definitions()
            self._lc_tools = {}
            self._degraded = True
            self._last_discovered_at = time.time()
            logger.warning(
                "ToolRegistry using fallback definitions after MCP discovery failure: %s",
                exc,
            )

    # ------------------------------------------------------------------
    # Registration (no-op — tools come from MCP server discovery)
    # ------------------------------------------------------------------

    def register_all(self, tools: list) -> None:
        logger.debug("register_all: ignored — tools are discovered from MCP server")

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, name: str) -> MCPLangChainTool:
        self._ensure()
        tool = self._lc_tools.get(name)
        if tool is None:
            raise KeyError(f"Unknown tool: '{name}'. Available: {list(self._lc_tools)}")
        return tool

    def langchain_tools(self) -> list[MCPLangChainTool]:
        self._ensure()
        return list(self._lc_tools.values())

    def all_tools(self) -> list[MCPLangChainTool]:
        self._ensure()
        return list(self._lc_tools.values())

    def list_definitions(self) -> list[dict[str, Any]]:
        self._ensure()
        return list(self._tool_defs)

    def names(self) -> list[str]:
        self._ensure()
        return [t.get("name", "") for t in self._tool_defs]

    def capabilities(self) -> list[ToolCapability]:
        """Return sanitized capability metadata for DSPy tool planning."""
        self._ensure()
        settings = get_settings()
        health = "degraded" if self._degraded else "healthy"
        return [
            ToolCapability(
                name=tool.get("name", ""),
                description=tool.get("description", ""),
                input_schema=tool.get("inputSchema") or tool.get("input_schema") or {},
                health=health,
                timeout_seconds=settings.mcp_request_timeout,
                retry_attempts=settings.mcp_max_retries,
            )
            for tool in self._tool_defs
        ]

    def health_check(self, *, force_refresh: bool = False) -> ToolHealth:
        started = time.monotonic()
        try:
            if force_refresh:
                self.bootstrap(force=True)
            else:
                self._ensure()
            elapsed_ms = round((time.monotonic() - started) * 1000)
            return ToolHealth(
                status="degraded" if self._degraded else "healthy",
                tool_count=len(self._tool_defs),
                degraded=self._degraded,
                latency_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = round((time.monotonic() - started) * 1000)
            return ToolHealth(
                status="unhealthy",
                tool_count=0,
                degraded=True,
                latency_ms=elapsed_ms,
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------


    # Arg key aliases: LLM sometimes uses Python-style names; MCP server requires camelCase.
    _ARG_ALIASES: dict[str, dict[str, str]] = {
        "find_pharmacy": {"zipcode": "zipCode"},
    }

    def _normalize_args(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Rename any aliased arg keys to the camelCase names the MCP server expects."""
        aliases = self._ARG_ALIASES.get(tool_name, {})
        if not aliases:
            return args
        normalized = {}
        for k, v in args.items():
            normalized[aliases.get(k, k)] = v
        return normalized
    
    
    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self._ensure()
        args = self._normalize_args(name, args)
        self._validate_args(name, args)
        logger.info("Executing tool: %s  args=%s", name, args)
        if name not in self.names():
            raise KeyError(f"Unknown tool: '{name}'.")
        if self._degraded:
            return self._execute_fallback(name, args)
        try:
            result = get_mcp_client().call_tool(name, args)
            logger.debug("Tool %s result keys: %s", name,
                         list(result.keys()) if isinstance(result, dict) else type(result))
            return result
        except KeyError:
            raise KeyError(f"Unknown tool: '{name}'.")
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        except Exception as exc:
            logger.error("Tool %s raised error: %s", name, exc)
            raise RuntimeError(str(exc)) from exc

    def invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Preferred invocation method for new orchestration code."""
        return self.execute(name, arguments)

    def invoke_many(
        self,
        calls: list[dict[str, Any]],
        *,
        max_concurrency: int = 4,
    ) -> list[dict[str, Any]]:
        """Execute independent tool calls in parallel with per-call result envelopes."""

        def _run(call: dict[str, Any]) -> dict[str, Any]:
            tool_name = call.get("tool", "")
            tool_args = call.get("args", {})
            try:
                result = self.invoke(tool_name, tool_args)
                return {"tool": tool_name, "args": tool_args, "result": result, "success": True}
            except Exception as exc:
                return {
                    "tool": tool_name,
                    "args": tool_args,
                    "result": {},
                    "success": False,
                    "error": str(exc),
                }

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrency) as executor:
            return list(executor.map(_run, calls))

    def _validate_args(self, tool_name: str, args: dict[str, Any]) -> None:
        tool_def = next((t for t in self._tool_defs if t.get("name") == tool_name), None)
        if not tool_def:
            return
        schema = tool_def.get("inputSchema") or tool_def.get("input_schema") or {}
        missing = [key for key in schema.get("required", []) if args.get(key) in (None, "")]
        if missing:
            raise ValueError(f"Missing required argument(s) for '{tool_name}': {', '.join(missing)}")

    def _execute_fallback(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """
        Minimal degraded-mode behavior for local tests and health checks.

        Production tool execution still requires a healthy MCP server.
        """
        if name == "start_session":
            service_type = str(args.get("serviceType", "")).upper()
            if service_type not in {"U65", "O65"}:
                raise ValueError("serviceType must be 'U65' or 'O65'")
            return {
                "sessionStarted": True,
                "serviceType": service_type,
                "message": f"Started {service_type} formulary session.",
            }
        raise RuntimeError(
            f"MCP server is unavailable; fallback execution is not implemented for '{name}'."
        )


def _fallback_tool_definitions() -> list[dict[str, Any]]:
    """Fallback metadata used only when MCP discovery is unavailable."""

    return [
        {
            "name": "start_session",
            "description": "Start a U65 or O65 drug formulary session.",
            "inputSchema": {
                "type": "object",
                "properties": {"serviceType": {"type": "string", "description": "U65 or O65"}},
                "required": ["serviceType"],
            },
        },
        {
            "name": "find_pharmacy",
            "description": "Find nearby pharmacies by ZIP code and radius.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "zipCode": {"type": "string"},
                    "radius": {"type": "integer"},
                },
                "required": ["zipCode", "radius"],
            },
        },
        {
            "name": "search_drugs",
            "description": "Search formulary drugs by name and plan type.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "serviceType": {"type": "string"},
                },
                "required": ["name", "serviceType"],
            },
        },
        {
            "name": "get_plans",
            "description": "List available plans for a service type and year.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "serviceType": {"type": "string"},
                    "year": {"type": "string"},
                },
                "required": ["serviceType", "year"],
            },
        },
        {
            "name": "check_drug_coverage",
            "description": "Check coverage for a drug on a plan.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "drugId": {"type": "string"},
                    "planCode": {"type": "string"},
                    "year": {"type": "string"},
                    "serviceType": {"type": "string"},
                    "pharmacyNpi": {"type": "string"},
                },
                "required": ["drugId", "planCode", "year", "serviceType", "pharmacyNpi"],
            },
        },
    ]
