"""
Tool Registry — a singleton that holds discovered MCP capabilities.

The DSPy agentic workflow and the `/tools/list` endpoint both consume this
registry, so there is a single source of truth for available tools.
"""

from __future__ import annotations

import concurrent.futures
import logging
import re
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from app.mcp_client import get_mcp_client
from app.config import get_settings

logger = logging.getLogger(__name__)

AGENT_CONTRACT_VERSION = "formulary-agent-result-v2"


@dataclass(frozen=True)
class ToolCapability:
    """Sanitized MCP tool metadata for DSPy planning."""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    examples: list[dict[str, Any]] = field(default_factory=list)
    planning_hints: list[str] = field(default_factory=list)
    display_hints: dict[str, Any] = field(default_factory=dict)
    agent_contract: dict[str, Any] = field(default_factory=dict)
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
    _tool_defs: list[dict[str, Any]] = []
    _tool_defs_by_name: dict[str, dict[str, Any]] = {}
    _degraded: bool = False
    _last_discovered_at: float | None = None

    def __new__(cls) -> "ToolRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._tool_defs = []
            cls._instance._tool_defs_by_name = {}
            cls._instance._degraded = False
            cls._instance._last_discovered_at = None
            cls._instance._client = None
        return cls._instance

    @classmethod
    def from_client(cls, client: Any) -> "ToolRegistry":
        """Create an isolated registry for a caller-provided MCP client."""

        registry = object.__new__(cls)
        registry._tool_defs = []
        registry._tool_defs_by_name = {}
        registry._degraded = False
        registry._last_discovered_at = None
        registry._client = client
        return registry

    def _mcp_client(self) -> Any:
        return self._client or get_mcp_client()

    def _ensure(self) -> None:
        if not self._tool_defs:
            self.bootstrap()

    def bootstrap(self, *, force: bool = False) -> None:
        """Discover all tools from the MCP server and cache their definitions."""
        if self._tool_defs and not force:
            return

        try:
            client = self._mcp_client()
            self._set_tool_definitions(_enhance_tool_definitions(client.tool_definitions()))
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
            self._set_tool_definitions(_enhance_tool_definitions(_fallback_tool_definitions()))
            self._degraded = True
            self._last_discovered_at = time.time()
            logger.warning(
                "ToolRegistry using fallback definitions after MCP discovery failure: %s",
                exc,
            )

    def _set_tool_definitions(self, tool_defs: list[dict[str, Any]]) -> None:
        self._tool_defs = tool_defs
        self._tool_defs_by_name = {
            tool_def.get("name", ""): tool_def
            for tool_def in tool_defs
            if tool_def.get("name")
        }

    def list_definitions(self) -> list[dict[str, Any]]:
        self._ensure()
        return list(self._tool_defs)

    def names(self) -> list[str]:
        self._ensure()
        return [t.get("name", "") for t in self._tool_defs]

    def _tool_definition(self, tool_name: str) -> dict[str, Any] | None:
        tool_def = self._tool_defs_by_name.get(tool_name)
        if tool_def in self._tool_defs:
            return tool_def

        # Some tests patch _tool_defs directly; rebuild lazily if that happens.
        self._tool_defs_by_name = {
            item.get("name", ""): item
            for item in self._tool_defs
            if item.get("name")
        }
        return self._tool_defs_by_name.get(tool_name)

    def _input_schema(self, tool_name: str) -> dict[str, Any]:
        tool_def = self._tool_definition(tool_name) or {}
        schema = tool_def.get("inputSchema") or tool_def.get("input_schema") or {}
        return schema if isinstance(schema, dict) else {}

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
                output_schema=tool.get("outputSchema") or {},
                examples=tool.get("examples") or [],
                planning_hints=tool.get("x-agent-hints") or [],
                display_hints=tool.get("x-display") or {},
                agent_contract=tool.get("x-agent-contract") or {},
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
        "*": {
            "service_type": "serviceType",
            "plan_year": "year",
            "planYear": "year",
            "zip": "zipCode",
            "zipcode": "zipCode",
            "zip_code": "zipCode",
            "pharmacy_npi": "pharmacyNpi",
        },
        "find_pharmacy": {
            "radiusMiles": "radius",
            "searchRadius": "radius",
        },
        "search_drugs": {
            "drug": "name",
            "drugName": "name",
            "query": "name",
        },
        "get_plans": {
            "planType": "serviceType",
            "plan_name": "planName",
            "planDescription": "planName",
            "plan": "planName",
        },
        "check_drug_coverage": {
            "ndc": "drugId",
            "NDC": "drugId",
            "drug_id": "drugId",
            "planId": "planCode",
            "plan_id": "planCode",
            "plan_code": "planCode",
        },
    }

    def _normalize_args(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Rename any aliased arg keys to the camelCase names the MCP server expects."""
        aliases = self._argument_aliases(tool_name)
        normalized: dict[str, Any] = {}
        for k, v in args.items():
            normalized[aliases.get(k, k)] = v
        return normalized

    def _argument_aliases(self, tool_name: str) -> dict[str, str]:
        return {**self._ARG_ALIASES.get("*", {}), **self._ARG_ALIASES.get(tool_name, {})}

    def prepare_arguments(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Normalize, coerce, and validate arguments against the MCP input schema."""
        self._ensure()
        prepared = self._normalize_args(tool_name, dict(args or {}))
        prepared = self._coerce_schema_types(tool_name, prepared)
        self._validate_args(tool_name, prepared)
        return prepared

    def execute(
        self,
        name: str,
        args: dict[str, Any],
        *,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        self._ensure()
        args = self.prepare_arguments(name, args)
        return self._execute_prepared(name, args, correlation_id=correlation_id)

    def _execute_prepared(
        self,
        name: str,
        args: dict[str, Any],
        *,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        logger.info("Executing tool: %s  args=%s", name, args)
        if self._tool_definition(name) is None:
            raise KeyError(f"Unknown tool: '{name}'.")
        if self._degraded:
            return self._execute_fallback(name, args)
        try:
            result = self._mcp_client().call_tool(
                name,
                args,
                correlation_id=correlation_id,
            )
            result_keys = list(result.keys()) if isinstance(result, dict) else type(result)
            logger.debug("Tool %s result keys: %s", name, result_keys)
            return result
        except KeyError:
            raise KeyError(f"Unknown tool: '{name}'.")
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        except Exception as exc:
            logger.error("Tool %s raised error: %s", name, exc)
            raise RuntimeError(str(exc)) from exc

    def invoke(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        """Preferred invocation method for new orchestration code."""
        return self.execute(name, arguments, correlation_id=correlation_id)

    def invoke_many(
        self,
        calls: list[dict[str, Any]],
        *,
        max_concurrency: int = 4,
        correlation_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Execute independent tool calls in parallel with per-call result envelopes."""
        if not calls:
            return []

        worker_count = min(max(1, max_concurrency), len(calls))
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
            return list(
                executor.map(
                    lambda call: self._invoke_one(call, correlation_id=correlation_id),
                    calls,
                )
            )

    def _invoke_one(
        self,
        call: dict[str, Any],
        *,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        tool_name = str(call.get("tool", ""))
        tool_args = call.get("args", {}) if isinstance(call.get("args"), dict) else {}
        try:
            prepared_args = self.prepare_arguments(tool_name, tool_args)
            result = self._execute_prepared(
                tool_name,
                prepared_args,
                correlation_id=correlation_id,
            )
            return {
                "tool": tool_name,
                "args": prepared_args,
                "result": result,
                "success": True,
            }
        except Exception as exc:
            return {
                "tool": tool_name,
                "args": tool_args,
                "result": {},
                "success": False,
                "error": str(exc),
            }

    def _validate_args(self, tool_name: str, args: dict[str, Any]) -> None:
        schema = self._input_schema(tool_name)
        if not schema:
            return
        missing = [
            key
            for key in schema.get("required", [])
            if args.get(key) in (None, "")
        ]
        missing.extend(_missing_conditional_required(schema, args))
        if missing:
            unique_missing = list(dict.fromkeys(missing))
            raise ValueError(
                f"Missing required argument(s) for '{tool_name}': "
                f"{', '.join(unique_missing)}"
            )
        _validate_schema_values(tool_name, schema, args)

    def _coerce_schema_types(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        schema = self._input_schema(tool_name)
        properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
        coerced = dict(args)

        for key, prop_schema in properties.items():
            if key not in coerced or not isinstance(prop_schema, dict):
                continue
            value = coerced[key]
            json_type = prop_schema.get("type")
            if value in (None, ""):
                continue
            if key == "serviceType" and isinstance(value, str):
                value = value.upper()
            if json_type == "integer" and not isinstance(value, bool):
                if isinstance(value, int):
                    coerced[key] = value
                elif isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
                    coerced[key] = int(value.strip())
            elif json_type == "number" and not isinstance(value, bool):
                if isinstance(value, (int, float)):
                    coerced[key] = value
                elif isinstance(value, str):
                    try:
                        coerced[key] = float(value.strip())
                    except ValueError:
                        pass
            elif json_type == "string" and not isinstance(value, str):
                coerced[key] = str(value)
            elif key == "serviceType":
                coerced[key] = value
        return coerced

    def _execute_fallback(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """
        Minimal degraded-mode behavior for local tests and health checks.

        Production tool execution still requires a healthy MCP server.
        """
        if name == "validate_coverage_readiness":
            return _fallback_validate_coverage_readiness(args)
        if name == "resolve_location":
            return _fallback_resolve_location(args)
        raise RuntimeError(
            f"MCP server is unavailable; fallback execution is not implemented for '{name}'."
        )


def _fallback_tool_definitions() -> list[dict[str, Any]]:
    """Fallback metadata used only when MCP discovery is unavailable."""

    return [
        {
            "name": "find_pharmacy",
            "description": "Find nearby pharmacies by ZIP code and radius.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "zipCode": {"type": "string", "pattern": "^\\d{5}$"},
                    "radius": {"type": "integer", "minimum": 1, "maximum": 100},
                    "pharmacyName": {"type": "string"},
                },
                "required": ["zipCode", "radius"],
            },
        },
        {
            "name": "search_drugs",
            "description": "Search formulary drugs by name and resolved service type.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string", "minLength": 2},
                    "serviceType": _SERVICE_TYPE_SCHEMA,
                },
                "required": ["name", "serviceType"],
            },
        },
        {
            "name": "get_plans",
            "description": "Resolve a plan by plan name and year, or list available plans for a service type and year.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "serviceType": _SERVICE_TYPE_SCHEMA,
                    "planName": {"type": "string", "minLength": 2},
                    "year": {"type": "string", "pattern": "^20\\d{2}$"},
                },
                "required": ["year"],
            },
        },
        {
            "name": "check_drug_coverage",
            "description": "Check coverage for a drug on a plan.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "drugId": {"type": "string"},
                    "planCode": {"type": "string"},
                    "year": {"type": "string", "pattern": "^20\\d{2}$"},
                    "serviceType": _SERVICE_TYPE_SCHEMA,
                    "pharmacyNpi": {"type": "string", "pattern": "^\\d{10}$"},
                },
                "required": ["drugId", "planCode", "year", "serviceType"],
                "allOf": [
                    {
                        "if": {"properties": {"serviceType": {"const": "U65"}}},
                        "then": {"required": ["pharmacyNpi"]},
                    }
                ],
            },
        },
        {
            "name": "resolve_location",
            "description": "Convert city/state text into a ZIP confirmation question before pharmacy search.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "locationDescription": {"type": "string", "minLength": 2},
                    "suggestedZipCode": {"type": "string", "pattern": "^\\d{5}$"},
                },
                "required": ["locationDescription"],
            },
        },
        {
            "name": "validate_coverage_readiness",
            "description": "Validate required coverage fields before invoking coverage.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "serviceType": _SERVICE_TYPE_SCHEMA,
                    "drugId": {"type": "string"},
                    "planCode": {"type": "string"},
                    "pharmacyNpi": {"type": "string"},
                },
                "required": ["serviceType"],
            },
        },
    ]


def _fallback_validate_coverage_readiness(args: dict[str, Any]) -> dict[str, Any]:
    service_type = str(args.get("serviceType", "")).upper()
    if service_type not in {"U65", "O65"}:
        raise ValueError("serviceType must be 'U65' or 'O65'")

    drug_confirmed = bool(str(args.get("drugId") or "").strip())
    plan_confirmed = bool(str(args.get("planCode") or "").strip())
    pharmacy_confirmed = service_type == "O65" or bool(
        str(args.get("pharmacyNpi") or "").strip()
    )
    ready = drug_confirmed and plan_confirmed and pharmacy_confirmed

    missing = []
    if not drug_confirmed:
        missing.append("drugId")
    if not plan_confirmed:
        missing.append("planCode")
    if service_type == "U65" and not pharmacy_confirmed:
        missing.append("pharmacyNpi")

    return {
        "ready": ready,
        "serviceType": service_type,
        "drugUserConfirmed": drug_confirmed,
        "planUserConfirmed": plan_confirmed,
        "pharmacyUserConfirmed": pharmacy_confirmed,
        "missing": missing,
        "nextAction": "check_drug_coverage" if ready else _next_readiness_action(missing),
        "agent": {
            "contractVersion": AGENT_CONTRACT_VERSION,
            "tool": "validate_coverage_readiness",
            "status": "ready" if ready else "not_ready",
            "summary": (
                "All required fields are present."
                if ready
                else f"Missing required fields: {', '.join(missing)}."
            ),
            "selectionRequired": False,
            "contextUpdates": {},
            "responseOptions": [],
            "nextActions": [],
        },
    }


def _fallback_resolve_location(args: dict[str, Any]) -> dict[str, Any]:
    location = str(args.get("locationDescription") or "").strip()
    suggested_zip = str(args.get("suggestedZipCode") or "").strip()
    question = (
        f"For {location} I believe the ZIP code is {suggested_zip}. Is that correct?"
        if suggested_zip
        else f"What is the 5-digit ZIP code for {location}?"
    )
    return {
        "locationDescription": location,
        "suggestedZipCode": suggested_zip or None,
        "confirmationQuestion": question,
        "zipConfirmed": False,
        "agent": {
            "contractVersion": AGENT_CONTRACT_VERSION,
            "tool": "resolve_location",
            "status": "confirmation_required" if suggested_zip else "zip_required",
            "summary": question,
            "selectionRequired": False,
            "contextUpdates": {},
            "responseOptions": [],
            "nextActions": [{"type": "ask_user", "question": question}],
        },
    }


def _next_readiness_action(missing: list[str]) -> str:
    if "drugId" in missing:
        return "search_drugs"
    if "planCode" in missing:
        return "get_plans"
    if "pharmacyNpi" in missing:
        return "find_pharmacy"
    return "check_drug_coverage"


def _missing_conditional_required(schema: dict[str, Any], args: dict[str, Any]) -> list[str]:
    """
    Support the common JSON Schema pattern:
    allOf: [{if: {properties: {field: {const: value}}}, then: {required: [...]}}]
    """
    missing: list[str] = []
    for rule in schema.get("allOf", []):
        if not isinstance(rule, dict):
            continue
        condition = rule.get("if", {})
        then = rule.get("then", {})
        if not isinstance(condition, dict) or not isinstance(then, dict):
            continue
        properties = condition.get("properties", {})
        if not isinstance(properties, dict):
            continue

        matches = True
        for field_name, field_rule in properties.items():
            if not isinstance(field_rule, dict) or "const" not in field_rule:
                continue
            if args.get(field_name) != field_rule["const"]:
                matches = False
                break

        if matches:
            missing.extend(
                key for key in then.get("required", []) if args.get(key) in (None, "")
            )
    return missing


def _validate_schema_values(tool_name: str, schema: dict[str, Any], args: dict[str, Any]) -> None:
    """Validate the JSON Schema subset used by the MCP tool definitions."""
    properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
    if not isinstance(properties, dict):
        return

    if schema.get("additionalProperties") is False:
        unknown = sorted(set(args) - set(properties))
        if unknown:
            raise ValueError(
                f"Unsupported argument(s) for '{tool_name}': {', '.join(unknown)}"
            )

    for key, value in args.items():
        if key not in properties or value in (None, ""):
            continue
        rule = properties.get(key) or {}
        if not isinstance(rule, dict):
            continue

        json_type = rule.get("type")
        if json_type == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError(f"Argument '{key}' for '{tool_name}' must be an integer.")
        if json_type == "number" and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise ValueError(f"Argument '{key}' for '{tool_name}' must be a number.")
        if json_type == "string" and not isinstance(value, str):
            raise ValueError(f"Argument '{key}' for '{tool_name}' must be a string.")

        enum_values = rule.get("enum")
        if enum_values and value not in enum_values:
            allowed_values = ", ".join(map(str, enum_values))
            raise ValueError(
                f"Argument '{key}' for '{tool_name}' must be one of: {allowed_values}."
            )

        if "minimum" in rule and isinstance(value, (int, float)) and value < rule["minimum"]:
            raise ValueError(
                f"Argument '{key}' for '{tool_name}' must be >= {rule['minimum']}."
            )
        if "maximum" in rule and isinstance(value, (int, float)) and value > rule["maximum"]:
            raise ValueError(
                f"Argument '{key}' for '{tool_name}' must be <= {rule['maximum']}."
            )
        if (
            "minLength" in rule
            and isinstance(value, str)
            and len(value) < rule["minLength"]
        ):
            raise ValueError(
                f"Argument '{key}' for '{tool_name}' must be at least "
                f"{rule['minLength']} characters."
            )

        pattern = rule.get("pattern")
        if pattern and isinstance(value, str) and not re.fullmatch(pattern, value):
            raise ValueError(
                f"Argument '{key}' for '{tool_name}' does not match required pattern {pattern!r}."
            )


def _enhance_tool_definitions(tool_defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add LLM-friendly metadata without changing the MCP transport contract."""
    return [_merge_tool_override(tool_def) for tool_def in tool_defs]


def _merge_tool_override(tool_def: dict[str, Any]) -> dict[str, Any]:
    enriched = deepcopy(tool_def)
    name = enriched.get("name", "")
    override = _TOOL_METADATA_OVERRIDES.get(name)
    if not override:
        enriched.setdefault("x-agent-contract", _default_agent_contract())
        return enriched

    if override.get("description"):
        enriched["description"] = override["description"]

    if "inputSchema" in override:
        enriched["inputSchema"] = override["inputSchema"]

    for key in ("outputSchema", "examples", "x-agent-hints", "x-display", "x-agent-contract"):
        if key in override:
            enriched[key] = deepcopy(override[key])
    enriched.setdefault("x-agent-contract", _default_agent_contract())
    return enriched


def _default_agent_contract() -> dict[str, str]:
    return {
        "version": AGENT_CONTRACT_VERSION,
        "resultField": "agent",
        "optionField": "responseOptions",
        "contextUpdateField": "agent.contextUpdates",
    }


_SERVICE_TYPE_SCHEMA = {
    "type": "string",
    "enum": ["U65", "O65"],
    "description": "U65 = Individual/Under-65. O65 = Medicare/Over-65.",
}


_TOOL_METADATA_OVERRIDES: dict[str, dict[str, Any]] = {
    "find_pharmacy": {
        "description": (
            "Find pharmacies by ZIP code and radius for U65 pricing. Use only when serviceType is U65 and "
            "a pharmacyNpi is not already known or the user asks to change pharmacy. Returns pharmacies with "
            "pharmacyNpi values that can be offered as choices and later passed to check_drug_coverage."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["zipCode", "radius"],
            "properties": {
                "zipCode": {"type": "string", "pattern": "^\\d{5}$", "description": "Five-digit ZIP code."},
                "radius": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Search radius in miles.",
                },
                "pharmacyName": {
                    "type": "string",
                    "description": "Optional pharmacy chain/name filter, for example CVS, Walgreens, Publix, Walmart, Costco, or Kroger.",
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "found": {"type": "boolean"},
                "zipCode": {"type": "string"},
                "radius": {"type": "integer"},
                "totalFound": {"type": "integer"},
                "nextStep": {"type": "string"},
                "humanSummary": {"type": "string"},
                "responseOptions": {"type": "array", "items": {"type": "object"}},
                "agent": {"type": "object"},
                "pharmacies": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "pharmacyNpi": {"type": "string"},
                            "name": {"type": "string"},
                            "address": {"type": "string"},
                            "city": {"type": "string"},
                            "state": {"type": "string"},
                            "zip": {"type": "string"},
                            "phone": {"type": "string"},
                        },
                    },
                },
            },
        },
        "examples": [
            {"user": "near 35209 within 5 miles", "call": {"tool": "find_pharmacy", "args": {"zipCode": "35209", "radius": 5}}},
        ],
        "x-agent-hints": [
            "If the user gives only ZIP or only radius, ask for the missing field.",
            "For O65, do not call this tool.",
            "If session_context.pharmacyChangeRequested=true, do not reuse previousPharmacyNpi; ask for a new ZIP/pharmacy or call find_pharmacy with the new ZIP.",
            "If session_context.pendingPharmacyNames contains multiple pharmacy chains and a ZIP is known, call once per named pharmacy chain.",
            "For PA, tier, step therapy, quantity limit, or coverage-only U65 questions with no user-selected pharmacy need, skip this tool and let Python inject the configured U65 fallback NPI for coverage lookup.",
        ],
        "x-display": {"option_source": "result.pharmacies", "option_label": "name + address", "option_value": "pharmacyNpi"},
    },
    "search_drugs": {
        "description": (
            "Search formulary drugs by drug name and serviceType. Use for one or more named drugs after "
            "serviceType is known. Returns drugId values required for coverage checks. If multiple matches "
            "are returned, present choices or use the user's strength/form/generic-brand preference to choose."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["name", "serviceType"],
            "properties": {
                "name": {"type": "string", "minLength": 2, "description": "Drug name, partial name, or NDC-like search term."},
                "serviceType": _SERVICE_TYPE_SCHEMA,
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "found": {"type": "boolean"},
                "query": {"type": "string"},
                "serviceType": _SERVICE_TYPE_SCHEMA,
                "totalFound": {"type": "integer"},
                "nextStep": {"type": "string"},
                "humanSummary": {"type": "string"},
                "bestMatch": {"type": "boolean"},
                "responseOptions": {"type": "array", "items": {"type": "object"}},
                "agent": {"type": "object"},
                "drugs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "drugId": {"type": "string"},
                            "drugName": {"type": "string"},
                            "drugDescription": {"type": "string"},
                            "doseForm": {"type": "string"},
                            "isGeneric": {"type": "boolean"},
                            "groupName": {"type": "string"},
                        },
                    },
                },
            },
        },
        "examples": [
            {"user": "Is Eliquis covered?", "call": {"tool": "search_drugs", "args": {"name": "Eliquis", "serviceType": "O65"}}},
            {"user": "Ozempic and Wegovy", "call": {"tool": "search_drugs", "args": {"name": "Ozempic", "serviceType": "U65"}}},
        ],
        "x-agent-hints": [
            "For multi-drug requests, call once per drug name.",
            "If serviceType is unknown and session_context.planName or pendingPlanName is present, call get_plans with planName and year first so MCP resolves U65/O65.",
            "If serviceType is unknown and no plan name is available, ask for the plan name or U65/O65 before searching.",
            "Pass only the bare drug base name. Strip strength, dose, route, and directions; use returned options to resolve exact dosage/form.",
            "When session_context.pendingDrugDoseHints contains a strength/form for the drug, treat that as the user's exact selection constraint against returned drugDescription/doseForm options.",
            "When Java returns bestMatch=true or exactly one result, use agent.contextUpdates.drugId directly.",
            "If session_context.pendingDrugNames is present and drugId is absent, call search_drugs once for each pending drug before any coverage call.",
        ],
        "x-display": {"option_source": "result.drugs", "option_label": "drugName + drugDescription", "option_value": "drugId|drugName"},
    },
    "get_plans": {
        "description": (
            "Resolve plans by planName and plan year. When the parent orchestrator supplies only a plan name, "
            "call this once with planName and year; the MCP server determines whether the matching plan is U65 "
            "or O65 and returns serviceType with planCode. serviceType remains optional for legacy plan-list requests."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["year"],
            "properties": {
                "year": {"type": "string", "pattern": "^20\\d{2}$", "description": "Four-digit plan year."},
                "planName": {
                    "type": "string",
                    "minLength": 2,
                    "description": "Human-readable plan name from the parent orchestrator or user, such as Blue Value Gold.",
                },
                "serviceType": {
                    **_SERVICE_TYPE_SCHEMA,
                    "description": "Optional legacy filter. Omit when the plan name should determine U65 or O65.",
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "found": {"type": "boolean"},
                "year": {"type": "string"},
                "serviceType": _SERVICE_TYPE_SCHEMA,
                "planNameFilter": {"type": "string"},
                "totalPlans": {"type": "integer"},
                "nextStep": {"type": "string"},
                "humanSummary": {"type": "string"},
                "responseOptions": {"type": "array", "items": {"type": "object"}},
                "agent": {"type": "object"},
                "plans": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "planCode": {"type": "string"},
                            "planDescription": {"type": "string"},
                            "productCode": {"type": "string"},
                            "hiosPlanId": {"type": "string"},
                            "serviceType": {"type": "string"},
                            "planYear": {"type": "string"},
                            "onExchange": {"type": "boolean"},
                        },
                    },
                },
            },
        },
        "examples": [
            {"user": "Is Eliquis covered on Blue Advantage Complete?", "call": {"tool": "get_plans", "args": {"year": "2026", "planName": "Blue Advantage Complete"}}},
            {"user": "2026 Medicare plans", "call": {"tool": "get_plans", "args": {"year": "2026", "serviceType": "O65"}}},
        ],
        "x-agent-hints": [
            "Use DEFAULT_COVERAGE_YEAR from context when the user does not specify a year.",
            "If session_context.planName or pendingPlanName is present and planCode/serviceType are not resolved, call get_plans once with planName and year before search_drugs.",
            "Do not call get_plans separately for U65 and O65 to classify a plan name; Java MCP determines the matching serviceType.",
            "When get_plans returns agent.contextUpdates.planUserConfirmed=true, use the returned planCode and serviceType for downstream search_drugs and check_drug_coverage.",
            "Do not ask whether the plan is U65 or O65 when planName is available.",
        ],
        "x-display": {"option_source": "result.plans", "option_label": "planDescription", "option_value": "planCode|planDescription"},
    },
    "check_drug_coverage": {
        "description": (
            "Check formulary coverage for a resolved drugId on a resolved planCode and year. Returns coverage "
            "display, tier, restrictions, pricing notes, U65 pricing when pharmacyNpi is supplied, and possible "
            "brand/generic equivalents. Use only after drugId and planCode are known."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["drugId", "planCode", "year", "serviceType"],
            "properties": {
                "drugId": {"type": "string", "description": "NDC drug ID from search_drugs."},
                "planCode": {"type": "string", "description": "Plan code from get_plans."},
                "year": {"type": "string", "pattern": "^20\\d{2}$"},
                "serviceType": _SERVICE_TYPE_SCHEMA,
                "pharmacyNpi": {
                    "type": "string",
                    "pattern": "^\\d{10}$",
                    "description": "Required for U65 pricing. Do not fabricate this value; use a selected pharmacy or configured fallback.",
                },
            },
            "allOf": [
                {
                    "if": {"properties": {"serviceType": {"const": "U65"}}},
                    "then": {"required": ["pharmacyNpi"]},
                }
            ],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "found": {"type": "boolean"},
                "covered": {"type": "boolean"},
                "drugName": {"type": "string"},
                "drugDescription": {"type": "string"},
                "drugId": {"type": "string"},
                "planCode": {"type": "string"},
                "planYear": {"type": "string"},
                "serviceType": _SERVICE_TYPE_SCHEMA,
                "pharmacyNpi": {"type": "string"},
                "planDescription": {"type": "string"},
                "coverageDisplay": {"type": "string"},
                "formularyCode": {"type": "string"},
                "tierCode": {"type": "string"},
                "tierDescription": {"type": "string"},
                "NDC": {"type": "string"},
                "utilizationManagement": {"type": "object"},
                "planPricing": {"type": "object"},
                "pricingNote": {"type": "string"},
                "isBrandedDrug": {"type": "boolean"},
                "genericEquivalent": {"type": "object"},
                "brandEquivalent": {"type": "object"},
                "coverageSummary": {"type": "object"},
                "responseOptions": {"type": "array", "items": {"type": "object"}},
                "agent": {"type": "object"},
            },
        },
        "examples": [
            {
                "user": "Check coverage after drug and plan selection",
                "call": {
                    "tool": "check_drug_coverage",
                    "args": {
                        "drugId": "57844-0105-01",
                        "planCode": "EAKTQCCBR",
                        "year": "2026",
                        "serviceType": "U65",
                        "pharmacyNpi": "1596487235",
                    },
                },
            }
        ],
        "x-agent-hints": [
            "For O65, omit pharmacyNpi unless the server requires a configured default.",
            "Never call this with a drug name; use search_drugs first to resolve drugId.",
            "Never call this with a plan name; use get_plans first to resolve planCode.",
            "When session_context.pharmacyChangeRequested=true, never call this with previousPharmacyNpi or with a blank pharmacyNpi for U65.",
            "When session_context.pendingDrugNames is present, never call this with previousDrugId or any drugId that was not returned by search_drugs or selected from optionHistory.",
            "For U65 PA, tier, step therapy, quantity limit, and coverage-only questions, Python may inject U65_FALLBACK_PHARMACY_NPI so coverage can be checked without find_pharmacy.",
            "For U65 pricing or pharmacy comparison, pharmacyNpi must come from find_pharmacy option history or a previously confirmed user-selected pharmacy.",
        ],
        "x-display": {
            "coverage_fields": [
                "coverageDisplay",
                "tierDescription",
                "utilizationManagement",
                "planPricing",
                "pricingNote",
                "genericEquivalent",
                "brandEquivalent",
            ]
        },
    },
    "resolve_location": {
        "description": (
            "Convert a city/state location description into a user-confirmed 5-digit ZIP code. "
            "Use before find_pharmacy when the user gives a location but no ZIP."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["locationDescription"],
            "properties": {
                "locationDescription": {
                    "type": "string",
                    "minLength": 2,
                    "description": "City/state text from the user, for example Pelham AL or near Birmingham Alabama.",
                },
                "suggestedZipCode": {
                    "type": "string",
                    "pattern": "^\\d{5}$",
                    "description": "Optional suggested ZIP to ask the user to confirm.",
                },
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "locationDescription": {"type": "string"},
                "suggestedZipCode": {"type": "string"},
                "confirmationQuestion": {"type": "string"},
                "zipConfirmed": {"type": "boolean"},
                "agent": {"type": "object"},
            },
        },
        "examples": [
            {
                "user": "near Pelham Alabama",
                "call": {
                    "tool": "resolve_location",
                    "args": {"locationDescription": "Pelham Alabama", "suggestedZipCode": "35124"},
                },
            }
        ],
        "x-agent-hints": [
            "Call only when the user gave city/state/location text but no explicit 5-digit ZIP.",
            "Do not call in the same planning round as find_pharmacy; ask the confirmationQuestion first.",
            "If the user confirms the suggested ZIP later, call find_pharmacy with that ZIP.",
            "Skip for PA, tier, step therapy, quantity limit, and coverage-only U65 requests that do not require user pharmacy pricing.",
        ],
    },
}
