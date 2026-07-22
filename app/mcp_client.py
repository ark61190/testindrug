"""
MCP HTTP Client — Kong-aware, retry-equipped, correlation-ID-tagged.

ALL tool invocations in this agent flow through this single module.

Design:
  - One `MCPClient` singleton (accessed via `get_mcp_client()`).
  - Every request carries an `X-Correlation-Id` header for end-to-end tracing.
  - Kong-specific headers (api key, consumer group) are injected when
    `USE_KONG=true` via environment variables.
  - Exponential back-off retry on transient HTTP errors (5xx, connection).
  - Structured JSON logging on every call (tool name, latency, status).
  - Response normalisation: unwraps the MCP envelope
    `{"isError": false, "content": [{"type": "text", "text": "<json>"}]}`
    into a plain Python dict.

Environment variables consumed (see config.py and .env.example):
  USE_KONG            = true | false  (default: false)
  KONG_BASE_URL       = https://kong.example.com
  KONG_API_KEY        = <key injected as apikey header>
  MCP_BASE_URL        = http://localhost:8080  (direct, no Kong)
  MCP_TOOL_PATH       = /prime-drug-rest-api/mcp/tools/call   (default)
  MCP_REQUEST_TIMEOUT = 20   (seconds, default)
  MCP_MAX_RETRIES     = 3    (default)
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from functools import lru_cache
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.config import get_settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_RETRY_BACKOFF_FACTOR = 0.5
_RETRY_STATUS_CODES = (429, 500, 502, 503, 504)

_MCP_TOOLS_LIST_PATH = "/tools/list"
_MCP_TOOLS_CALL_PATH = "/tools/call"
# MCP Server URLs:
#   Direct : http://bclrsalappd1003:8080/prime-drug-rest-api/mcp
#   Kong   : https://apidev.bcbsal.org/prime-drug/mcp


def _tools_from_discovery_body(body: Any) -> list[dict[str, Any]]:
    if isinstance(body, dict):
        tools = body.get("tools", [])
    elif isinstance(body, list):
        tools = body
    else:
        tools = []
    return [tool for tool in tools if isinstance(tool, dict)]


# ---------------------------------------------------------------------------
# MCPClient
# ---------------------------------------------------------------------------

class MCPClient:
    """
    Thread-safe HTTP client for the Kong-exposed MCP tool endpoints.

    Usage::

        client = get_mcp_client()
        result = client.call_tool("search_drugs", {"name": "lipitor", "serviceType": "O65"})

    The returned ``result`` is always a plain dict parsed from the tool's
    JSON response body — never the MCP envelope.

    Raises:
        MCPToolError   : tool-level error (``isError: true`` in response)
        MCPNetworkError: unrecoverable HTTP / connection error
        MCPParseError  : response body could not be decoded
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        use_kong: bool | None = None,
        kong_api_key: str | None = None,
        kong_api_key_header: str | None = None,
    ) -> None:
        settings = get_settings()

        self._base_url     = (base_url or settings.tool_base_url).rstrip("/")
        self._timeout      = settings.mcp_request_timeout
        self._use_kong     = settings.use_kong if use_kong is None else use_kong
        self._kong_api_key = settings.kong_api_key if kong_api_key is None else kong_api_key
        self._kong_api_key_header = (
            settings.kong_api_key_header
            if kong_api_key_header is None
            else kong_api_key_header
        )

        self._session = self._build_session(settings.mcp_max_retries)
        self._tool_defs: list[dict[str, Any]] = []

        logger.info(
            "MCPClient initialised: base_url=%s  use_kong=%s  timeout=%s  retries=%s",
            self._base_url, self._use_kong, self._timeout, settings.mcp_max_retries,
        )

    # ------------------------------------------------------------------
    # Tool discovery
    # ------------------------------------------------------------------

    def discover_tools(self, force: bool = False) -> list[dict[str, Any]]:
        """Fetch /tools/list from the MCP server and cache the definitions."""
        if self._tool_defs and not force:
            return self._tool_defs

        url = f"{self._base_url}{_MCP_TOOLS_LIST_PATH}"
        cid = str(uuid.uuid4())
        headers = self._build_headers(cid)
        logger.info("[mcp_client] discovering tools from %s  cid=%s", url, cid)

        try:
            resp = self._session.get(url, headers=headers, timeout=self._timeout)
            resp.raise_for_status()
            body = resp.json()
        except Exception as exc:
            raise MCPNetworkError(f"Failed to discover MCP tools from {url}: {exc}") from exc

        self._tool_defs = _tools_from_discovery_body(body)
        logger.info(
            "[mcp_client] discovered %d tool(s): %s",
            len(self._tool_defs),
            [tool.get("name") for tool in self._tool_defs],
        )
        return self._tool_defs

    def tool_names(self) -> list[str]:
        return [t.get("name", "") for t in self.discover_tools()]

    def tool_definitions(self) -> list[dict[str, Any]]:
        return self.discover_tools()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Invoke an MCP tool through Kong (or directly) and return the
        unwrapped result dict.

        Args:
            tool_name     : MCP tool name, e.g. ``"search_drugs"``
            arguments     : tool argument dict (passed as ``arguments`` in payload)
            correlation_id: optional trace ID; auto-generated when not supplied

        Returns:
            Parsed JSON dict from the tool response (MCP envelope stripped).

        Raises:
            MCPToolError, MCPNetworkError, MCPParseError
        """
        cid = correlation_id or str(uuid.uuid4())
        url = f"{self._base_url}{_MCP_TOOLS_CALL_PATH}"
        payload = {"name": tool_name, "arguments": arguments}
        headers = self._build_headers(cid)

        logger.info(
            "[mcp_client] call tool=%s  cid=%s  url=%s  args=%s",
            tool_name, cid, url, arguments,
        )

        t0 = time.monotonic()
        try:
            response = self._session.post(
                url,
                json=payload,
                headers=headers,
                timeout=self._timeout,
            )
            elapsed_ms = round((time.monotonic() - t0) * 1000)

            logger.info(
                "[mcp_client] response tool=%s  status=%d  elapsed_ms=%d  cid=%s",
                tool_name, response.status_code, elapsed_ms, cid,
            )

            response.raise_for_status()
        except requests.HTTPError as exc:
            raise MCPNetworkError(
                f"HTTP {exc.response.status_code} calling tool '{tool_name}': {exc}"
            ) from exc
        except requests.ConnectionError as exc:
            raise MCPNetworkError(
                f"Connection error calling tool '{tool_name}': {exc}"
            ) from exc
        except requests.Timeout as exc:
            raise MCPNetworkError(
                f"Timeout calling tool '{tool_name}' after {self._timeout}s"
            ) from exc

        return self._unwrap_response(tool_name, response, cid)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_headers(self, correlation_id: str) -> dict[str, str]:
        headers = {
            "Content-Type":    "application/json",
            "Accept":          "application/json",
            "X-Correlation-Id": correlation_id,
        }
        if self._use_kong and self._kong_api_key:
            # Kong's key-auth plugin reads the ``apikey`` header by default.
            # Override KONG_API_KEY_HEADER in env if your Kong uses a different name.
            headers[self._kong_api_key_header] = self._kong_api_key
            logger.debug("[mcp_client] Kong api key header injected  cid=%s", correlation_id)
        return headers

    @staticmethod
    def _build_session(max_retries: int) -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total            = max_retries,
            backoff_factor   = _RETRY_BACKOFF_FACTOR,
            status_forcelist = _RETRY_STATUS_CODES,
            allowed_methods  = ["GET", "POST"],
            raise_on_status  = False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("http://",  adapter)
        session.mount("https://", adapter)
        return session

    @staticmethod
    def _unwrap_response(
        tool_name: str, response: requests.Response, cid: str
    ) -> dict[str, Any]:
        """
        Unwrap the MCP envelope::

            {
              "isError": false,
              "content": [{"type": "text", "text": "<json-string>"}]
            }

        Returns the parsed inner JSON dict.
        """
        envelope = _response_json(tool_name, response, cid)

        if envelope.get("isError"):
            error_text = _tool_error_text(envelope)
            logger.error(
                "[mcp_client] tool error tool=%s  cid=%s  error=%s",
                tool_name, cid, error_text,
            )
            raise MCPToolError(f"Tool '{tool_name}' returned error: {error_text}")

        result = _parse_tool_result(tool_name, envelope, cid)

        logger.debug(
            "[mcp_client] parsed result tool=%s  keys=%s  cid=%s",
            tool_name, list(result.keys()), cid,
        )
        return result


def _response_json(tool_name: str, response: requests.Response, cid: str) -> dict[str, Any]:
    try:
        envelope = response.json()
    except Exception as exc:
        raise MCPParseError(
            f"Non-JSON response from tool '{tool_name}'  cid={cid}: {exc}"
        ) from exc

    if not isinstance(envelope, dict):
        raise MCPParseError(
            f"Unexpected MCP response shape for tool '{tool_name}'  cid={cid}"
        )
    return envelope


def _tool_error_text(envelope: dict[str, Any]) -> str:
    raw_error = _first_content_text(envelope, default="Unknown MCP error")
    if isinstance(raw_error, dict):
        return str(raw_error.get("message") or json.dumps(raw_error))

    error_text = str(raw_error)
    try:
        parsed_error = json.loads(error_text)
    except json.JSONDecodeError:
        return error_text

    if isinstance(parsed_error, dict) and parsed_error.get("message"):
        return str(parsed_error["message"])
    return error_text


def _parse_tool_result(
    tool_name: str,
    envelope: dict[str, Any],
    cid: str,
) -> dict[str, Any]:
    raw_text = _first_content_text(envelope)
    if not raw_text:
        raise MCPParseError(
            f"Empty text field in MCP response for tool '{tool_name}'  cid={cid}"
        )

    if isinstance(raw_text, dict):
        return raw_text

    try:
        result = json.loads(str(raw_text))
    except json.JSONDecodeError as exc:
        raise MCPParseError(
            f"Could not parse JSON from tool '{tool_name}' response  cid={cid}: {exc}"
        ) from exc

    if not isinstance(result, dict):
        raise MCPParseError(
            f"Parsed non-object JSON from tool '{tool_name}' response  cid={cid}"
        )
    return result


def _first_content_text(envelope: dict[str, Any], *, default: Any = "") -> Any:
    content = envelope.get("content") or []
    if not content:
        return default
    first_entry = content[0]
    if not isinstance(first_entry, dict):
        return default
    return first_entry.get("text", default)


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class MCPError(Exception):
    """Base class for all MCP client errors."""


class MCPToolError(MCPError):
    """The MCP server returned isError=true (tool-level business error)."""


class MCPNetworkError(MCPError):
    """Unrecoverable HTTP / connection / timeout error."""


class MCPParseError(MCPError):
    """Response body could not be decoded or unwrapped."""


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_mcp_client() -> MCPClient:
    """Return the process-level MCPClient singleton."""
    return MCPClient()
