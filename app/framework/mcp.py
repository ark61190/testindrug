"""Framework MCP boundary.

The framework exposes MCP capabilities through this module. The existing
`app.tools.registry` module remains as a compatibility import for older tests
and local scripts.
"""

from __future__ import annotations

from app.tools.registry import ToolCapability, ToolHealth, ToolRegistry

__all__ = ["ToolCapability", "ToolHealth", "ToolRegistry"]

