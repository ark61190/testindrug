"""
Pydantic v2 request / response schemas for all FastAPI endpoints.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ToolInvokeRequest(BaseModel):
    name: str = Field(..., description="Tool name (must exist in registry)")
    arguments: dict[str, Any] = Field(default_factory=dict)
