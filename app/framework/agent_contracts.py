"""Typed contracts shared by agent runtimes and domain implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class AgentTurn:
    message: str
    session_context: dict[str, Any]
    memory: dict[str, Any]
    retrieved_context: list[dict[str, Any]]
    correlation_id: str | None = None
    tool_results: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ToolLoopResult:
    selected_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_errors: list[str] = field(default_factory=list)
    plan_history: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ResponseDraft:
    answer: str
    suggested_next_steps: str
    response_options: list[dict[str, Any]]
    ui_state: str
    metadata: dict[str, Any]


class AgentDomainPolicy(Protocol):
    """Domain extension point for reusable agent runtime mechanics."""

    contract_version: str

    def prepare_session_context(self, session_context: dict[str, Any]) -> dict[str, Any]:
        ...

    def plain_context_json(
        self,
        *,
        message: str,
        session_context: dict[str, Any],
        memory: dict[str, Any],
        retrieved_context: list[dict[str, Any]],
        tool_results: list[dict[str, Any]],
    ) -> str:
        ...

    def compact_tool_results(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ...

    def merge_tool_results_into_context(
        self,
        session_context: dict[str, Any],
        results: list[dict[str, Any]],
    ) -> None:
        ...

    def response_options_from_tool_results(
        self,
        results: list[dict[str, Any]],
        session_context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        ...

    def merge_response_options(
        self,
        session_context: dict[str, Any],
        options: list[dict[str, Any]],
    ) -> None:
        ...

    def ui_state_from_tool_results(self, results: list[dict[str, Any]]) -> str | None:
        ...

    def citations_from_retrieval(
        self,
        retrieved_context: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        ...

    def fallback_answer(
        self,
        plan_history: list[dict[str, Any]],
        tool_results: list[dict[str, Any]],
    ) -> str:
        ...

    def latest_tool_value(self, key: str, tool_results: list[dict[str, Any]]) -> Any:
        ...

    def latest_tool_path(
        self,
        tool_name: str,
        path: list[str],
        tool_results: list[dict[str, Any]],
    ) -> Any:
        ...
