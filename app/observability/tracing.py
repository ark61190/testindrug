"""Lightweight trace context used across API, agent, LLM, and tool layers."""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TraceEvent:
    """One structured event in an agent turn trace."""

    name: str
    elapsed_ms: int
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceContext:
    """Per-request trace container."""

    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str | None = None
    user_id: str | None = None
    events: list[TraceEvent] = field(default_factory=list)

    def add_event(self, name: str, elapsed_ms: int, **attributes: Any) -> None:
        self.events.append(TraceEvent(name=name, elapsed_ms=elapsed_ms, attributes=attributes))


class AgentTracer:
    """
    Minimal tracer with optional LangSmith-aware logging hooks.

    This does not require LangSmith at import time. When LANGSMITH_TRACING=true,
    the trace id is included in logs so LangChain/LangSmith integrations can
    correlate the same request if configured by the deployment.
    """

    def __init__(self) -> None:
        self.langsmith_enabled = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"

    def start_trace(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        trace_id: str | None = None,
    ) -> TraceContext:
        ctx = TraceContext(trace_id=trace_id or str(uuid.uuid4()), session_id=session_id, user_id=user_id)
        logger.info("[trace] start trace_id=%s session_id=%s", ctx.trace_id, session_id)
        return ctx

    @contextmanager
    def span(self, trace: TraceContext, name: str, **attributes: Any) -> Iterator[None]:
        started = time.monotonic()
        try:
            yield
            elapsed_ms = round((time.monotonic() - started) * 1000)
            trace.add_event(name, elapsed_ms, status="ok", **attributes)
            logger.info("[trace] span=%s status=ok elapsed_ms=%d trace_id=%s", name, elapsed_ms, trace.trace_id)
        except Exception as exc:
            elapsed_ms = round((time.monotonic() - started) * 1000)
            trace.add_event(name, elapsed_ms, status="error", error=str(exc), **attributes)
            logger.warning(
                "[trace] span=%s status=error elapsed_ms=%d trace_id=%s error=%s",
                name,
                elapsed_ms,
                trace.trace_id,
                exc,
            )
            raise


_TRACER = AgentTracer()


def get_tracer() -> AgentTracer:
    """Return the process-level tracer."""

    return _TRACER

