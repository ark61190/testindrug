"""Central agent orchestrator for formulary chat turns."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.agent.agentic_workflow import get_agentic_workflow
from app.knowledge.retrieval import KnowledgeRetriever, get_knowledge_retriever
from app.memory.store import MemoryStore, get_memory_store
from app.observability.tracing import AgentTracer, TraceContext, get_tracer

logger = logging.getLogger(__name__)


class WorkflowInvoker(Protocol):
    def invoke(self, initial_state: dict[str, Any]) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class AgentTurnRequest:
    """Stable sub-agent request contract."""

    message: str
    initial_state: dict[str, Any]
    session_id: str | None = None
    user_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentTurnResult:
    """Stable sub-agent response contract."""

    final_state: dict[str, Any]
    trace: TraceContext
    retrieved_context: list[dict[str, Any]] = field(default_factory=list)

    @property
    def answer(self) -> str:
        return str(self.final_state.get("answer") or "")


class AgentOrchestrator:
    """
    Production-facing orchestrator boundary.

    DSPy owns reasoning and MCP tool planning behind this boundary. API code
    should call this class rather than invoking workflow or tool functions.
    """

    def __init__(
        self,
        *,
        workflow: WorkflowInvoker | None = None,
        memory_store: MemoryStore | None = None,
        retriever: KnowledgeRetriever | None = None,
        tracer: AgentTracer | None = None,
    ) -> None:
        self.workflow = workflow or get_agentic_workflow()
        self.memory_store = memory_store or get_memory_store()
        self.retriever = retriever or get_knowledge_retriever()
        self.tracer = tracer or get_tracer()

    def handle_turn(self, request: AgentTurnRequest) -> AgentTurnResult:
        trace = self.tracer.start_trace(session_id=request.session_id, user_id=request.user_id)
        session_id = request.session_id or trace.trace_id
        initial_state = dict(request.initial_state)
        initial_state["_correlation_id"] = trace.trace_id

        with self.tracer.span(trace, "memory.load"):
            initial_state["memory"] = self._memory_payload(session_id)

        with self.tracer.span(trace, "knowledge.retrieve"):
            initial_state["retrieved_context"] = self._retrieval_payload(
                request.message,
                session_context=initial_state.get("session_context", {}),
            )

        self._append_memory_message(session_id, "user", request.message, trace.trace_id)

        with self.tracer.span(trace, "agent.workflow"):
            final_state = self.workflow.invoke(initial_state)

        answer = str(final_state.get("answer") or "")
        if answer:
            self._append_memory_message(session_id, "assistant", answer, trace.trace_id)

        semantic_updates = _semantic_updates_from_state(final_state)
        if semantic_updates:
            with self.tracer.span(trace, "memory.semantic_update"):
                self.memory_store.update_semantic(session_id, semantic_updates)

        final_state["_trace_id"] = trace.trace_id
        final_state["_trace_events"] = _trace_events_payload(trace)
        logger.info("[agent] turn complete trace_id=%s answer_len=%d", trace.trace_id, len(answer))
        return AgentTurnResult(
            final_state=final_state,
            trace=trace,
            retrieved_context=initial_state.get("retrieved_context", []),
        )

    def _memory_payload(self, session_id: str) -> dict[str, Any]:
        memory = self.memory_store.load(session_id)
        return {
            "conversation": [
                {"role": msg.role, "content": msg.content, "timestamp": msg.timestamp}
                for msg in memory.conversation[-12:]
            ],
            "semantic": memory.semantic,
        }

    def _retrieval_payload(
        self,
        message: str,
        *,
        session_context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        retrieved = self.retriever.retrieve(
            message,
            session_context=session_context,
            limit=5,
        )
        return [
            {
                "text": item.text,
                "source": item.source,
                "score": item.score,
                "citation": item.citation,
                "metadata": item.metadata,
            }
            for item in retrieved
        ]

    def _append_memory_message(
        self,
        session_id: str,
        role: str,
        content: str,
        trace_id: str,
    ) -> None:
        self.memory_store.append_message(
            session_id,
            role=role,
            content=content,
            metadata={"trace_id": trace_id},
        )


def _semantic_updates_from_state(final_state: dict[str, Any]) -> dict[str, Any]:
    ctx = final_state.get("session_context") or {}
    updates: dict[str, Any] = {}
    for key in ("serviceType", "drugName", "planDescription", "pharmacyNpi"):
        if ctx.get(key):
            updates[key] = ctx[key]
    return updates


def _trace_events_payload(trace: TraceContext) -> list[dict[str, Any]]:
    return [
        {"name": event.name, "elapsed_ms": event.elapsed_ms, "attributes": event.attributes}
        for event in trace.events
    ]
