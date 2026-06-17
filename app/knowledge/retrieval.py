"""RAG interfaces used by the agent orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class RetrievedContext:
    text: str
    source: str
    score: float | None = None
    citation: str | None = None
    metadata: dict = field(default_factory=dict)


class KnowledgeRetriever(Protocol):
    def retrieve(self, query: str, *, session_context: dict | None = None, limit: int = 5) -> list[RetrievedContext]:
        ...


class NoOpKnowledgeRetriever:
    """Default retriever until vector search is wired in."""

    def retrieve(self, query: str, *, session_context: dict | None = None, limit: int = 5) -> list[RetrievedContext]:
        return []


_RETRIEVER = NoOpKnowledgeRetriever()


def get_knowledge_retriever() -> KnowledgeRetriever:
    return _RETRIEVER

