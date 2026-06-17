"""Memory store abstractions for conversation, semantic, and long-term memory."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Protocol


@dataclass(frozen=True)
class ConversationMessage:
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemorySnapshot:
    session_id: str
    conversation: list[ConversationMessage] = field(default_factory=list)
    semantic: dict[str, Any] = field(default_factory=dict)
    long_term: dict[str, Any] = field(default_factory=dict)


class MemoryStore(Protocol):
    """Interface for pluggable memory backends."""

    def load(self, session_id: str) -> MemorySnapshot:
        ...

    def append_message(
        self,
        session_id: str,
        *,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        ...

    def update_semantic(self, session_id: str, values: dict[str, Any]) -> None:
        ...


class InMemoryMemoryStore:
    """
    Thread-safe in-process memory implementation.

    Production deployments should replace this with Redis, DynamoDB, or another
    durable backend. The interface keeps that swap isolated from the agent.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._snapshots: dict[str, MemorySnapshot] = {}

    def load(self, session_id: str) -> MemorySnapshot:
        with self._lock:
            snapshot = self._snapshots.setdefault(session_id, MemorySnapshot(session_id=session_id))
            return MemorySnapshot(
                session_id=snapshot.session_id,
                conversation=list(snapshot.conversation),
                semantic=dict(snapshot.semantic),
                long_term=dict(snapshot.long_term),
            )

    def append_message(
        self,
        session_id: str,
        *,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            snapshot = self._snapshots.setdefault(session_id, MemorySnapshot(session_id=session_id))
            snapshot.conversation.append(
                ConversationMessage(role=role, content=content, metadata=metadata or {})
            )

    def update_semantic(self, session_id: str, values: dict[str, Any]) -> None:
        with self._lock:
            snapshot = self._snapshots.setdefault(session_id, MemorySnapshot(session_id=session_id))
            snapshot.semantic.update(values)


_MEMORY_STORE = InMemoryMemoryStore()


def get_memory_store() -> MemoryStore:
    return _MEMORY_STORE

