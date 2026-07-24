from __future__ import annotations

import asyncio
import copy
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class _SessionEntry:
    state: dict[str, Any]
    expires_at: float


class InMemorySessionStore:
    """Ephemeral, process-local session storage keyed only by session_id.

    Nothing is persisted to a database, file, checkpoint backend, or parent
    orchestrator. Sessions disappear when cleared, when their TTL expires, or
    when the subagent process restarts.
    """

    def __init__(self, ttl_seconds: int = 1800, max_sessions: int = 10_000):
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be at least 1")
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._data: dict[str, _SessionEntry] = {}
        self._lock = asyncio.Lock()

    async def load(self, session_id: str) -> dict[str, Any]:
        self._validate_session_id(session_id)
        async with self._lock:
            self._purge_expired()
            entry = self._data.get(session_id)
            if entry is None:
                return {}
            entry.expires_at = time.monotonic() + self.ttl_seconds
            return copy.deepcopy(entry.state)

    async def save(self, session_id: str, state: dict[str, Any]) -> None:
        self._validate_session_id(session_id)
        async with self._lock:
            self._purge_expired()
            if session_id not in self._data and len(self._data) >= self.max_sessions:
                oldest = min(self._data, key=lambda key: self._data[key].expires_at)
                self._data.pop(oldest, None)
            self._data[session_id] = _SessionEntry(
                state=copy.deepcopy(state),
                expires_at=time.monotonic() + self.ttl_seconds,
            )

    async def clear(self, session_id: str) -> None:
        self._validate_session_id(session_id)
        async with self._lock:
            self._data.pop(session_id, None)

    async def contains(self, session_id: str) -> bool:
        self._validate_session_id(session_id)
        async with self._lock:
            self._purge_expired()
            return session_id in self._data

    def _purge_expired(self) -> None:
        now = time.monotonic()
        expired = [key for key, entry in self._data.items() if entry.expires_at <= now]
        for key in expired:
            self._data.pop(key, None)

    @staticmethod
    def _validate_session_id(session_id: str) -> None:
        if not session_id or not session_id.strip():
            raise ValueError("session_id is required")
        if len(session_id) > 128:
            raise ValueError("session_id must be 128 characters or fewer")
