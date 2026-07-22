"""Session-scoped context owned by the drug coverage subagent."""

from __future__ import annotations

from copy import deepcopy
from threading import RLock
from typing import Any

_LOCK = RLock()
_SESSION_CONTEXTS: dict[str, dict[str, Any]] = {}


def load_session_context(session_id: str) -> dict[str, Any]:
    with _LOCK:
        return deepcopy(_SESSION_CONTEXTS.get(session_id, {}))


def save_session_context(session_id: str, session_context: dict[str, Any]) -> None:
    if not session_id:
        return
    with _LOCK:
        _SESSION_CONTEXTS[session_id] = deepcopy(session_context)


def clear_session_context(session_id: str) -> None:
    with _LOCK:
        _SESSION_CONTEXTS.pop(session_id, None)


def reset_session_context_store() -> None:
    with _LOCK:
        _SESSION_CONTEXTS.clear()
