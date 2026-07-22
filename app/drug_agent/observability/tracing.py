"""Small trace helpers used by the LangGraph wrapper."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def record_graph_step(
    state: dict[str, Any],
    step_name: str,
    *,
    attributes: dict[str, Any] | None = None,
) -> list[str]:
    steps = list(state.get("graph_steps") or [])
    steps.append(step_name)
    if attributes:
        logger.debug("[drug_agent.graph] step=%s attributes=%s", step_name, attributes)
    else:
        logger.debug("[drug_agent.graph] step=%s", step_name)
    return steps

