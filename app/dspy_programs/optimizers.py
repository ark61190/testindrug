"""DSPy optimizer factories.

Actual compilation should run offline against curated formulary examples and
persist compiled artifacts for production startup.
"""

from __future__ import annotations

from typing import Any

import dspy


def bootstrap_few_shot_optimizer(metric: Any | None = None):
    return dspy.BootstrapFewShot(metric=metric)


def compile_program(program: dspy.Module, *, trainset: list[Any], metric: Any | None = None) -> dspy.Module:
    optimizer = bootstrap_few_shot_optimizer(metric=metric)
    return optimizer.compile(program, trainset=trainset)

