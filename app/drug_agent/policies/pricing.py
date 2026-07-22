"""Pricing policy for U65/O65 flows."""

from __future__ import annotations


def pricing_requested(intent: str | None) -> bool:
    return intent in {"pricing", "coverage_and_pricing"}


def is_o65_pricing_unsupported(intent: str | None, service_type: str | None) -> bool:
    return pricing_requested(intent) and str(service_type or "").upper() == "O65"


def o65_pricing_message(drug_names: list[str] | None = None) -> str:
    drug_text = ", ".join(drug_names or []) or "that drug"
    return (
        f"Your O65 coverage service can confirm whether {drug_text} is covered "
        "and show its tier and restrictions, but it does not provide member pricing."
    )

