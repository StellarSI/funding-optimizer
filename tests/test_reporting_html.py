"""Tests for standalone HTML impact reports (issue #50)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pytest

from funding_optimizer.models import Budget
from funding_optimizer.reporting.html import HtmlExportError, render_html
from funding_optimizer.reporting.schema import parse_report


def report() -> object:
    return parse_report(
        {
            "version": 1,
            "id": "impact-2026",
            "title": "2026 Impact",
            "budgets": {"USDC": 150_000},
            "allocations": [
                {
                    "asset": "USDC",
                    "program": "cash-ng",
                    "amount": 100_000,
                    "evidence": ["hash-a", "hash-b"],
                }
            ],
            "assumptions": {"cashout_rate": 0.8},
            "model_versions": {"forecast": "v2.1"},
            "provenance": {"source": "on-chain", "window": "2026-01"},
        }
    )


def test_html_report_is_standalone_and_deterministic() -> None:
    first = render_html(report())
    assert first == render_html(report())
    assert first.startswith("<!doctype html>")
    assert "<style>" in first
    assert "http://" not in first and "https://" not in first
    assert "Impact report impact-2026" in first
    assert "cash-ng" in first
    assert "hash-a, hash-b" in first
    assert "Fingerprint: <code>" in first


def test_html_escapes_content() -> None:
    @dataclass(frozen=True)
    class Stub:
        id: str = "<script>alert(1)</script>"
        version: int = 1
        budget: Mapping[str, float] = None  # type: ignore[assignment]
        allocations: Sequence[object] = ()  # type: ignore[assignment]
        assumptions: Mapping[str, object] = None  # type: ignore[assignment]
        model_versions: Mapping[str, str] = None  # type: ignore[assignment]
        provenance: Mapping[str, object] = None  # type: ignore[assignment]

        def __post_init__(self) -> None:
            for field in ("budget", "assumptions", "model_versions", "provenance"):
                object.__setattr__(self, field, {})

        def fingerprint(self) -> str:
            return "fp"

    output = render_html(Stub())
    assert "<script>" not in output
    assert "&lt;script&gt;" in output


def test_html_rejects_unsafe_or_invalid_reports() -> None:
    with pytest.raises(HtmlExportError):
        render_html("not-a-report")  # type: ignore[arg-type]

    source = report()
    object.__setattr__(source, "provenance", {"email": "a@example.com"})
    with pytest.raises(HtmlExportError):
        render_html(source)


def test_html_uses_budget_value_objects() -> None:
    @dataclass(frozen=True)
    class Stub:
        id: str = "report"
        version: int = 1
        budget: Budget = None  # type: ignore[assignment]
        allocations: Sequence[object] = ()  # type: ignore[assignment]
        assumptions: Mapping[str, object] = None  # type: ignore[assignment]
        model_versions: Mapping[str, str] = None  # type: ignore[assignment]
        provenance: Mapping[str, object] = None  # type: ignore[assignment]

        def __post_init__(self) -> None:
            object.__setattr__(self, "budget", Budget(total=10_000, asset="USDC"))
            for field in ("assumptions", "model_versions", "provenance"):
                object.__setattr__(self, field, {})

        def fingerprint(self) -> str:
            return "fp"

    output = render_html(Stub(), title="Custom title")
    assert "Custom title" in output
    assert "USDC" in output
