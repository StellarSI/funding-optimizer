"""Tests for the impact report schema (issue #47)."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest

from funding_optimizer.reporting.schema import (
    ReportValidationError,
    parse_report,
    validate_report_document,
)


def report_input() -> dict[str, object]:
    return {
        "version": 1,
        "id": "impact-2026",
        "title": "2026 Impact Report",
        "budgets": {"USDC": 150_000, "XLM": 40_000_000},
        "allocations": [
            {
                "asset": "USDC",
                "program": "cash-ng",
                "amount": 100_000,
                "evidence": ["hash-a", "hash-b"],
            },
            {"asset": "XLM", "program": "edu-ke", "amount": 40_000_000},
        ],
        "assumptions": {"cashout_rate": 0.82, "horizon": "testnet"},
        "model_versions": {"forecast": "v2.1", "optimizer": "v1.4"},
        "provenance": {"source": "on-chain", "window": "2026-01"},
    }


def test_parse_report_happy_path() -> None:
    report = parse_report(report_input())

    assert report.version == 1
    assert report.id == "impact-2026"
    assert report.budget.assets == ("USDC", "XLM")
    assert report.allocations[0].evidence == ("hash-a", "hash-b")
    assert report.assumptions["cashout_rate"] == pytest.approx(0.82)
    assert report.model_versions["forecast"] == "v2.1"
    assert report.provenance["source"] == "on-chain"
    assert len(report.fingerprint()) == 64

    as_dict = report.as_dict()
    budgets = cast(dict[str, float], as_dict["budgets"])
    assert budgets == {"USDC": 150_000, "XLM": 40_000_000}
    allocations = cast(list[dict[str, object]], as_dict["allocations"])
    assert allocations[0]["evidence"] == ["hash-a", "hash-b"]


def test_fingerprint_is_deterministic() -> None:
    assert parse_report(report_input()).fingerprint() == parse_report(report_input()).fingerprint()


def test_validation_alias_matches_parse() -> None:
    assert validate_report_document(report_input()) == parse_report(report_input())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: raw.update(version=99),
        lambda raw: raw.update(id=" "),
        lambda raw: raw.update(budgets={}),
        lambda raw: raw.update(allocations="not-a-list"),
        lambda raw: raw.update(provenance={"secret": "must-not-export"}),
        lambda raw: raw.update(assumptions={"email": "a@example.com"}),
        lambda raw: raw.update(model_versions={"forecast": 1}),
    ],
)
def test_invalid_or_unsafe_documents_raise(mutate: Callable[[dict[str, object]], None]) -> None:
    raw = report_input()
    mutate(raw)
    with pytest.raises(ReportValidationError):
        parse_report(raw)


def test_negative_allocation_raises() -> None:
    raw = report_input()
    allocations = cast(list[dict[str, object]], raw["allocations"])
    allocations[0]["amount"] = -1
    with pytest.raises(ReportValidationError):
        parse_report(raw)


def test_non_mapping_input_raises() -> None:
    with pytest.raises(ReportValidationError):
        parse_report("not-a-report")  # type: ignore[arg-type]
