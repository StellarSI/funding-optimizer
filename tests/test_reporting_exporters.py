"""Tests for CSV/JSON impact report exports (issue #49)."""

from __future__ import annotations

import csv
import io
import json
from typing import ClassVar, cast

import pytest

from funding_optimizer.reporting.exporters import (
    ALLOCATION_COLUMNS,
    EXPORT_FORMAT_VERSION,
    ExportError,
    export_csv,
    export_json,
)
from funding_optimizer.reporting.schema import ImpactReport, parse_report


def report() -> ImpactReport:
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


def test_json_export_is_stable_and_preserves_provenance() -> None:
    first = export_json(report())
    second = export_json(report())
    assert first == second

    document = json.loads(first)
    assert document["format_version"] == EXPORT_FORMAT_VERSION
    assert document["report_id"] == "impact-2026"
    assert document["fingerprint"] == report().fingerprint()
    assert document["provenance"]["source"] == "on-chain"
    assert document["model_versions"]["forecast"] == "v2.1"
    assert document["units"]["amount"] == "asset units"
    assert document["allocations"][0]["evidence"] == ["hash-a", "hash-b"]


def test_csv_export_has_stable_columns_and_comments() -> None:
    text = export_csv(report())
    rows = list(csv.reader(io.StringIO(text)))
    comments = [row[0] for row in rows if row[0].startswith("#")]
    assert any(row.startswith(f"# format_version={EXPORT_FORMAT_VERSION}") for row in comments)
    assert any(row.startswith("# provenance.source=on-chain") for row in comments)
    assert any(row.startswith("# model_versions.forecast=v2.1") for row in comments)
    assert tuple(rows[-2]) == ALLOCATION_COLUMNS
    assert tuple(rows[-1]) == ("USDC", "cash-ng", "100000.0", "hash-a|hash-b")


def test_exports_reject_unsafe_reports() -> None:
    unsafe = report()
    object.__setattr__(unsafe, "assumptions", {"email": "a@example.com"})
    with pytest.raises(ExportError):
        export_json(unsafe)
    with pytest.raises(ExportError):
        export_csv("not-a-report")  # type: ignore[arg-type]

    # A report whose as_dict() exposes a malformed allocation line must fail
    # in the exporter with a clear error.
    class BrokenReport:
        id: ClassVar[str] = "broken"
        version: ClassVar[int] = 1
        budget: ClassVar[dict[str, float]] = {}
        allocations: ClassVar[tuple[str, ...]] = ("not-a-mapping",)
        assumptions: ClassVar[dict[str, object]] = {}
        model_versions: ClassVar[dict[str, str]] = {}
        provenance: ClassVar[dict[str, object]] = {}

        def fingerprint(self) -> str:
            return "fp"

        def as_dict(self) -> dict[str, object]:
            return {"allocations": ("not-a-mapping",)}

    with pytest.raises(ExportError):
        export_json(BrokenReport())


def test_export_document_is_safe_for_nested_provenance() -> None:
    document = json.loads(export_json(report()))
    provenance = cast(dict[str, object], document["provenance"])
    assert "secret" not in provenance
