"""Tests for SDP pre-export validation (issue #57)."""

from __future__ import annotations

import pytest

from funding_optimizer.sdp.validate import (
    ValidationReportError,
    duplicate_key,
    validate_rows,
)


def row(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "recipient_id": "recipient-1",
        "asset_code": "usdc",
        "amount": 100,
        "program_id": "cash-ng",
    }
    value.update(overrides)
    return value


def test_valid_rows_produce_a_clean_report() -> None:
    report = validate_rows([row()])
    assert report.valid is True
    assert report.rows == 1
    assert report.errors == ()
    assert report.duplicates == ()
    assert duplicate_key(row()) == "recipient-1:USDC:cash-ng"


def test_field_level_errors_are_reported() -> None:
    report = validate_rows([row(asset_code="BAD-CODE", amount=0, secret="x")])
    assert report.valid is False
    fields = {error.field for error in report.errors}
    assert {"asset_code", "amount", "secret"}.issubset(fields)
    assert all(error.row == 0 for error in report.errors)
    assert report.as_dict()["valid"] is False


def test_missing_required_fields_and_bad_rows() -> None:
    report = validate_rows([{"recipient_id": "r"}, "not-a-mapping"])  # type: ignore[list-item]
    assert report.valid is False
    assert any(error.field == "asset_code" for error in report.errors)
    assert any(error.field == "amount" for error in report.errors)
    assert any(error.field == "row" for error in report.errors)


def test_duplicate_rows_are_detected() -> None:
    report = validate_rows([row(), row()])
    assert report.valid is False
    assert report.duplicates == ("recipient-1:USDC:cash-ng",)


def test_invalid_input_raises() -> None:
    with pytest.raises(ValidationReportError):
        validate_rows("not-a-sequence")  # type: ignore[arg-type]
