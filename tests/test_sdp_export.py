"""Tests for SDP-ready CSV export (issue #56)."""

from __future__ import annotations

import csv
import io

import pytest

from funding_optimizer.sdp.export import (
    SDP_CSV_COLUMNS,
    SDPExportError,
    export_sdp_csv,
    validate_before_export,
)


def line(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "recipient_id": "recipient-1",
        "asset_code": "usdc",
        "asset_issuer": "GISSUER",
        "amount": 100.5,
        "program_id": "cash-ng",
        "memo": " round-1 ",
    }
    row.update(overrides)
    return row


def test_csv_export_is_stable_and_validated() -> None:
    text = export_sdp_csv([line()])
    assert text == export_sdp_csv([line()])
    rows = list(csv.DictReader(io.StringIO(text)))
    assert tuple(rows[0].keys()) == SDP_CSV_COLUMNS
    assert rows[0]["asset_code"] == "USDC"
    assert rows[0]["amount"] == "100.5"
    assert rows[0]["memo"] == "round-1"
    assert validate_before_export([line()]) == []


def test_export_rejects_invalid_rows_before_writing() -> None:
    with pytest.raises(SDPExportError, match="asset_code"):
        export_sdp_csv([line(asset_code="BAD-CODE")])
    with pytest.raises(SDPExportError, match="amount"):
        export_sdp_csv([line(amount=0)])
    with pytest.raises(SDPExportError, match="secret"):
        export_sdp_csv([line(secret="x")])
    errors = validate_before_export([line(amount=-1), line(recipient_id=" ")])
    assert len(errors) == 2
    assert all(error.row in (0, 1) for error in errors)
    assert all(error.field == "row" for error in errors)


def test_export_validates_input_shape() -> None:
    with pytest.raises(SDPExportError):
        export_sdp_csv("not-a-sequence")  # type: ignore[arg-type]
    with pytest.raises(SDPExportError):
        export_sdp_csv(["not-a-mapping"])  # type: ignore[list-item]
