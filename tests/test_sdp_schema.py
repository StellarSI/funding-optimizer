"""Tests for the SDP payload schema (issue #55)."""

from __future__ import annotations

from typing import cast

import pytest

from funding_optimizer.sdp.schema import (
    SDP_SCHEMA_VERSION,
    DisbursementPayload,
    DisbursementRow,
    SDPSchemaError,
    parse_payload,
)


def row() -> dict[str, object]:
    return {
        "recipient_id": "recipient-1",
        "asset_code": "usdc",
        "asset_issuer": "GISSUER",
        "amount": 100.5,
        "program_id": "cash-ng",
        "memo": " round-1 ",
    }


def test_payload_validates_and_normalizes() -> None:
    payload = parse_payload({"version": SDP_SCHEMA_VERSION, "rows": [row()]})
    assert payload.rows[0].asset_code == "USDC"
    assert payload.rows[0].memo == "round-1"
    assert payload.rows[0].amount == pytest.approx(100.5)
    document = payload.as_dict()
    assert document["version"] == 1
    rows = cast(list[dict[str, object]], document["rows"])
    assert rows[0]["program_id"] == "cash-ng"


def test_required_fields_and_asset_codes_are_enforced() -> None:
    with pytest.raises(SDPSchemaError, match="recipient_id"):
        DisbursementRow("", "USDC", 1, "p")
    with pytest.raises(SDPSchemaError, match="asset_code"):
        DisbursementRow("r", "BAD-CODE", 1, "p")
    with pytest.raises(SDPSchemaError, match="positive"):
        DisbursementRow("r", "USDC", 0, "p")


def test_pii_and_unsupported_versions_are_rejected() -> None:
    with pytest.raises(SDPSchemaError, match="secret"):
        parse_payload({"rows": [{**row(), "secret": "x"}]})
    with pytest.raises(SDPSchemaError, match="version"):
        DisbursementPayload(version=99)
    with pytest.raises(SDPSchemaError, match="version"):
        parse_payload({"version": 99, "rows": []})
    with pytest.raises(SDPSchemaError, match="rows"):
        parse_payload({"rows": "not-a-list"})


def test_empty_payload_is_valid() -> None:
    payload = parse_payload({"rows": []})
    assert payload.rows == ()
