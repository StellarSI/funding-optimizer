"""Export allocation plans as SDP-ready CSV (issue #56).

The optimizer is a producer only: it validates and writes a CSV that an SDP
operator can import, and never signs or submits a payment. Row validation
runs before any output is produced.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from funding_optimizer.models import validate_asset_code

SDP_CSV_COLUMNS = (
    "recipient_id",
    "asset_code",
    "asset_issuer",
    "amount",
    "program_id",
    "memo",
)
FORBIDDEN_FIELDS = frozenset(
    {"secret", "password", "private_key", "api_key", "token", "ssn", "email", "phone"}
)


class SDPExportError(ValueError):
    """Raised when an allocation plan cannot be exported safely."""


@dataclass(frozen=True)
class ExportErrorDetail:
    """One field-level export error."""

    row: int
    field: str
    message: str

    def as_dict(self) -> dict[str, object]:
        return {"row": self.row, "field": self.field, "message": self.message}


class AllocationLike(Protocol):
    """Read-only allocation shape accepted by the exporter."""

    @property
    def program(self) -> str: ...

    @property
    def asset(self) -> str: ...

    @property
    def amount(self) -> float: ...


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SDPExportError(f"{label} must be a non-empty string")
    return value.strip()


def _normalize_row(raw: Mapping[str, object], index: int) -> dict[str, str | float]:
    if not isinstance(raw, Mapping):
        raise SDPExportError(f"row {index} must be a mapping")
    for forbidden in FORBIDDEN_FIELDS:
        if forbidden in raw:
            raise SDPExportError(f"row {index} must not contain {forbidden!r}")
    try:
        raw_asset = raw.get("asset_code", "")
        asset = validate_asset_code(raw_asset if isinstance(raw_asset, str) else "")
    except (TypeError, ValueError) as exc:
        raise SDPExportError(f"row {index}.asset_code: {exc}") from exc
    amount = raw.get("amount")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount <= 0:
        raise SDPExportError(f"row {index}.amount must be a positive number")
    recipient = _text(raw.get("recipient_id", ""), f"row {index}.recipient_id")
    program = _text(raw.get("program_id", ""), f"row {index}.program_id")
    memo = raw.get("memo")
    if memo is not None and not isinstance(memo, str):
        raise SDPExportError(f"row {index}.memo must be a string")
    return {
        "recipient_id": recipient,
        "asset_code": asset,
        "asset_issuer": str(raw.get("asset_issuer") or ""),
        "amount": float(amount),
        "program_id": program,
        "memo": memo.strip() if isinstance(memo, str) else "",
    }


def export_sdp_csv(rows: Sequence[Mapping[str, object]]) -> str:
    """Validates every row then returns SDP-compatible CSV text."""
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise SDPExportError("rows must be a sequence of mappings")
    normalized = [_normalize_row(raw, index) for index, raw in enumerate(rows)]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=SDP_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in normalized:
        writer.writerow(row)
    return output.getvalue()


def validate_before_export(rows: Sequence[Mapping[str, object]]) -> list[ExportErrorDetail]:
    """Collects all field-level errors without writing any CSV."""
    errors: list[ExportErrorDetail] = []
    for index, raw in enumerate(rows):
        try:
            _normalize_row(raw, index)
        except SDPExportError as exc:
            errors.append(ExportErrorDetail(index, "row", str(exc)))
    return errors


__all__ = [
    "FORBIDDEN_FIELDS",
    "SDP_CSV_COLUMNS",
    "ExportErrorDetail",
    "SDPExportError",
    "export_sdp_csv",
    "validate_before_export",
]
