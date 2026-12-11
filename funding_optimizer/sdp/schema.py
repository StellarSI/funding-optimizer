"""SDP-compatible disbursement payload schema (issue #55).

The SDP-facing payload is a separate schema, not a renamed allocation plan:
it records required identifiers, Stellar asset conventions and field-level
validation errors before any exporter runs. This module only describes and
validates data — it never signs, submits or moves funds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from funding_optimizer.models import validate_asset_code

SDP_SCHEMA_VERSION = 1
REQUIRED_FIELDS = ("recipient_id", "asset_code", "amount", "program_id")
FORBIDDEN_FIELDS = frozenset(
    {"secret", "password", "private_key", "api_key", "token", "ssn", "email", "phone"}
)


class SDPSchemaError(ValueError):
    """Raised when an SDP payload is malformed or unsafe."""


@dataclass(frozen=True)
class FieldError:
    """One field-level validation error."""

    row: int
    field: str
    message: str

    def as_dict(self) -> dict[str, object]:
        return {"row": self.row, "field": self.field, "message": self.message}


@dataclass(frozen=True)
class DisbursementRow:
    """One SDP-ready disbursement line (no recipient personal data)."""

    recipient_id: str
    asset_code: str
    amount: float
    program_id: str
    asset_issuer: str | None = None
    memo: str | None = None

    def __post_init__(self) -> None:
        for label in ("recipient_id", "asset_code", "program_id"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value.strip():
                raise SDPSchemaError(f"{label} must be a non-empty string")
        if isinstance(self.amount, bool) or not isinstance(self.amount, (int, float)):
            raise SDPSchemaError("amount must be a real number")
        if self.amount <= 0:
            raise SDPSchemaError("amount must be positive")
        try:
            code = validate_asset_code(self.asset_code)
        except (TypeError, ValueError) as exc:
            raise SDPSchemaError(f"invalid asset_code: {exc}") from exc
        object.__setattr__(self, "recipient_id", self.recipient_id.strip())
        object.__setattr__(self, "program_id", self.program_id.strip())
        object.__setattr__(self, "asset_code", code)
        object.__setattr__(self, "amount", float(self.amount))
        if self.memo is not None:
            object.__setattr__(self, "memo", self.memo.strip())

    def as_dict(self) -> dict[str, object]:
        return {
            "recipient_id": self.recipient_id,
            "asset_code": self.asset_code,
            "amount": self.amount,
            "program_id": self.program_id,
            "asset_issuer": self.asset_issuer,
            "memo": self.memo,
        }


@dataclass(frozen=True)
class DisbursementPayload:
    """A validated, versioned SDP payload."""

    version: int
    rows: tuple[DisbursementRow, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.version != SDP_SCHEMA_VERSION:
            raise SDPSchemaError(f"unsupported SDP payload version {self.version!r}")
        object.__setattr__(self, "rows", tuple(self.rows))

    def as_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "rows": [row.as_dict() for row in self.rows],
        }


def row_from_mapping(raw: Mapping[str, Any], index: int = 0) -> DisbursementRow:
    """Builds one row from a raw mapping, raising a field-level error."""
    if not isinstance(raw, Mapping):
        raise SDPSchemaError(f"row {index} must be a mapping")
    for name in FORBIDDEN_FIELDS:
        if name in raw:
            raise SDPSchemaError(f"row {index} must not contain {name!r}")
    try:
        return DisbursementRow(
            recipient_id=raw.get("recipient_id", ""),
            asset_code=raw.get("asset_code", ""),
            amount=raw.get("amount", 0),
            program_id=raw.get("program_id", ""),
            asset_issuer=raw.get("asset_issuer"),
            memo=raw.get("memo"),
        )
    except SDPSchemaError as exc:
        raise SDPSchemaError(f"row {index}: {exc}") from exc


def parse_payload(document: Mapping[str, Any]) -> DisbursementPayload:
    """Validates a raw document into a typed SDP payload."""
    if not isinstance(document, Mapping):
        raise SDPSchemaError("payload must be a mapping")
    version = document.get("version", SDP_SCHEMA_VERSION)
    if version != SDP_SCHEMA_VERSION:
        raise SDPSchemaError(f"unsupported SDP payload version {version!r}")
    raw_rows = document.get("rows", [])
    if isinstance(raw_rows, (str, bytes)) or not isinstance(raw_rows, Sequence):
        raise SDPSchemaError("rows must be a sequence")
    return DisbursementPayload(
        version=version,
        rows=tuple(row_from_mapping(raw, index) for index, raw in enumerate(raw_rows)),
    )


__all__ = [
    "FORBIDDEN_FIELDS",
    "REQUIRED_FIELDS",
    "SDP_SCHEMA_VERSION",
    "DisbursementPayload",
    "DisbursementRow",
    "FieldError",
    "SDPSchemaError",
    "parse_payload",
    "row_from_mapping",
]
