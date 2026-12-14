"""Pre-export validation for SDP disbursement rows (issue #57).

Runs before a handoff: checks required identifiers, Stellar asset codes,
positive amounts and duplicate rows, and produces field-level errors. The
validator is independent of any exporter and never signs or submits a
payment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from funding_optimizer.models import validate_asset_code

REQUIRED_FIELDS = ("recipient_id", "asset_code", "amount", "program_id")
FORBIDDEN_FIELDS = frozenset(
    {"secret", "password", "private_key", "api_key", "token", "ssn", "email", "phone"}
)


class ValidationReportError(ValueError):
    """Raised when the validation input itself is malformed."""


@dataclass(frozen=True)
class FieldError:
    """One field-level validation error."""

    row: int
    field: str
    message: str

    def as_dict(self) -> dict[str, object]:
        return {"row": self.row, "field": self.field, "message": self.message}


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating a set of SDP rows."""

    valid: bool
    rows: int
    errors: tuple[FieldError, ...]
    duplicates: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "valid": self.valid,
            "rows": self.rows,
            "errors": [entry.as_dict() for entry in self.errors],
            "duplicates": list(self.duplicates),
        }


def _text(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def duplicate_key(row: Mapping[str, object]) -> str | None:
    """Stable idempotency key for one disbursement row."""
    recipient = _text(row.get("recipient_id"))
    asset = _text(row.get("asset_code"))
    program = _text(row.get("program_id"))
    if not recipient or not asset or not program:
        return None
    return f"{recipient}:{asset.upper()}:{program}"


def validate_rows(rows: Sequence[Mapping[str, object]]) -> ValidationReport:
    """Validates every row and reports all field-level errors.

    Unknown/forbidden fields are reported rather than silently dropped, and
    duplicate (recipient, asset, program) keys are listed explicitly.
    """
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise ValidationReportError("rows must be a sequence of mappings")

    errors: list[FieldError] = []
    seen: dict[str, int] = {}
    duplicates: list[str] = []

    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            errors.append(FieldError(index, "row", "row must be a mapping"))
            continue

        for field in REQUIRED_FIELDS:
            if field not in row:
                errors.append(FieldError(index, field, "required field is missing"))
        for field in FORBIDDEN_FIELDS:
            if field in row:
                errors.append(FieldError(index, field, "field must not be exported"))

        recipient = _text(row.get("recipient_id"))
        if "recipient_id" in row and recipient is None:
            errors.append(FieldError(index, "recipient_id", "must be a non-empty string"))

        program = _text(row.get("program_id"))
        if "program_id" in row and program is None:
            errors.append(FieldError(index, "program_id", "must be a non-empty string"))

        if "asset_code" in row:
            raw_asset = row.get("asset_code")
            try:
                validate_asset_code(raw_asset if isinstance(raw_asset, str) else "")
            except (TypeError, ValueError) as exc:
                errors.append(FieldError(index, "asset_code", str(exc)))

        if "amount" in row:
            amount = row.get("amount")
            if isinstance(amount, bool) or not isinstance(amount, (int, float)):
                errors.append(FieldError(index, "amount", "must be a real number"))
            elif amount <= 0:
                errors.append(FieldError(index, "amount", "must be positive"))

        key = duplicate_key(row)
        if key is not None:
            if key in seen:
                duplicates.append(key)
            else:
                seen[key] = index

    return ValidationReport(
        valid=not errors and not duplicates,
        rows=len(rows),
        errors=tuple(errors),
        duplicates=tuple(dict.fromkeys(duplicates)),
    )


__all__ = [
    "FORBIDDEN_FIELDS",
    "REQUIRED_FIELDS",
    "FieldError",
    "ValidationReport",
    "ValidationReportError",
    "duplicate_key",
    "validate_rows",
]
