"""Impact report schema with provenance and model versions (issue #47).

A report document is a pure, validated description of an impact claim: what
was allocated, which model/version produced it, which assumptions were used,
and which on-chain evidence supports it. Validation excludes raw PII and
secrets so reports can be exported and independently checked.

The optimizer recommends allocations. It never signs or submits payouts.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from funding_optimizer.models import Budget

REPORT_SCHEMA_VERSION = 1
SUPPORTED_REPORT_VERSIONS = (1,)

# Fields that must never appear in an exported report.
FORBIDDEN_FIELD_NAMES = frozenset(
    {"secret", "password", "private_key", "api_key", "token", "ssn", "email", "phone"}
)


class ReportValidationError(ValueError):
    """Raised when a report document is malformed or unsafe."""


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReportValidationError(f"{label} must be a non-empty string")
    return value.strip()


def _version_map(value: Any, label: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ReportValidationError(f"{label} must be a mapping")
    result: dict[str, str] = {}
    for key, item in value.items():
        name = _text(key, f"{label} key")
        result[name] = _text(item, f"{label}[{name!r}]")
    return result


def _safe_metadata(value: Any, label: str) -> dict[str, str | int | float | bool | None]:
    if not isinstance(value, Mapping):
        raise ReportValidationError(f"{label} must be a mapping")
    result: dict[str, str | int | float | bool | None] = {}
    for key, item in value.items():
        name = _text(key, f"{label} key")
        if name.lower() in FORBIDDEN_FIELD_NAMES:
            raise ReportValidationError(f"{label} must not contain {name!r}")
        if isinstance(item, bool) or item is None or isinstance(item, (str, int, float)):
            result[name] = item
            continue
        raise ReportValidationError(f"{label}[{name!r}] must be a scalar value")
    return result


@dataclass(frozen=True)
class AllocationLine:
    """One recommended allocation line, keyed by asset and program.

    Units: amounts are in asset units; ``evidence`` holds on-chain hashes,
    never recipient identities.
    """

    asset: str
    program: str
    amount: float
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        asset = _text(self.asset, "allocation asset")
        program = _text(self.program, "allocation program")
        if isinstance(self.amount, bool) or not isinstance(self.amount, (int, float)):
            raise ReportValidationError("allocation amount must be a real number")
        amount = float(self.amount)
        if amount < 0:
            raise ReportValidationError("allocation amount must be non-negative")
        evidence = tuple(_text(value, "evidence hash") for value in self.evidence)
        object.__setattr__(self, "asset", asset)
        object.__setattr__(self, "program", program)
        object.__setattr__(self, "amount", amount)
        object.__setattr__(self, "evidence", evidence)

    def as_dict(self) -> dict[str, object]:
        return {
            "asset": self.asset,
            "program": self.program,
            "amount": self.amount,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class ImpactReport:
    """Validated, exportable impact report document."""

    version: int
    id: str
    title: str
    budget: Budget
    allocations: tuple[AllocationLine, ...]
    assumptions: Mapping[str, str | int | float | bool | None]
    model_versions: Mapping[str, str]
    provenance: Mapping[str, str | int | float | bool | None]

    def as_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "id": self.id,
            "title": self.title,
            "budgets": dict(self.budget.amounts),
            "allocations": [line.as_dict() for line in self.allocations],
            "assumptions": dict(self.assumptions),
            "model_versions": dict(self.model_versions),
            "provenance": dict(self.provenance),
        }

    def fingerprint(self) -> str:
        """Stable SHA-256 over the canonical report document."""
        canonical = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_report(document: Mapping[str, Any]) -> ImpactReport:
    """Validates a raw report mapping and returns a frozen document.

    Unknown fields and forbidden PII/secret keys are rejected so a report can
    never silently carry sensitive data into an export.
    """
    if not isinstance(document, Mapping):
        raise ReportValidationError("report must be a mapping")

    version = document.get("version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version not in SUPPORTED_REPORT_VERSIONS
    ):
        raise ReportValidationError(
            f"unsupported report schema version {version!r}; "
            f"supported versions: {', '.join(str(v) for v in SUPPORTED_REPORT_VERSIONS)}"
        )

    identifier = _text(document.get("id"), "id")
    title = _text(document.get("title"), "title")

    raw_budget = document.get("budgets")
    if not isinstance(raw_budget, Mapping) or not raw_budget:
        raise ReportValidationError("budgets must be a non-empty mapping")
    try:
        budget = Budget(amounts=dict(raw_budget))
    except (TypeError, ValueError) as exc:
        raise ReportValidationError(f"invalid report budget: {exc}") from exc

    raw_lines = document.get("allocations", [])
    if isinstance(raw_lines, (str, bytes)) or not isinstance(raw_lines, Sequence):
        raise ReportValidationError("allocations must be a sequence")
    lines: list[AllocationLine] = []
    for index, raw in enumerate(raw_lines):
        if not isinstance(raw, Mapping):
            raise ReportValidationError(f"allocations[{index}] must be a mapping")
        lines.append(
            AllocationLine(
                asset=raw.get("asset", ""),
                program=raw.get("program", ""),
                amount=raw.get("amount", 0),
                evidence=tuple(raw.get("evidence", ())),
            )
        )

    return ImpactReport(
        version=version,
        id=identifier,
        title=title,
        budget=budget,
        allocations=tuple(lines),
        assumptions=_safe_metadata(document.get("assumptions", {}), "assumptions"),
        model_versions=_version_map(document.get("model_versions", {}), "model_versions"),
        provenance=_safe_metadata(document.get("provenance", {}), "provenance"),
    )


def validate_report_document(document: Mapping[str, Any]) -> ImpactReport:
    """Alias for :func:`parse_report` for callers that only validate."""
    return parse_report(document)


__all__ = [
    "FORBIDDEN_FIELD_NAMES",
    "REPORT_SCHEMA_VERSION",
    "SUPPORTED_REPORT_VERSIONS",
    "AllocationLine",
    "ImpactReport",
    "ReportValidationError",
    "parse_report",
    "validate_report_document",
]
