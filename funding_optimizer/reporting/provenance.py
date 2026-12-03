"""Link allocation lines to on-chain transaction hashes (issue #48).

Builds on the impact report contract (P47) through a structural protocol so
this module does not depend on the report schema being merged first. It adds
verified on-chain evidence to allocation lines and produces an export that
preserves provenance while excluding raw PII and secrets.

The optimizer recommends allocations. It never signs or submits payouts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from funding_optimizer.models import validate_asset_code

REPORT_PROVENANCE_VERSION = 1


class ProvenanceError(ValueError):
    """Raised when provenance inputs are invalid or unsafe."""


class AllocationLike(Protocol):
    """Read-only shape of an allocation line from the report schema (#47)."""

    @property
    def asset(self) -> str: ...

    @property
    def program(self) -> str: ...

    @property
    def amount(self) -> float: ...

    @property
    def evidence(self) -> Sequence[str]: ...


class ReportLike(Protocol):
    """Read-only shape of an impact report from the report schema (#47)."""

    @property
    def id(self) -> str: ...

    @property
    def version(self) -> int: ...

    @property
    def provenance(self) -> Mapping[str, Any]: ...

    @property
    def model_versions(self) -> Mapping[str, str]: ...

    @property
    def allocations(self) -> Sequence[AllocationLike]: ...

    def fingerprint(self) -> str: ...

    def as_dict(self) -> dict[str, object]: ...


FORBIDDEN_FIELDS = frozenset(
    {"secret", "password", "private_key", "api_key", "token", "ssn", "email", "phone"}
)


@dataclass(frozen=True)
class OnChainEvidence:
    """A validated on-chain reference for one allocation line.

    ``transaction_hash`` is a Stellar transaction hash; no recipient
    identities, keys or personal data are stored.
    """

    transaction_hash: str
    asset: str
    program: str
    amount: float

    def __post_init__(self) -> None:
        transaction_hash = self.transaction_hash.strip()
        if len(transaction_hash) != 64 or any(
            char not in "0123456789abcdefABCDEF" for char in transaction_hash
        ):
            raise ProvenanceError("transaction_hash must be a 64-character hex string")
        asset = validate_asset_code(self.asset)
        program = self.program.strip()
        if not program:
            raise ProvenanceError("program must be a non-empty string")
        if isinstance(self.amount, bool) or not isinstance(self.amount, (int, float)):
            raise ProvenanceError("amount must be a real number")
        amount = float(self.amount)
        if amount < 0:
            raise ProvenanceError("amount must be non-negative")
        object.__setattr__(self, "transaction_hash", transaction_hash.lower())
        object.__setattr__(self, "asset", asset)
        object.__setattr__(self, "program", program)
        object.__setattr__(self, "amount", amount)

    def as_dict(self) -> dict[str, object]:
        return {
            "transaction_hash": self.transaction_hash,
            "asset": self.asset,
            "program": self.program,
            "amount": self.amount,
        }


@dataclass(frozen=True)
class ProvenanceReport:
    """Exportable report with verified on-chain evidence per allocation."""

    version: int
    report_id: str
    report_fingerprint: str
    schema_version: int
    model_versions: Mapping[str, str]
    provenance: Mapping[str, object]
    evidence: Sequence[OnChainEvidence]
    unlinked_allocations: Sequence[str]

    def as_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "report_id": self.report_id,
            "report_fingerprint": self.report_fingerprint,
            "schema_version": self.schema_version,
            "units": {"amount": "asset units"},
            "model_versions": dict(self.model_versions),
            "provenance": dict(self.provenance),
            "evidence": [entry.as_dict() for entry in self.evidence],
            "unlinked_allocations": list(self.unlinked_allocations),
        }


def _safe_provenance(values: Mapping[str, Any]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not key.strip():
            raise ProvenanceError("provenance keys must be non-empty strings")
        if key.strip().lower() in FORBIDDEN_FIELDS:
            raise ProvenanceError(f"provenance must not contain {key!r}")
        if isinstance(value, bool) or value is None or isinstance(value, (str, int, float)):
            result[key.strip()] = value
            continue
        if isinstance(value, Mapping):
            result[key.strip()] = _safe_provenance(value)
            continue
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            result[key.strip()] = tuple(value)
            continue
        raise ProvenanceError(f"provenance[{key!r}] has an unsupported value type")
    return result


def link_allocations(
    report: ReportLike,
    evidence_by_allocation: Mapping[tuple[str, str], str | None],
) -> ProvenanceReport:
    """Links report allocations to on-chain transaction hashes.

    Keys are ``(asset, program)`` pairs; values are transaction hashes or None
    when no evidence exists yet. Unknown keys are ignored. Allocations without
    evidence are reported explicitly so an export never silently implies
    verification it does not have.
    """
    if not all(
        hasattr(report, field)
        for field in ("id", "version", "provenance", "model_versions", "allocations", "fingerprint")
    ):
        raise ProvenanceError("report must implement the report schema contract")
    if not isinstance(evidence_by_allocation, Mapping):
        raise ProvenanceError("evidence_by_allocation must be a mapping")

    evidence: list[OnChainEvidence] = []
    unlinked: list[str] = []
    for allocation in report.allocations:
        key = (allocation.asset, allocation.program)
        if key not in evidence_by_allocation:
            continue
        transaction_hash = evidence_by_allocation[key]
        if transaction_hash is None:
            unlinked.append(f"{key[0]}:{key[1]}")
            continue
        evidence.append(
            OnChainEvidence(
                transaction_hash=str(transaction_hash),
                asset=key[0],
                program=key[1],
                amount=allocation.amount,
            )
        )

    return ProvenanceReport(
        version=REPORT_PROVENANCE_VERSION,
        report_id=report.id,
        report_fingerprint=report.fingerprint(),
        schema_version=report.version,
        model_versions=dict(report.model_versions),
        provenance=_safe_provenance(report.provenance),
        evidence=tuple(evidence),
        unlinked_allocations=tuple(sorted(unlinked)),
    )


__all__ = [
    "FORBIDDEN_FIELDS",
    "REPORT_PROVENANCE_VERSION",
    "OnChainEvidence",
    "ProvenanceError",
    "ProvenanceReport",
    "link_allocations",
]
