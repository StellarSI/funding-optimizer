"""Tests for linking allocation lines to on-chain evidence (issue #48)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pytest

from funding_optimizer.reporting.provenance import (
    OnChainEvidence,
    ProvenanceError,
    link_allocations,
)

HASH_A = "a" * 64
HASH_B = "B" * 64


@dataclass(frozen=True)
class StubAllocation:
    asset: str
    program: str
    amount: float
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class StubReport:
    id: str = "impact-2026"
    version: int = 1
    provenance: dict[str, object] = None  # type: ignore[assignment]
    model_versions: dict[str, str] = None  # type: ignore[assignment]
    allocations: tuple[StubAllocation, ...] = ()  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(self, "provenance", self.provenance or {"source": "on-chain"})
        object.__setattr__(self, "model_versions", self.model_versions or {"forecast": "v2.1"})
        object.__setattr__(
            self,
            "allocations",
            self.allocations
            or (
                StubAllocation("USDC", "cash-ng", 100_000.0),
                StubAllocation("XLM", "edu-ke", 1_000_000.0),
            ),
        )

    def fingerprint(self) -> str:
        return "fp-impact-2026"

    def as_dict(self) -> dict[str, object]:
        return {"id": self.id}


def test_link_allocations_preserves_provenance_and_excludes_pii() -> None:
    result = link_allocations(
        StubReport(), {("USDC", "cash-ng"): HASH_A, ("XLM", "edu-ke"): HASH_B}
    )

    assert result.version == 1
    assert result.report_id == "impact-2026"
    assert result.report_fingerprint == "fp-impact-2026"
    assert result.schema_version == 1
    assert result.provenance["source"] == "on-chain"
    assert result.model_versions["forecast"] == "v2.1"
    assert [entry.transaction_hash for entry in result.evidence] == [
        HASH_A.lower(),
        HASH_B.lower(),
    ]
    assert result.evidence[0].asset == "USDC"
    assert result.evidence[0].program == "cash-ng"
    assert result.evidence[0].amount == pytest.approx(100_000.0)
    assert result.unlinked_allocations == ()
    assert "email" not in result.as_dict()

    as_dict = result.as_dict()
    evidence = cast(list[dict[str, object]], as_dict["evidence"])
    assert evidence[0]["transaction_hash"] == HASH_A.lower()


def test_missing_evidence_is_reported_explicitly() -> None:
    result = link_allocations(StubReport(), {("USDC", "cash-ng"): None})
    assert result.evidence == ()
    assert result.unlinked_allocations == ("USDC:cash-ng",)


def test_unknown_allocation_keys_are_ignored() -> None:
    result = link_allocations(StubReport(), {("USDC", "unknown"): HASH_A})
    assert result.evidence == ()
    assert result.unlinked_allocations == ()


def test_evidence_validation() -> None:
    with pytest.raises(ProvenanceError):
        OnChainEvidence("short", "USDC", "cash-ng", 1)
    with pytest.raises(ProvenanceError):
        OnChainEvidence("z" * 64, "USDC", "cash-ng", 1)
    with pytest.raises(ProvenanceError):
        OnChainEvidence(HASH_A, "USDC", " ", 1)
    with pytest.raises(ProvenanceError):
        OnChainEvidence(HASH_A, "USDC", "cash-ng", -1)


def test_unsafe_provenance_and_invalid_inputs_raise() -> None:
    with pytest.raises(ProvenanceError):
        link_allocations(StubReport(provenance={"secret": "x"}), {})
    with pytest.raises(ProvenanceError):
        link_allocations(StubReport(provenance={"nested": {"email": "a@b.com"}}), {})
    with pytest.raises(ProvenanceError):
        link_allocations(cast(StubReport, object()), {})
    with pytest.raises(ProvenanceError):
        link_allocations(StubReport(), "not-a-mapping")  # type: ignore[arg-type]
