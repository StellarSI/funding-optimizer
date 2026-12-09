"""Tests for grant round models and lifecycle states (issue #52)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import cast

import pytest

from funding_optimizer.grants.models import (
    EligibilityEvidence,
    GrantApplication,
    GrantModelError,
    GrantRound,
)


def application(identifier: str = "app-1") -> GrantApplication:
    return GrantApplication(
        id=identifier,
        program="cash-ng",
        submitted_at="2026-01-01T00:00:00Z",
        evidence=(EligibilityEvidence("registered", True, "issuer verified", "registry"),),
    )


def test_round_lifecycle_and_evidence() -> None:
    round_ = GrantRound("scf-1", "SCF Round 1")
    assert round_.state == "draft"
    round_.transition("open", datetime(2026, 1, 1, tzinfo=UTC))
    round_.add_application(application())
    assert round_.opened_at == "2026-01-01T00:00:00.000Z"
    round_.transition("scoring")
    round_.transition("decided")
    round_.transition("archived")

    document = round_.as_dict()
    assert document["state"] == "archived"
    applications = cast(list[dict[str, object]], document["applications"])
    evidence = cast(list[dict[str, object]], applications[0]["evidence"])
    assert evidence[0]["rule_id"] == "registered"


def test_illegal_transitions_and_duplicate_applications_raise() -> None:
    round_ = GrantRound("scf-2", "SCF Round 2", state="decided")
    with pytest.raises(GrantModelError, match="illegal"):
        round_.transition("open")
    with pytest.raises(GrantModelError, match="open round"):
        round_.add_application(application())
    with pytest.raises(GrantModelError, match="unknown"):
        GrantRound("r", "R", state="invalid")  # type: ignore[arg-type]
    with pytest.raises(GrantModelError, match="duplicate"):
        open_round = GrantRound("scf-3", "SCF Round 3", state="open")
        open_round.add_application(application())
        open_round.add_application(application())


def test_evidence_and_timestamps_are_validated() -> None:
    with pytest.raises(GrantModelError):
        EligibilityEvidence("", True, "detail", "source")
    with pytest.raises(GrantModelError):
        GrantApplication("a", "p", "not-a-date")
    with pytest.raises(GrantModelError):
        round_ = GrantRound("r", "R")
        round_.transition("open", "not-a-date")
