"""Tests for configurable grant eligibility rules (issue #53)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pytest

from funding_optimizer.grants.eligibility import (
    EligibilityError,
    EligibilityRule,
    evaluate_eligibility,
    evaluate_rule,
)


@dataclass(frozen=True)
class StubApplication:
    id: str = "app-1"
    program: str = "cash-ng"
    evidence: tuple[str, ...] = ("a", "b")
    region: str = "Africa"


def test_rules_are_configurable_and_preserve_evidence() -> None:
    rules = (
        EligibilityRule("program", "program", "eq", "cash-ng"),
        EligibilityRule("enough-evidence", "evidence_count", "gte", 2, "registry"),
        EligibilityRule("region", "region", "in", ["Africa", "Asia"]),
    )
    decision = evaluate_eligibility(StubApplication(), rules)
    assert decision.eligible is True
    assert len(decision.outcomes) == 3
    assert all(entry.passed for entry in decision.outcomes)
    assert decision.outcomes[1].source == "registry"
    assert "evidence_count" in decision.outcomes[1].detail

    document = decision.as_dict()
    outcomes = cast(list[dict[str, object]], document["outcomes"])
    assert outcomes[0]["rule_id"] == "program"


def test_any_mode_and_failing_rules() -> None:
    rules = (
        EligibilityRule("program", "program", "eq", "edu-ke"),
        EligibilityRule("region", "region", "eq", "Africa"),
    )
    decision = evaluate_eligibility(StubApplication(), rules)
    assert decision.eligible is False
    assert [entry.passed for entry in decision.outcomes] == [False, True]
    assert evaluate_eligibility(StubApplication(), rules, require_all=False).eligible is True


def test_operators_are_validated() -> None:
    with pytest.raises(EligibilityError):
        EligibilityRule("bad", "program", "matches", "cash-ng")
    with pytest.raises(EligibilityError):
        EligibilityRule("bad", "program", "in", "cash-ng")
    with pytest.raises(EligibilityError):
        evaluate_rule(EligibilityRule("num", "evidence_count", "gte", "two"), StubApplication())
    with pytest.raises(EligibilityError):
        evaluate_eligibility(StubApplication(), "not-rules")  # type: ignore[arg-type]
    with pytest.raises(EligibilityError):
        evaluate_rule(EligibilityRule("x", "program", "eq", "cash-ng"), "bad")  # type: ignore[arg-type]
