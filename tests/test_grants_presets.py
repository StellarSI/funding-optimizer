"""Tests for the SCF-style round preset (issue #54)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import pytest

from funding_optimizer.grants.presets import (
    SCF_STYLE_PRESET,
    PresetError,
    summarize_round,
)
from funding_optimizer.models import Budget


@dataclass(frozen=True)
class StubApplication:
    program: str
    registered: bool = True
    evidence_count: int = 3


@dataclass(frozen=True)
class StubRound:
    id: str = "scf-1"
    state: str = "scoring"
    applications: tuple[StubApplication, ...] = (
        StubApplication("cash-ng"),
        StubApplication("edu-ke", registered=False),
    )


def test_preset_is_versioned_and_documents_policy() -> None:
    document = SCF_STYLE_PRESET.as_dict()
    assert document["id"] == "scf-style"
    assert document["version"] == 1
    rules = cast(list[dict[str, object]], document["eligibility_rules"])
    assert {rule["id"] for rule in rules} == {"registered", "minimum-evidence"}
    policy = cast(dict[str, object], document["allocation_policy"])
    assert policy["method"] == "equal-split"


def test_summary_preserves_eligibility_evidence_and_allocations() -> None:
    summary = summarize_round(StubRound(), SCF_STYLE_PRESET, Budget(total=100_000, asset="USDC"))

    assert summary.preset_id == "scf-style"
    assert summary.round_id == "scf-1"
    assert summary.state == "scoring"
    assert summary.eligible_programs == ("cash-ng",)
    assert summary.ineligible_programs == ("edu-ke",)
    assert len(summary.allocation) == 1
    assert summary.allocation[0].amount == pytest.approx(100_000)
    assert "registered" not in summary.allocation[0].basis  # evidence retained in decisions

    document = summary.as_dict()
    assert cast(list[str], document["eligible_programs"]) == ["cash-ng"]
    assert cast(list[dict[str, object]], document["allocations"])[0]["program"] == "cash-ng"
    assert cast(list[str], document["state_history"])[-1] == "scoring"


def test_explicit_eligibility_overrides_and_multi_asset_budget() -> None:
    summary = summarize_round(
        StubRound(),
        SCF_STYLE_PRESET,
        Budget(amounts={"USDC": 100_000, "XLM": 1_000_000}),
        eligible={"cash-ng": True, "edu-ke": True},
    )
    assert summary.eligible_programs == ("cash-ng", "edu-ke")
    assert len(summary.allocation) == 4
    assert sum(line.amount for line in summary.allocation if "USDC" in line.basis) == pytest.approx(
        100_000
    )
    assert sum(line.amount for line in summary.allocation if "XLM" in line.basis) == pytest.approx(
        1_000_000
    )


def test_invalid_inputs_raise() -> None:
    with pytest.raises(PresetError):
        summarize_round(StubRound(), cast(Any, "bad"), Budget(total=1, asset="USDC"))
    with pytest.raises(PresetError):
        summarize_round(StubRound(), SCF_STYLE_PRESET, "bad")  # type: ignore[arg-type]
    with pytest.raises(PresetError):
        summarize_round(StubRound(state="invalid"), SCF_STYLE_PRESET, Budget(total=1, asset="USDC"))
    with pytest.raises(PresetError):
        summarize_round(
            StubRound(applications=(StubApplication(" "),)),
            SCF_STYLE_PRESET,
            Budget(total=1, asset="USDC"),
        )
