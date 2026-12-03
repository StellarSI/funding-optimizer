"""Tests for side-by-side scenario comparison (issue #44)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pytest

from funding_optimizer.scenarios.compare import (
    ScenarioComparisonError,
    compare_scenario_set,
    compare_scenarios,
)


@dataclass(frozen=True)
class StubRun:
    scenario_id: str
    name: str = ""
    schema_version: int = 1
    fingerprint: str = "fp"
    seed: int = 42
    allocation: dict[str, float] = None  # type: ignore[assignment]
    objective_value: float = 0.0
    success: bool = True
    forecast: dict[str, float] = None  # type: ignore[assignment]
    model_versions: dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(self, "allocation", self.allocation or {})
        object.__setattr__(self, "forecast", self.forecast or {})
        object.__setattr__(self, "model_versions", self.model_versions or {})


def baseline() -> StubRun:
    return StubRun(
        scenario_id="baseline",
        name="Baseline",
        fingerprint="fp-baseline",
        allocation={
            "USDC:cash-ng": 100_000.0,
            "USDC:edu-ke": 50_000.0,
            "XLM:health-gh": 1_000_000.0,
        },
        objective_value=1_800_000.0,
        forecast={"cash-ng": 0.8, "edu-ke": 0.6},
    )


def alternative() -> StubRun:
    return StubRun(
        scenario_id="alt",
        name="Alternative",
        schema_version=2,
        fingerprint="fp-alt",
        seed=7,
        allocation={
            "USDC:cash-ng": 120_000.0,
            "USDC:new-program": 30_000.0,
            "XLM:health-gh": 1_000_000.0,
        },
        objective_value=2_000_000.0,
        forecast={"cash-ng": 0.9, "edu-ke": 0.6, "new-program": 0.7},
    )


def test_compare_scenarios_with_deltas() -> None:
    comparison = compare_scenarios(baseline(), alternative())

    assert comparison.baseline_id == "baseline"
    assert comparison.compared_id == "alt"
    assert comparison.baseline_fingerprint == "fp-baseline"
    assert comparison.compared_fingerprint == "fp-alt"
    assert comparison.baseline_version == 1
    assert comparison.compared_version == 2
    assert comparison.seed_consistent is False
    assert comparison.objective_delta == pytest.approx(200_000.0)
    assert [entry.key for entry in comparison.allocation_deltas] == [
        "USDC:cash-ng",
        "USDC:edu-ke",
        "USDC:new-program",
        "XLM:health-gh",
    ]
    cash = comparison.allocation_deltas[0]
    assert cash.asset == "USDC"
    assert cash.program == "cash-ng"
    assert cash.delta == pytest.approx(20_000.0)
    assert cash.delta_pct == pytest.approx(0.2)
    assert comparison.added_programs == ("USDC:new-program",)
    assert comparison.removed_programs == ("USDC:edu-ke",)
    assert comparison.forecast_deltas == pytest.approx(
        {"cash-ng": 0.09999999999999998, "edu-ke": 0.0, "new-program": 0.7}
    )

    as_dict = comparison.as_dict()
    units = cast(dict[str, str], as_dict["units"])
    assert units["amount"] == "asset units"


def test_compare_scenarios_is_deterministic() -> None:
    assert compare_scenarios(baseline(), alternative()) == compare_scenarios(
        baseline(), alternative()
    )


def test_compare_scenario_set_uses_the_selected_baseline() -> None:
    runs = [
        baseline(),
        alternative(),
        StubRun(scenario_id="third", allocation={"USDC:cash-ng": 90_000.0}),
    ]
    comparisons = compare_scenario_set(runs)

    assert [entry.compared_id for entry in comparisons] == ["alt", "third"]
    assert comparisons[1].allocation_deltas[0].delta == pytest.approx(-10_000.0)
    assert compare_scenario_set(runs, baseline_index=1)[0].compared_id == "baseline"


def test_invalid_inputs_raise() -> None:
    failed = StubRun(scenario_id="failed", success=False)
    with pytest.raises(ScenarioComparisonError):
        compare_scenarios(baseline(), failed)
    with pytest.raises(ScenarioComparisonError):
        compare_scenarios(cast(StubRun, "not-a-run"), baseline())
    with pytest.raises(ScenarioComparisonError):
        compare_scenario_set([baseline()])
    with pytest.raises(ScenarioComparisonError):
        compare_scenario_set([baseline(), alternative()], baseline_index=5)
