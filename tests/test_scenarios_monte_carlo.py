"""Tests for seeded Monte Carlo delivery simulation (issue #45)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pytest

from funding_optimizer.models import Budget
from funding_optimizer.optimizer.constraints import Program, RegionFloor
from funding_optimizer.scenarios.monte_carlo import (
    MonteCarloError,
    simulate_delivery,
)

PROGRAMS = [
    Program(id="cash-ng", region="Africa", expected_reach=12.0, min_share=0.2),
    Program(id="edu-ke", region="Africa", expected_reach=4.5, min_share=0.1),
]
FLOORS = [RegionFloor(region="Africa", floor=0.5)]


@dataclass(frozen=True)
class StubScenario:
    assumptions: dict[str, object] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(self, "assumptions", self.assumptions or {"cashout_rate": 0.8})

    @property
    def id(self) -> str:
        return "monte-carlo"

    @property
    def name(self) -> str:
        return "Monte Carlo"

    @property
    def version(self) -> int:
        return 1

    @property
    def budget(self) -> Budget:
        return Budget(total=100_000, asset="USDC")

    @property
    def seed(self) -> int:
        return 42

    @property
    def model_versions(self) -> dict[str, str]:
        return {"forecast": "v1"}

    def fingerprint(self) -> str:
        return "fp-monte-carlo"

    def with_assumptions(self, assumptions: dict[str, object]) -> StubScenario:
        return StubScenario(assumptions=assumptions)


def test_monte_carlo_is_reproducible_with_a_seed() -> None:
    first = simulate_delivery(
        StubScenario(), PROGRAMS, FLOORS, trials=12, seed=7, cashout_spread=0.02
    )
    second = simulate_delivery(
        StubScenario(), PROGRAMS, FLOORS, trials=12, seed=7, cashout_spread=0.02
    )

    assert first == second
    assert first.trials == 12
    assert first.seed == 7
    assert first.scenario_version == 1
    assert first.scenario_fingerprint == "fp-monte-carlo"
    assert len(first.results) == 12
    assert first.successful_trials == 12
    assert 0.0 <= first.mean_cashout_rate <= 1.0
    assert all(0.0 <= trial.cashout_rate <= 1.0 for trial in first.results)
    assert all(trial.seed == 7 for trial in first.results)
    assert first.p10_objective <= first.p50_objective <= first.p90_objective
    units = cast(dict[str, str], first.as_dict()["units"])
    assert units["cashout_rate"] == "fraction"


def test_different_seeds_produce_different_trials() -> None:
    first = simulate_delivery(StubScenario(), PROGRAMS, trials=6, seed=1)
    second = simulate_delivery(StubScenario(), PROGRAMS, trials=6, seed=2)
    assert [trial.cashout_rate for trial in first.results] != [
        trial.cashout_rate for trial in second.results
    ]


def test_zero_spread_uses_the_stated_assumption() -> None:
    result = simulate_delivery(StubScenario(), PROGRAMS, trials=3, seed=5, cashout_spread=0)
    assert result.mean_cashout_rate == pytest.approx(0.8)
    assert all(trial.cashout_rate == pytest.approx(0.8) for trial in result.results)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(MonteCarloError):
        simulate_delivery(StubScenario(), PROGRAMS, trials=0)
    with pytest.raises(MonteCarloError):
        simulate_delivery(StubScenario(), PROGRAMS, cashout_spread=1.5)
    with pytest.raises(MonteCarloError):
        simulate_delivery(StubScenario(), PROGRAMS, seed=-1)
    with pytest.raises(MonteCarloError):
        simulate_delivery(cast(StubScenario, object()), PROGRAMS)
