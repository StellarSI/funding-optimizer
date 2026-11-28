"""Tests for running scenarios through the optimizer and forecast pipeline (issue #43)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import cast

import pytest

from funding_optimizer.forecasting.schema import (
    ForecastDataset,
    ForecastHorizon,
    ForecastTarget,
    ObservationWindow,
)
from funding_optimizer.models import Budget
from funding_optimizer.optimizer.constraints import Program, RegionFloor
from funding_optimizer.scenarios.runner import (
    ForecastInput,
    ScenarioRunError,
    run_scenario,
)

PROGRAMS = [
    Program(id="cash-ng", region="Africa", expected_reach=12.0, min_share=0.2),
    Program(id="edu-ke", region="Africa", expected_reach=4.5, min_share=0.1),
    Program(id="health-gh", region="Asia", expected_reach=7.8, min_share=0.15),
]
FLOORS = [RegionFloor(region="Africa", floor=0.5)]


@dataclass(frozen=True)
class StubScenario:
    id: str = "baseline"
    name: str = "Baseline"
    version: int = 1
    budget: Budget = field(default_factory=lambda: Budget(total=250_000, asset="USDC"))
    seed: int = 42
    assumptions: dict[str, object] = None  # type: ignore[assignment]
    model_versions: dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(self, "assumptions", {"cashout_rate": 0.8})
        object.__setattr__(self, "model_versions", {"forecast": "v2.1"})

    def fingerprint(self) -> str:
        return f"fp-{self.id}-{self.seed}"


def forecast_input() -> ForecastInput:
    dataset = ForecastDataset.from_records(
        [
            {
                "program": "cash-ng",
                "region": "Asia",
                "asset": "USDC",
                "window": {"start": "2026-01-01", "end": "2026-01-31"},
                "value": 0.8,
            },
            {
                "program": "cash-ng",
                "region": "Asia",
                "asset": "USDC",
                "window": {"start": "2026-02-01", "end": "2026-02-28"},
                "value": 0.6,
            },
        ],
        target=ForecastTarget.CASH_OUT_RATE,
        observation=ObservationWindow(date(2026, 1, 1), date(2026, 2, 28)),
    )
    return ForecastInput(
        dataset=dataset,
        horizon=ForecastHorizon(date(2026, 3, 1), date(2026, 3, 31)),
    )


def test_run_scenario_composes_optimizer_and_forecast() -> None:
    result = run_scenario(
        StubScenario(),
        PROGRAMS,
        FLOORS,
        forecast_input=forecast_input(),
    )

    assert result.success is True
    assert result.scenario_id == "baseline"
    assert result.schema_version == 1
    assert result.seed == 42
    assert result.fingerprint == "fp-baseline-42"
    assert set(result.allocation) == {f"USDC:{p.id}" for p in PROGRAMS}
    assert sum(result.allocation.values()) == pytest.approx(250_000.0)
    # The solver minimizes a negated reach objective, so the returned value
    # is finite and non-zero but conventionally negative.
    assert result.objective_value != pytest.approx(0.0)
    assert len(result.forecast) == 1
    assert next(iter(result.forecast.values())) == pytest.approx(0.7)
    assert result.model_versions["forecast"] == "v2.1"

    as_dict = result.as_dict()
    allocation = cast(dict[str, float], as_dict["allocation"])
    assert allocation == dict(result.allocation)


def test_run_scenario_is_reproducible_with_same_seed() -> None:
    scenario = StubScenario()
    first = run_scenario(scenario, PROGRAMS, FLOORS)
    second = run_scenario(scenario, PROGRAMS, FLOORS)
    assert first == second


def test_multi_asset_budget_is_solved_per_asset() -> None:
    scenario = StubScenario(budget=Budget(amounts={"USDC": 150_000, "XLM": 40_000_000}))
    result = run_scenario(scenario, PROGRAMS)
    assert len(result.allocation) == 6
    assert sum(
        value for key, value in result.allocation.items() if key.startswith("USDC:")
    ) == pytest.approx(150_000.0)
    assert sum(
        value for key, value in result.allocation.items() if key.startswith("XLM:")
    ) == pytest.approx(40_000_000.0)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ScenarioRunError):
        run_scenario(StubScenario(), [])
    with pytest.raises(ScenarioRunError):
        run_scenario(StubScenario(seed=-1), PROGRAMS)
    with pytest.raises(ScenarioRunError):
        run_scenario(StubScenario(budget=cast(Budget, object())), PROGRAMS)
    with pytest.raises(ScenarioRunError):
        run_scenario(
            StubScenario(), PROGRAMS, [RegionFloor("Africa", 0.9), RegionFloor("Asia", 0.9)]
        )
