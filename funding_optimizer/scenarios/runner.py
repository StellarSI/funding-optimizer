"""Run a scenario through the optimizer and forecast pipeline (issue #43).

The runner composes existing services rather than duplicating them: it feeds a
validated scenario document (#42) into the deterministic allocation solver and
an optional cash-out-rate forecast, records the scenario version and seed, and
returns a typed result suitable for side-by-side comparison (#44).

The optimizer recommends allocations. It never signs or submits payouts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from funding_optimizer.forecasting.baseline import cash_out_rate_baseline
from funding_optimizer.forecasting.schema import ForecastDataset, ForecastHorizon
from funding_optimizer.models import Budget
from funding_optimizer.optimizer.constraints import (
    Program,
    RegionFloor,
    solve_allocation,
)


class ScenarioLike(Protocol):
    """Read-only structural shape of a validated scenario document (#42)."""

    @property
    def id(self) -> str: ...

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> int: ...

    @property
    def budget(self) -> Budget: ...

    @property
    def seed(self) -> int: ...

    @property
    def assumptions(self) -> Mapping[str, Any]: ...

    @property
    def model_versions(self) -> Mapping[str, str]: ...

    def fingerprint(self) -> str: ...


class ScenarioRunError(ValueError):
    """Raised when a scenario cannot be run."""


@dataclass(frozen=True)
class ForecastInput:
    """Observation dataset and horizon used for the optional forecast leg."""

    dataset: ForecastDataset
    horizon: ForecastHorizon


@dataclass(frozen=True)
class ScenarioRunResult:
    """Typed, comparable result of one scenario run.

    Units: allocation amounts are in asset units; objective values and
    forecast values follow the solver/model that produced them.
    """

    scenario_id: str
    name: str
    schema_version: int
    fingerprint: str
    seed: int
    allocation: Mapping[str, float]
    objective_value: float
    success: bool
    forecast: Mapping[str, float]
    model_versions: Mapping[str, str]

    def as_dict(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "name": self.name,
            "schema_version": self.schema_version,
            "fingerprint": self.fingerprint,
            "seed": self.seed,
            "allocation": dict(self.allocation),
            "objective_value": self.objective_value,
            "success": self.success,
            "forecast": dict(self.forecast),
            "model_versions": dict(self.model_versions),
        }


def _validate_inputs(
    scenario: ScenarioLike,
    programs: Sequence[Program],
    region_floors: Sequence[RegionFloor],
) -> None:
    if not all(
        hasattr(scenario, field)
        for field in ("id", "name", "version", "budget", "seed", "fingerprint")
    ):
        raise ScenarioRunError("scenario must implement the ScenarioLike contract")
    if not programs:
        raise ScenarioRunError("at least one program is required")
    if not isinstance(region_floors, Sequence):
        raise ScenarioRunError("region_floors must be a sequence")
    if not isinstance(scenario.budget, Budget):
        raise ScenarioRunError("scenario budget must be a Budget")
    if not isinstance(scenario.seed, int) or scenario.seed < 0:
        raise ScenarioRunError("scenario seed must be a non-negative integer")


def run_scenario(
    scenario: ScenarioLike,
    programs: Sequence[Program],
    region_floors: Sequence[RegionFloor] = (),
    *,
    forecast_input: ForecastInput | None = None,
    tie_break: bool = True,
) -> ScenarioRunResult:
    """Runs one scenario and returns a deterministic, typed result.

    Multi-asset budgets are solved once per asset with the same program set;
    allocation keys are ``ASSET:program_id`` so amounts from different assets
    are never summed. ``tie_break`` defaults to True to canonicalize equal
    optima, which keeps repeated runs identical. A supplied forecast is
    computed from the shared historical-mean model, never from live data.
    """
    _validate_inputs(scenario, programs, region_floors)

    allocation: dict[str, float] = {}
    objective = 0.0
    success = True
    for asset, amount in scenario.budget.amounts.items():
        try:
            result = solve_allocation(
                list(programs),
                float(amount),
                list(region_floors),
                tie_break=tie_break,
            )
        except (TypeError, ValueError) as exc:
            raise ScenarioRunError(f"allocation failed for {asset}: {exc}") from exc
        if not result.success or result.allocation is None:
            success = False
            continue
        objective += float(result.objective_value or 0.0)
        for program, value in zip(programs, result.allocation):
            allocation[f"{asset}:{program.id}"] = float(value)

    forecast: dict[str, float] = {}
    if forecast_input is not None:
        try:
            predictions = cash_out_rate_baseline(forecast_input.dataset, forecast_input.horizon)
        except (TypeError, ValueError) as exc:
            raise ScenarioRunError(f"forecast failed: {exc}") from exc
        for prediction in predictions:
            forecast[str(prediction.key)] = float(prediction.value)

    return ScenarioRunResult(
        scenario_id=scenario.id,
        name=scenario.name,
        schema_version=scenario.version,
        fingerprint=scenario.fingerprint(),
        seed=scenario.seed,
        allocation=allocation,
        objective_value=objective,
        success=success,
        forecast=forecast,
        model_versions=dict(scenario.model_versions),
    )


__all__ = [
    "ForecastInput",
    "ScenarioLike",
    "ScenarioRunError",
    "ScenarioRunResult",
    "run_scenario",
]
