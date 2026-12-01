"""Seeded Monte Carlo delivery simulation (issue #45).

Runs many seeded delivery simulations for a scenario by composing the
existing scenario runner (#43) with a local, seedable random generator. Each
trial perturbs the cash-out-rate assumptions of a validated scenario document
(#42), reruns the deterministic allocation pipeline, and summarizes the
distribution of objective values and realized delivery.

Repeated runs with the same scenario, programs and seed produce identical
results. No live data is contacted and the optimizer still only recommends
allocations — it never signs or submits payouts.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any, Protocol

from funding_optimizer.models import Budget
from funding_optimizer.optimizer.constraints import Program, RegionFloor
from funding_optimizer.scenarios.runner import run_scenario

DEFAULT_TRIALS = 100
DEFAULT_CASHOUT_SPREAD = 0.05


class MonteCarloError(ValueError):
    """Raised when Monte Carlo inputs are invalid."""


@dataclass(frozen=True)
class DeliveryTrial:
    """One seeded trial's result.

    Units: ``cashout_rate`` is a fraction in [0, 1]; objective values follow
    the solver that produced them.
    """

    index: int
    cashout_rate: float
    seed: int
    objective_value: float
    success: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "cashout_rate": self.cashout_rate,
            "seed": self.seed,
            "objective_value": self.objective_value,
            "success": self.success,
        }


@dataclass(frozen=True)
class MonteCarloResult:
    """Distribution summary over all seeded trials."""

    scenario_id: str
    scenario_version: int
    scenario_fingerprint: str
    trials: int
    seed: int
    cashout_spread: float
    mean_cashout_rate: float
    mean_objective: float
    p10_objective: float
    p50_objective: float
    p90_objective: float
    successful_trials: int
    results: Sequence[DeliveryTrial]

    def as_dict(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "scenario_version": self.scenario_version,
            "scenario_fingerprint": self.scenario_fingerprint,
            "units": {"cashout_rate": "fraction", "objective": "solver units", "seed": "integer"},
            "trials": self.trials,
            "seed": self.seed,
            "cashout_spread": self.cashout_spread,
            "mean_cashout_rate": self.mean_cashout_rate,
            "mean_objective": self.mean_objective,
            "p10_objective": self.p10_objective,
            "p50_objective": self.p50_objective,
            "p90_objective": self.p90_objective,
            "successful_trials": self.successful_trials,
            "results": [entry.as_dict() for entry in self.results],
        }


class PerturbedScenario(Protocol):
    """A scenario document with overrideable assumptions (#42)."""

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
    def assumptions(self) -> Mapping[str, object]: ...

    @property
    def model_versions(self) -> Mapping[str, str]: ...

    def fingerprint(self) -> str: ...

    def with_assumptions(self, assumptions: Any) -> Any: ...


def _percentile(sorted_values: Sequence[float], p: float) -> float:
    if not sorted_values:
        raise MonteCarloError("cannot compute a percentile of empty values")
    position = (len(sorted_values) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)


def simulate_delivery(
    scenario: PerturbedScenario,
    programs: Sequence[Program],
    region_floors: Sequence[RegionFloor] = (),
    *,
    trials: int = DEFAULT_TRIALS,
    seed: int | None = None,
    cashout_spread: float = DEFAULT_CASHOUT_SPREAD,
) -> MonteCarloResult:
    """Simulates delivery outcomes for a scenario with a seeded RNG.

    Each trial draws a cash-out rate around the scenario's stated assumption
    (clamped to [0, 1]), creates a scenario variant with that assumption and
    the same budget/programs, and runs the deterministic pipeline (#43) with
    ``tie_break=True``. Trials use one :class:`random.Random` instance seeded
    once, so results are reproducible regardless of global RNG state.
    """
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 1:
        raise MonteCarloError("trials must be a positive integer")
    if not isinstance(cashout_spread, (int, float)) or isinstance(cashout_spread, bool):
        raise MonteCarloError("cashout_spread must be a number")
    spread = float(cashout_spread)
    if not isfinite(spread) or spread < 0 or spread > 1:
        raise MonteCarloError("cashout_spread must be in [0, 1]")
    if not all(
        hasattr(scenario, field)
        for field in ("id", "name", "version", "budget", "seed", "assumptions", "with_assumptions")
    ):
        raise MonteCarloError("scenario must implement the perturbed scenario contract")
    run_seed = scenario.seed if seed is None else seed
    if not isinstance(run_seed, int) or isinstance(run_seed, bool) or run_seed < 0:
        raise MonteCarloError("seed must be a non-negative integer")

    base_rate = scenario.assumptions.get("cashout_rate", 0.8)
    if not isinstance(base_rate, (int, float)) or isinstance(base_rate, bool):
        raise MonteCarloError("scenario assumption cashout_rate must be a number")
    base = float(base_rate)
    if not isfinite(base) or not 0.0 <= base <= 1.0:
        raise MonteCarloError("scenario assumption cashout_rate must be in [0, 1]")

    rng = random.Random(run_seed)
    outcomes: list[DeliveryTrial] = []
    for index in range(trials):
        rate = min(1.0, max(0.0, rng.gauss(base, spread)))
        variant = scenario.with_assumptions({**scenario.assumptions, "cashout_rate": rate})
        run = run_scenario(variant, programs, region_floors)
        outcomes.append(
            DeliveryTrial(
                index=index,
                cashout_rate=rate,
                seed=run_seed,
                objective_value=float(run.objective_value),
                success=bool(run.success),
            )
        )

    objectives = sorted(entry.objective_value for entry in outcomes)
    return MonteCarloResult(
        scenario_id=scenario.id,
        scenario_version=scenario.version,
        scenario_fingerprint=scenario.fingerprint(),
        trials=trials,
        seed=run_seed,
        cashout_spread=spread,
        mean_cashout_rate=sum(entry.cashout_rate for entry in outcomes) / trials,
        mean_objective=sum(objectives) / trials,
        p10_objective=_percentile(objectives, 0.1),
        p50_objective=_percentile(objectives, 0.5),
        p90_objective=_percentile(objectives, 0.9),
        successful_trials=sum(1 for entry in outcomes if entry.success),
        results=tuple(outcomes),
    )


__all__ = [
    "DEFAULT_CASHOUT_SPREAD",
    "DEFAULT_TRIALS",
    "DeliveryTrial",
    "MonteCarloError",
    "MonteCarloResult",
    "PerturbedScenario",
    "simulate_delivery",
]
