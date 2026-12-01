"""What-if budget and schedule shifts (issue #46).

Builds variant scenario documents from a validated baseline (#42), applies a
budget multiplier and/or a schedule shift, and runs each variant through the
deterministic scenario runner (#43). Variants keep the baseline's schema
version and seed, so repeated runs with the same input are identical.

The optimizer recommends allocations. It never signs or submits payouts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any, Protocol

from funding_optimizer.models import Budget
from funding_optimizer.optimizer.constraints import Program, RegionFloor
from funding_optimizer.optimizer.schedule import BudgetPhase, BudgetSchedule
from funding_optimizer.scenarios.runner import ScenarioLike, run_scenario


class WhatIfError(ValueError):
    """Raised when a what-if shift is invalid."""


@dataclass(frozen=True)
class BudgetShift:
    """Multiplicative change applied to every asset in the budget.

    Units: ``multiplier`` is a positive fraction/ratio (1 leaves the budget
    unchanged).
    """

    multiplier: float

    def __post_init__(self) -> None:
        if isinstance(self.multiplier, bool) or not isinstance(self.multiplier, (int, float)):
            raise WhatIfError("budget multiplier must be a number")
        value = float(self.multiplier)
        if not isfinite(value) or value <= 0:
            raise WhatIfError("budget multiplier must be positive and finite")
        object.__setattr__(self, "multiplier", value)

    def apply(self, budget: Budget) -> Budget:
        """Returns a Budget with every asset amount scaled by the multiplier."""
        return Budget(
            amounts={asset: amount * self.multiplier for asset, amount in budget.amounts.items()}
        )


@dataclass(frozen=True)
class ScheduleShift:
    """Ordered schedule phases replacing a scenario's schedule.

    Units: phase amounts are in asset units.
    """

    phases: Sequence[BudgetPhase]

    def __post_init__(self) -> None:
        if not self.phases:
            raise WhatIfError("ScheduleShift requires at least one phase")
        try:
            schedule = BudgetSchedule(self.phases)
        except (TypeError, ValueError) as exc:
            raise WhatIfError(f"invalid schedule shift: {exc}") from exc
        object.__setattr__(self, "phases", tuple(schedule.phases))

    @property
    def schedule(self) -> BudgetSchedule:
        return BudgetSchedule(self.phases)

    @property
    def total(self) -> float:
        return self.schedule.total


class WhatIfScenario(Protocol):
    """A scenario document that can produce shifted variants (#42)."""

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

    def with_variant(
        self,
        identifier: str,
        name: str,
        budget: Budget,
        assumptions: Any,
    ) -> ScenarioLike: ...


@dataclass(frozen=True)
class WhatIfResult:
    """One what-if variant's deterministic run."""

    variant_id: str
    variant_name: str
    baseline_id: str
    baseline_fingerprint: str
    schema_version: int
    seed: int
    budget_multiplier: float
    schedule_total: float | None
    run: Any

    def as_dict(self) -> dict[str, object]:
        return {
            "variant_id": self.variant_id,
            "variant_name": self.variant_name,
            "baseline_id": self.baseline_id,
            "baseline_fingerprint": self.baseline_fingerprint,
            "schema_version": self.schema_version,
            "seed": self.seed,
            "budget_multiplier": self.budget_multiplier,
            "schedule_total": self.schedule_total,
            "run": self.run.as_dict(),
        }


def build_what_if_scenario(
    baseline: WhatIfScenario,
    *,
    budget_shift: BudgetShift | None = None,
    schedule_shift: ScheduleShift | None = None,
    variant_id: str | None = None,
    variant_name: str | None = None,
) -> ScenarioLike:
    """Builds a validated variant document without running any solver.

    A budget shift scales every asset; a schedule shift is recorded in the
    variant's assumptions as an ordered list of phase descriptors so the
    scenario version and seed remain traceable.
    """
    if not all(
        hasattr(baseline, field)
        for field in ("id", "name", "version", "budget", "seed", "with_variant")
    ):
        raise WhatIfError("baseline must support the what-if scenario contract")

    budget = baseline.budget
    if budget_shift is not None:
        if not isinstance(budget_shift, BudgetShift):
            raise WhatIfError("budget_shift must be a BudgetShift")
        budget = budget_shift.apply(budget)

    assumptions = dict(baseline.assumptions)
    if schedule_shift is not None:
        if not isinstance(schedule_shift, ScheduleShift):
            raise WhatIfError("schedule_shift must be a ScheduleShift")
        assumptions["schedule"] = [
            {"id": phase.id, "amount": phase.amount} for phase in schedule_shift.phases
        ]

    identifier = variant_id or f"{baseline.id}-what-if"
    name = variant_name or f"{baseline.name} (what-if)"
    return baseline.with_variant(identifier, name, budget, assumptions)


def run_what_if(
    baseline: WhatIfScenario,
    programs: Sequence[Program],
    region_floors: Sequence[RegionFloor] = (),
    *,
    budget_shift: BudgetShift | None = None,
    schedule_shift: ScheduleShift | None = None,
    variant_id: str | None = None,
    variant_name: str | None = None,
) -> WhatIfResult:
    """Builds a what-if variant and runs it through the scenario pipeline (#43)."""
    variant = build_what_if_scenario(
        baseline,
        budget_shift=budget_shift,
        schedule_shift=schedule_shift,
        variant_id=variant_id,
        variant_name=variant_name,
    )
    run = run_scenario(variant, programs, region_floors, tie_break=True)
    return WhatIfResult(
        variant_id=run.scenario_id,
        variant_name=run.name,
        baseline_id=baseline.id,
        baseline_fingerprint=baseline.fingerprint(),
        schema_version=baseline.version,
        seed=baseline.seed,
        budget_multiplier=budget_shift.multiplier if budget_shift else 1.0,
        schedule_total=schedule_shift.total if schedule_shift else None,
        run=run,
    )


__all__ = [
    "BudgetShift",
    "ScheduleShift",
    "WhatIfError",
    "WhatIfResult",
    "WhatIfScenario",
    "build_what_if_scenario",
    "run_what_if",
]
