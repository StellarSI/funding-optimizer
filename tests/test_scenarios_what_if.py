"""Tests for what-if budget and schedule shifts (issue #46)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pytest

from funding_optimizer.models import Budget
from funding_optimizer.optimizer.constraints import Program, RegionFloor
from funding_optimizer.optimizer.schedule import BudgetPhase
from funding_optimizer.scenarios.runner import ScenarioLike
from funding_optimizer.scenarios.what_if import (
    BudgetShift,
    ScheduleShift,
    WhatIfError,
    build_what_if_scenario,
    run_what_if,
)

PROGRAMS = [
    Program(id="cash-ng", region="Africa", expected_reach=12.0, min_share=0.2),
    Program(id="edu-ke", region="Africa", expected_reach=4.5, min_share=0.1),
]
FLOORS = [RegionFloor(region="Africa", floor=0.5)]


@dataclass(frozen=True)
class StubScenario:
    budget: Budget = None  # type: ignore[assignment]
    assumptions: dict[str, object] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(self, "budget", self.budget or Budget(total=100_000, asset="USDC"))
        object.__setattr__(self, "assumptions", self.assumptions or {"cashout_rate": 0.8})

    @property
    def id(self) -> str:
        return "baseline"

    @property
    def name(self) -> str:
        return "Baseline"

    @property
    def version(self) -> int:
        return 1

    @property
    def seed(self) -> int:
        return 42

    @property
    def model_versions(self) -> dict[str, str]:
        return {"forecast": "v1"}

    def fingerprint(self) -> str:
        return f"fp-{self.budget.total}-{self.seed}"

    def with_variant(
        self, identifier: str, name: str, budget: Budget, assumptions: dict[str, object]
    ) -> ScenarioLike:
        return VariantScenario(identifier, name, budget, assumptions, self.seed)


@dataclass(frozen=True)
class VariantScenario:
    identifier: str
    name: str
    budget: Budget
    assumptions: dict[str, object]
    seed: int

    @property
    def id(self) -> str:
        return self.identifier

    @property
    def version(self) -> int:
        return 1

    @property
    def model_versions(self) -> dict[str, str]:
        return {"forecast": "v1"}

    def fingerprint(self) -> str:
        return f"fp-{self.budget.total}-{self.seed}"


def test_budget_shift_scales_every_asset() -> None:
    shift = BudgetShift(1.5)
    budget = Budget(amounts={"USDC": 100_000, "XLM": 1_000_000})
    scaled = shift.apply(budget)
    assert scaled.amount("USDC") == pytest.approx(150_000)
    assert scaled.amount("XLM") == pytest.approx(1_500_000)


def test_schedule_shift_records_an_ordered_schedule() -> None:
    shift = ScheduleShift(
        [
            BudgetPhase(id="phase-1", amount=40_000),
            BudgetPhase(id="phase-2", amount=60_000),
        ]
    )
    assert shift.total == pytest.approx(100_000)
    assert shift.schedule.phase_ids == ("phase-1", "phase-2")

    scenario = build_what_if_scenario(StubScenario(), schedule_shift=shift)
    schedule = cast(list[dict[str, object]], scenario.assumptions["schedule"])
    assert [phase["id"] for phase in schedule] == ["phase-1", "phase-2"]


def test_run_what_if_is_deterministic_and_keeps_provenance() -> None:
    shift = BudgetShift(2.0)
    first = run_what_if(
        StubScenario(),
        PROGRAMS,
        FLOORS,
        budget_shift=shift,
        variant_id="doubled",
    )
    second = run_what_if(
        StubScenario(),
        PROGRAMS,
        FLOORS,
        budget_shift=shift,
        variant_id="doubled",
    )

    assert first == second
    assert first.variant_id == "doubled"
    assert first.variant_name == "Baseline (what-if)"
    assert first.baseline_id == "baseline"
    assert first.baseline_fingerprint == StubScenario().fingerprint()
    assert first.schema_version == 1
    assert first.seed == 42
    assert first.budget_multiplier == 2.0
    assert first.schedule_total is None
    assert first.run.success is True
    assert sum(first.run.allocation.values()) == pytest.approx(200_000)

    as_dict = first.as_dict()
    assert cast(dict[str, object], as_dict["run"])["scenario_id"] == "doubled"


def test_invalid_inputs_raise() -> None:
    with pytest.raises(WhatIfError):
        BudgetShift(0)
    with pytest.raises(WhatIfError):
        ScheduleShift([])
    with pytest.raises(WhatIfError):
        build_what_if_scenario(StubScenario(), budget_shift=cast(BudgetShift, "bad"))
    with pytest.raises(WhatIfError):
        build_what_if_scenario(cast(StubScenario, object()))
