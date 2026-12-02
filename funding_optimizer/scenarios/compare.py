"""Compare scenario runs side by side with deltas (issue #44).

Consumes the typed output of the scenario runner (#43) through a structural
contract, so comparison does not depend on how a run was produced. It
persists the scenario versions/fingerprints in the result and reports
per-program allocation deltas and forecast deltas against a baseline.

The optimizer recommends allocations. It never signs or submits payouts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


class ScenarioRunLike(Protocol):
    """Read-only shape of a scenario run result (#43)."""

    @property
    def scenario_id(self) -> str: ...

    @property
    def name(self) -> str: ...

    @property
    def schema_version(self) -> int: ...

    @property
    def fingerprint(self) -> str: ...

    @property
    def seed(self) -> int: ...

    @property
    def allocation(self) -> Mapping[str, float]: ...

    @property
    def objective_value(self) -> float: ...

    @property
    def success(self) -> bool: ...

    @property
    def forecast(self) -> Mapping[str, float]: ...

    @property
    def model_versions(self) -> Mapping[str, str]: ...


class ScenarioComparisonError(ValueError):
    """Raised when scenario runs cannot be compared."""


@dataclass(frozen=True)
class AllocationDelta:
    """Difference in one program's allocation between two scenarios.

    Units: amounts are in asset units; ``delta_pct`` is a fraction of the
    baseline amount, or 0 when the baseline had no allocation.
    """

    key: str
    asset: str
    program: str
    baseline_amount: float
    compared_amount: float
    delta: float
    delta_pct: float


@dataclass(frozen=True)
class ScenarioComparison:
    """Side-by-side comparison of a baseline and an alternative run."""

    baseline_id: str
    baseline_name: str
    baseline_version: int
    baseline_fingerprint: str
    compared_id: str
    compared_name: str
    compared_version: int
    compared_fingerprint: str
    seed_consistent: bool
    objective_delta: float
    allocation_deltas: Sequence[AllocationDelta]
    forecast_deltas: Mapping[str, float]
    added_programs: Sequence[str]
    removed_programs: Sequence[str]

    def as_dict(self) -> dict[str, object]:
        return {
            "baseline": {
                "id": self.baseline_id,
                "name": self.baseline_name,
                "schema_version": self.baseline_version,
                "fingerprint": self.baseline_fingerprint,
            },
            "compared": {
                "id": self.compared_id,
                "name": self.compared_name,
                "schema_version": self.compared_version,
                "fingerprint": self.compared_fingerprint,
            },
            "units": {"amount": "asset units", "delta_pct": "fraction"},
            "seed_consistent": self.seed_consistent,
            "objective_delta": self.objective_delta,
            "allocation_deltas": [
                {
                    "key": entry.key,
                    "asset": entry.asset,
                    "program": entry.program,
                    "baseline_amount": entry.baseline_amount,
                    "compared_amount": entry.compared_amount,
                    "delta": entry.delta,
                    "delta_pct": entry.delta_pct,
                }
                for entry in self.allocation_deltas
            ],
            "forecast_deltas": dict(self.forecast_deltas),
            "added_programs": list(self.added_programs),
            "removed_programs": list(self.removed_programs),
        }


def _validate_run(run: ScenarioRunLike, label: str) -> None:
    required = (
        "scenario_id",
        "name",
        "schema_version",
        "fingerprint",
        "seed",
        "allocation",
        "objective_value",
        "success",
        "forecast",
    )
    if not all(hasattr(run, field) for field in required):
        raise ScenarioComparisonError(f"{label} must be a scenario run result")
    if not run.success:
        raise ScenarioComparisonError(f"{label} run did not succeed")
    if not isinstance(run.allocation, Mapping):
        raise ScenarioComparisonError(f"{label} allocation must be a mapping")


def compare_scenarios(
    baseline: ScenarioRunLike,
    compared: ScenarioRunLike,
) -> ScenarioComparison:
    """Computes deltas of ``compared`` against ``baseline``.

    Allocation keys are ``ASSET:program`` as produced by the runner (#43).
    A key present in only one run is reported with 0 for the missing side,
    and appears in ``added_programs`` / ``removed_programs``. Forecast keys
    are compared in the same way. Output ordering is deterministic.
    """
    _validate_run(baseline, "baseline")
    _validate_run(compared, "compared")

    keys = sorted(set(baseline.allocation) | set(compared.allocation))
    deltas: list[AllocationDelta] = []
    for key in keys:
        base_amount = float(baseline.allocation.get(key, 0.0))
        compared_amount = float(compared.allocation.get(key, 0.0))
        delta = compared_amount - base_amount
        pct = delta / base_amount if base_amount > 0 else 0.0
        asset, _, program = key.partition(":")
        deltas.append(
            AllocationDelta(
                key=key,
                asset=asset,
                program=program,
                baseline_amount=base_amount,
                compared_amount=compared_amount,
                delta=delta,
                delta_pct=pct,
            )
        )

    forecast_keys = sorted(set(baseline.forecast) | set(compared.forecast))
    forecast_deltas = {
        key: float(compared.forecast.get(key, 0.0)) - float(baseline.forecast.get(key, 0.0))
        for key in forecast_keys
    }

    baseline_keys = set(baseline.allocation)
    compared_keys = set(compared.allocation)
    return ScenarioComparison(
        baseline_id=baseline.scenario_id,
        baseline_name=baseline.name,
        baseline_version=baseline.schema_version,
        baseline_fingerprint=baseline.fingerprint,
        compared_id=compared.scenario_id,
        compared_name=compared.name,
        compared_version=compared.schema_version,
        compared_fingerprint=compared.fingerprint,
        seed_consistent=baseline.seed == compared.seed,
        objective_delta=float(compared.objective_value) - float(baseline.objective_value),
        allocation_deltas=tuple(deltas),
        forecast_deltas=forecast_deltas,
        added_programs=tuple(sorted(compared_keys - baseline_keys)),
        removed_programs=tuple(sorted(baseline_keys - compared_keys)),
    )


def compare_scenario_set(
    runs: Sequence[ScenarioRunLike],
    *,
    baseline_index: int = 0,
) -> tuple[ScenarioComparison, ...]:
    """Compares every run in ``runs`` against the selected baseline run."""
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise ScenarioComparisonError("runs must be a sequence of scenario results")
    if len(runs) < 2:
        raise ScenarioComparisonError("at least two runs are required")
    if not isinstance(baseline_index, int) or not 0 <= baseline_index < len(runs):
        raise ScenarioComparisonError("baseline_index is out of range")
    baseline = runs[baseline_index]
    return tuple(
        compare_scenarios(baseline, run)
        for index, run in enumerate(runs)
        if index != baseline_index
    )


__all__ = [
    "AllocationDelta",
    "ScenarioComparison",
    "ScenarioComparisonError",
    "ScenarioRunLike",
    "compare_scenario_set",
    "compare_scenarios",
]
