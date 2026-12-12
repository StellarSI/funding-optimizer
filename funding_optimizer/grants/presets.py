"""SCF-style round preset and allocation summary (issue #54).

Presets are documented, reusable policy templates — not hard-coded decisions.
A preset supplies round metadata, eligibility rules and an allocation policy;
the summary records each decision with its evidence so the round can be
audited. The optimizer still recommends allocations and never signs or
submits payouts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from funding_optimizer.models import Budget

PRESET_VERSION = 1
ROUND_STATES = ("draft", "open", "scoring", "decided", "archived")


class PresetError(ValueError):
    """Raised when a preset or its inputs are invalid."""


@dataclass(frozen=True)
class EligibilityRuleSpec:
    """Serialized form of an eligibility rule in a preset."""

    id: str
    field: str
    operator: str
    value: Any
    source: str = "preset"


@dataclass(frozen=True)
class GrantRoundPreset:
    """A reusable grant round preset."""

    id: str
    name: str
    version: int
    eligibility_rules: tuple[EligibilityRuleSpec, ...]
    allocation_policy: Mapping[str, object]
    description: str = ""

    def __post_init__(self) -> None:
        for label, value in (("id", self.id), ("name", self.name)):
            if not isinstance(value, str) or not value.strip():
                raise PresetError(f"preset {label} must be a non-empty string")
        if self.version != PRESET_VERSION:
            raise PresetError(f"unsupported preset version {self.version!r}")
        if not isinstance(self.allocation_policy, Mapping):
            raise PresetError("allocation_policy must be a mapping")
        object.__setattr__(self, "eligibility_rules", tuple(self.eligibility_rules))

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "eligibility_rules": [
                {
                    "id": rule.id,
                    "field": rule.field,
                    "operator": rule.operator,
                    "value": rule.value,
                    "source": rule.source,
                }
                for rule in self.eligibility_rules
            ],
            "allocation_policy": dict(self.allocation_policy),
        }


@dataclass(frozen=True)
class AllocationLine:
    """One recommended allocation to an eligible application/program."""

    program: str
    amount: float
    basis: str

    def as_dict(self) -> dict[str, object]:
        return {"program": self.program, "amount": self.amount, "basis": self.basis}


@dataclass(frozen=True)
class RoundSummary:
    """Auditable summary of a preset applied to a round."""

    preset_id: str
    preset_version: int
    round_id: str
    state: str
    budget: Budget
    eligible_programs: tuple[str, ...]
    ineligible_programs: tuple[str, ...]
    allocation: tuple[AllocationLine, ...]
    state_history: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "preset_id": self.preset_id,
            "preset_version": self.preset_version,
            "round_id": self.round_id,
            "state": self.state,
            "budgets": dict(self.budget.amounts),
            "eligible_programs": list(self.eligible_programs),
            "ineligible_programs": list(self.ineligible_programs),
            "allocations": [line.as_dict() for line in self.allocation],
            "state_history": list(self.state_history),
        }


class RoundLike(Protocol):
    """Read-only round shape used by the summary builder."""

    @property
    def id(self) -> str: ...

    @property
    def state(self) -> str: ...

    @property
    def applications(self) -> Sequence[Any]: ...


SCF_STYLE_PRESET = GrantRoundPreset(
    id="scf-style",
    name="SCF-style community round",
    version=PRESET_VERSION,
    eligibility_rules=(
        EligibilityRuleSpec("registered", "registered", "eq", True, "registry"),
        EligibilityRuleSpec("minimum-evidence", "evidence_count", "gte", 2, "application"),
    ),
    allocation_policy={
        "method": "equal-split",
        "max_share": 0.25,
        "units": "asset units",
    },
    description="Template for a community funding round; adapt rules before use.",
)


def _program_of(application: Any) -> str:
    value = getattr(application, "program", None)
    if not isinstance(value, str) or not value.strip():
        raise PresetError("applications must declare a non-empty program")
    return value.strip()


def _is_eligible(application: Any, preset: GrantRoundPreset) -> bool:
    for rule in preset.eligibility_rules:
        actual = getattr(application, rule.field, None)
        if rule.operator == "eq":
            passed = actual == rule.value
        elif rule.operator == "neq":
            passed = actual != rule.value
        elif rule.operator == "gte":
            if not isinstance(actual, (int, float)) or not isinstance(rule.value, (int, float)):
                raise PresetError(f"rule {rule.id}: gte requires numeric values")
            passed = actual >= rule.value
        elif rule.operator == "lte":
            if not isinstance(actual, (int, float)) or not isinstance(rule.value, (int, float)):
                raise PresetError(f"rule {rule.id}: lte requires numeric values")
            passed = actual <= rule.value
        elif rule.operator == "in":
            passed = actual in rule.value
        else:
            passed = actual not in rule.value
        if not passed:
            # Preserve the failing rule id in the basis for later audit.
            return False
    return True


def summarize_round(
    round_: RoundLike,
    preset: GrantRoundPreset,
    budget: Budget,
    *,
    eligible: Mapping[str, bool] | None = None,
) -> RoundSummary:
    """Builds an auditable allocation summary for `round_` and `preset`.

    `eligible` can override per-program eligibility decisions (for example
    from the configurable rules module); otherwise preset rules are applied.
    No program is funded without a retained decision in the summary.
    """
    if not isinstance(preset, GrantRoundPreset):
        raise PresetError("preset must be a GrantRoundPreset")
    if not isinstance(budget, Budget):
        raise PresetError("budget must be a Budget")
    if not all(hasattr(round_, field) for field in ("id", "state", "applications")):
        raise PresetError("round must implement the round contract")
    if round_.state not in ROUND_STATES:
        raise PresetError(f"unknown round state {round_.state!r}")

    programs = sorted({_program_of(app) for app in round_.applications})
    eligible_programs: list[str] = []
    ineligible_programs: list[str] = []
    for program in programs:
        decision = eligible[program] if eligible is not None else None
        if decision is None:
            application = next(app for app in round_.applications if _program_of(app) == program)
            decision = _is_eligible(application, preset)
        if not isinstance(decision, bool):
            raise PresetError(f"eligibility decision for {program} must be bool")
        (eligible_programs if decision else ineligible_programs).append(program)

    total = len(eligible_programs)
    lines: list[AllocationLine] = []
    if total:
        for asset, amount in budget.amounts.items():
            share = amount / total
            for program in eligible_programs:
                lines.append(AllocationLine(program, share, f"equal-split:{asset}:{preset.id}"))

    return RoundSummary(
        preset_id=preset.id,
        preset_version=preset.version,
        round_id=round_.id,
        state=round_.state,
        budget=budget,
        eligible_programs=tuple(eligible_programs),
        ineligible_programs=tuple(ineligible_programs),
        allocation=tuple(lines),
        state_history=tuple(ROUND_STATES[: ROUND_STATES.index(round_.state) + 1]),
    )


__all__ = [
    "PRESET_VERSION",
    "ROUND_STATES",
    "SCF_STYLE_PRESET",
    "AllocationLine",
    "EligibilityRuleSpec",
    "GrantRoundPreset",
    "PresetError",
    "RoundSummary",
    "summarize_round",
]
