"""Configurable grant eligibility rules (issue #53).

Rules are data, not hard-coded funder policy: each rule has an id, a field
to inspect, an operator and an expected value. Evaluation is deterministic and
returns preserved evidence for every rule so a decision can be audited.

The optimizer recommends allocations. It never signs or submits payouts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

ELIGIBILITY_OPERATORS = ("eq", "neq", "gte", "lte", "in", "not_in")


class EligibilityError(ValueError):
    """Raised when rules or application data are invalid."""


@dataclass(frozen=True)
class EligibilityRule:
    """One configurable eligibility rule."""

    id: str
    field: str
    operator: str
    value: Any
    source: str = "policy"

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise EligibilityError("rule id must be a non-empty string")
        if not isinstance(self.field, str) or not self.field.strip():
            raise EligibilityError("rule field must be a non-empty string")
        if self.operator not in ELIGIBILITY_OPERATORS:
            raise EligibilityError(
                f"unknown eligibility operator {self.operator!r}; "
                f"expected one of {', '.join(ELIGIBILITY_OPERATORS)}"
            )
        if self.operator in ("in", "not_in") and not isinstance(self.value, (list, tuple, set)):
            raise EligibilityError(f"operator {self.operator} requires a collection value")
        object.__setattr__(self, "id", self.id.strip())
        object.__setattr__(self, "field", self.field.strip())


@dataclass(frozen=True)
class RuleOutcome:
    """Result of one rule, retained as evidence."""

    rule_id: str
    passed: bool
    detail: str
    source: str

    def as_dict(self) -> dict[str, object]:
        return {
            "rule_id": self.rule_id,
            "passed": self.passed,
            "detail": self.detail,
            "source": self.source,
        }


@dataclass(frozen=True)
class EligibilityDecision:
    """Aggregate decision with all rule evidence."""

    eligible: bool
    outcomes: tuple[RuleOutcome, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "eligible": self.eligible,
            "outcomes": [entry.as_dict() for entry in self.outcomes],
        }


class ApplicationLike(Protocol):
    """Read-only application shape evaluated by the rules."""

    @property
    def id(self) -> str: ...

    @property
    def program(self) -> str: ...

    @property
    def evidence(self) -> tuple[Any, ...]: ...


def _field_value(application: ApplicationLike, field: str) -> Any:
    if field == "id":
        return application.id
    if field == "program":
        return application.program
    if field == "evidence_count":
        return len(application.evidence)
    # Applications may carry additional scalar attributes supplied by callers.
    return getattr(application, field, None)


def evaluate_rule(rule: EligibilityRule, application: ApplicationLike) -> RuleOutcome:
    """Evaluates one rule and returns a self-describing outcome."""
    if not all(hasattr(application, attr) for attr in ("id", "program", "evidence")):
        raise EligibilityError("application must implement the grant application contract")
    value = _field_value(application, rule.field)
    expected = rule.value

    if rule.operator == "eq":
        passed = value == expected
    elif rule.operator == "neq":
        passed = value != expected
    elif rule.operator == "gte":
        if not isinstance(value, (int, float)) or not isinstance(expected, (int, float)):
            raise EligibilityError(f"rule {rule.id}: gte requires numeric values")
        passed = value >= expected
    elif rule.operator == "lte":
        if not isinstance(value, (int, float)) or not isinstance(expected, (int, float)):
            raise EligibilityError(f"rule {rule.id}: lte requires numeric values")
        passed = value <= expected
    elif rule.operator == "in":
        passed = value in expected
    else:
        passed = value not in expected

    detail = f"{rule.field} {rule.operator} {expected!r} (actual {value!r})"
    return RuleOutcome(rule.id, passed, detail, rule.source)


def evaluate_eligibility(
    application: ApplicationLike,
    rules: tuple[EligibilityRule, ...] | list[EligibilityRule],
    *,
    require_all: bool = True,
) -> EligibilityDecision:
    """Evaluates all rules and preserves every outcome as evidence."""
    if not isinstance(rules, (list, tuple)):
        raise EligibilityError("rules must be a sequence of EligibilityRule")
    outcomes = tuple(evaluate_rule(rule, application) for rule in rules)
    eligible = (
        all(item.passed for item in outcomes)
        if require_all
        else any(item.passed for item in outcomes)
    )
    return EligibilityDecision(eligible=eligible, outcomes=outcomes)


__all__ = [
    "ELIGIBILITY_OPERATORS",
    "EligibilityDecision",
    "EligibilityError",
    "EligibilityRule",
    "RuleOutcome",
    "evaluate_eligibility",
    "evaluate_rule",
]
