"""Grant round models and lifecycle states (issue #52).

Grant rounds and eligibility decisions are represented explicitly so they can
be audited. State transitions are validated, evidence behind each decision is
preserved, and no funder policy is hard-coded.

The optimizer recommends allocations. It never signs or submits payouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

ROUND_STATES = ("draft", "open", "scoring", "decided", "archived")
ALLOWED_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "draft": ("open", "archived"),
    "open": ("scoring", "archived"),
    "scoring": ("decided",),
    "decided": ("archived",),
    "archived": (),
}


class GrantModelError(ValueError):
    """Raised when a grant model is invalid or a transition is illegal."""


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GrantModelError(f"{label} must be a non-empty string")
    return value.strip()


def _timestamp(value: Any, label: str) -> str:
    if isinstance(value, datetime):
        moment = value if value.tzinfo else value.replace(tzinfo=UTC)
        return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise GrantModelError(f"{label} must be an ISO-8601 timestamp") from exc
        return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")
    raise GrantModelError(f"{label} must be a datetime or ISO-8601 string")


@dataclass(frozen=True)
class EligibilityEvidence:
    """One evidence item preserved with an eligibility decision."""

    rule_id: str
    passed: bool
    detail: str
    source: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "rule_id", _text(self.rule_id, "rule_id"))
        object.__setattr__(self, "detail", _text(self.detail, "detail"))
        object.__setattr__(self, "source", _text(self.source, "source"))
        if not isinstance(self.passed, bool):
            raise GrantModelError("passed must be a boolean")

    def as_dict(self) -> dict[str, object]:
        return {
            "rule_id": self.rule_id,
            "passed": self.passed,
            "detail": self.detail,
            "source": self.source,
        }


@dataclass(frozen=True)
class GrantApplication:
    """A grant application with preserved, non-PII evidence."""

    id: str
    program: str
    submitted_at: str
    evidence: tuple[EligibilityEvidence, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _text(self.id, "application id"))
        object.__setattr__(self, "program", _text(self.program, "program"))
        object.__setattr__(self, "submitted_at", _timestamp(self.submitted_at, "submitted_at"))
        if not isinstance(self.evidence, tuple):
            object.__setattr__(self, "evidence", tuple(self.evidence))

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "program": self.program,
            "submitted_at": self.submitted_at,
            "evidence": [item.as_dict() for item in self.evidence],
        }


@dataclass
class GrantRound:
    """A grant round with an explicit lifecycle state."""

    id: str
    name: str
    state: str = "draft"
    opened_at: str | None = None
    closed_at: str | None = None
    applications: tuple[GrantApplication, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.id = _text(self.id, "round id")
        self.name = _text(self.name, "round name")
        if self.state not in ROUND_STATES:
            raise GrantModelError(f"unknown round state {self.state!r}")
        if self.opened_at is not None:
            self.opened_at = _timestamp(self.opened_at, "opened_at")
        if self.closed_at is not None:
            self.closed_at = _timestamp(self.closed_at, "closed_at")
        self.applications = tuple(self.applications)

    def transition(self, target: str, at: datetime | str | None = None) -> None:
        """Moves the round to `target`, enforcing allowed transitions."""
        target = _text(target, "target state")
        if target not in ROUND_STATES:
            raise GrantModelError(f"unknown round state {target!r}")
        if target not in ALLOWED_TRANSITIONS[self.state]:
            raise GrantModelError(f"illegal grant round transition {self.state!r} -> {target!r}")
        moment = _timestamp(at or datetime.now(UTC), "transition time")
        if target == "open":
            self.opened_at = moment
        if target in ("decided", "archived") and self.closed_at is None:
            self.closed_at = moment
        self.state = target

    def add_application(self, application: GrantApplication) -> None:
        """Adds an application while the round is open."""
        if self.state != "open":
            raise GrantModelError("applications can only be added to an open round")
        if not isinstance(application, GrantApplication):
            raise GrantModelError("application must be a GrantApplication")
        if any(item.id == application.id for item in self.applications):
            raise GrantModelError(f"duplicate application id {application.id!r}")
        self.applications = (*self.applications, application)

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "state": self.state,
            "opened_at": self.opened_at,
            "closed_at": self.closed_at,
            "applications": [item.as_dict() for item in self.applications],
        }


__all__ = [
    "ALLOWED_TRANSITIONS",
    "ROUND_STATES",
    "EligibilityEvidence",
    "GrantApplication",
    "GrantModelError",
    "GrantRound",
]
