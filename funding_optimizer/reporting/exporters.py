"""Export impact reports as CSV and JSON (issue #49).

Exports the validated report schema (#47) with stable column names and
documented units. The base exporter is independent of any HTML rendering
(#50). Provenance fields are preserved and raw PII/secrets are excluded.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from typing import Protocol, cast

from funding_optimizer.reporting.schema import FORBIDDEN_FIELD_NAMES

EXPORT_FORMAT_VERSION = 1

ALLOCATION_COLUMNS = ("asset", "program", "amount", "evidence")
UNITS = {"amount": "asset units", "evidence": "on-chain transaction hashes"}


class ReportLike(Protocol):
    """Read-only report shape consumed by the exporters."""

    @property
    def id(self) -> str: ...

    @property
    def version(self) -> int: ...

    @property
    def budget(self) -> Mapping[str, float]: ...

    @property
    def allocations(self) -> Sequence[object]: ...

    @property
    def assumptions(self) -> Mapping[str, object]: ...

    @property
    def model_versions(self) -> Mapping[str, str]: ...

    @property
    def provenance(self) -> Mapping[str, object]: ...

    def fingerprint(self) -> str: ...

    def as_dict(self) -> dict[str, object]: ...


class ExportError(ValueError):
    """Raised when a report cannot be exported safely."""


def _validate(report: object) -> ReportLike:
    required = (
        "id",
        "version",
        "budget",
        "allocations",
        "assumptions",
        "model_versions",
        "provenance",
        "fingerprint",
        "as_dict",
    )
    if not all(hasattr(report, field) for field in required):
        raise ExportError("report must implement the report schema contract")
    return report  # type: ignore[return-value]


def _as_mapping(value: object) -> Mapping[str, object]:
    """Accepts mappings and report value objects exposing ``as_dict()``."""
    if isinstance(value, Mapping):
        return value
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        result = as_dict()
        if isinstance(result, Mapping):
            return result
    amounts = getattr(value, "amounts", None)
    if isinstance(amounts, Mapping):
        return amounts
    raise ExportError(f"unsupported report value: {type(value).__name__}")


def _safe_mapping(values: Mapping[str, object], label: str) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not key.strip():
            raise ExportError(f"{label} keys must be non-empty strings")
        if key.strip().lower() in FORBIDDEN_FIELD_NAMES:
            raise ExportError(f"{label} must not contain {key!r}")
        if isinstance(value, Mapping):
            result[key.strip()] = _safe_mapping(value, f"{label}.{key}")
            continue
        result[key.strip()] = value
    return result


def build_export_document(report: object) -> dict[str, object]:
    """Builds a safe, stable export document from a report."""
    source = _validate(report)
    payload = source.as_dict()
    allocations = payload.get("allocations", [])
    if not isinstance(allocations, Sequence) or isinstance(allocations, (str, bytes)):
        raise ExportError("report allocations must be a sequence")

    safe_lines: list[dict[str, object]] = []
    for index, raw in enumerate(allocations):
        try:
            line = _as_mapping(raw)
        except ExportError as exc:
            raise ExportError(f"allocations[{index}]: {exc}") from exc
        evidence = line.get("evidence", ())
        if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
            raise ExportError(f"allocations[{index}].evidence must be a sequence")
        safe_lines.append(
            {
                "asset": line.get("asset", ""),
                "program": line.get("program", ""),
                "amount": line.get("amount", 0),
                "evidence": list(evidence),
            }
        )

    return {
        "format_version": EXPORT_FORMAT_VERSION,
        "report_id": source.id,
        "schema_version": source.version,
        "fingerprint": source.fingerprint(),
        "budgets": dict(_as_mapping(source.budget)),
        "allocations": safe_lines,
        "assumptions": _safe_mapping(source.assumptions, "assumptions"),
        "model_versions": dict(source.model_versions),
        "provenance": _safe_mapping(source.provenance, "provenance"),
        "units": dict(UNITS),
    }


def export_json(report: object) -> str:
    """Returns a deterministic pretty-printed JSON export."""
    document = build_export_document(report)
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False)


def export_csv(report: object) -> str:
    """Returns a CSV export with one row per allocation line.

    Provenance, assumptions and model versions are emitted as prefixed
    comment lines so they survive a plain CSV round trip.
    """
    document = build_export_document(report)
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow([f"# format_version={EXPORT_FORMAT_VERSION}"])
    writer.writerow([f"# report_id={document['report_id']}"])
    writer.writerow([f"# schema_version={document['schema_version']}"])
    writer.writerow([f"# fingerprint={document['fingerprint']}"])
    provenance = cast(dict[str, object], document["provenance"])
    model_versions = cast(dict[str, str], document["model_versions"])
    allocations = cast(list[dict[str, object]], document["allocations"])
    for key, value in provenance.items():
        writer.writerow([f"# provenance.{key}={value}"])
    for key, value in model_versions.items():
        writer.writerow([f"# model_versions.{key}={value}"])
    writer.writerow(ALLOCATION_COLUMNS)
    for line in allocations:
        evidence = cast(list[str], line["evidence"])
        writer.writerow([line["asset"], line["program"], line["amount"], "|".join(evidence)])
    return output.getvalue()


__all__ = [
    "ALLOCATION_COLUMNS",
    "EXPORT_FORMAT_VERSION",
    "UNITS",
    "ExportError",
    "build_export_document",
    "export_csv",
    "export_json",
]
