"""Generate a standalone HTML impact report (issue #50).

Produces a self-contained HTML document (no external assets or network
calls) from a validated report document (#47). Provenance fields are
rendered, raw PII and secrets are excluded, and output is deterministic for
a given report so it can be published and independently checked.

The optimizer recommends allocations. It never signs or submits payouts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
from typing import Protocol

from funding_optimizer.reporting.schema import FORBIDDEN_FIELD_NAMES

HTML_REPORT_VERSION = 1


class ReportLike(Protocol):
    """Read-only report shape consumed by the HTML renderer."""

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


class HtmlExportError(ValueError):
    """Raised when a report cannot be rendered safely."""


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
    )
    if not all(hasattr(report, field) for field in required):
        raise HtmlExportError("report must implement the report schema contract")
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
    raise HtmlExportError(f"unsupported report value: {type(value).__name__}")


def _rows(value: object, label: str) -> str:
    values = _as_mapping(value)
    parts: list[str] = []
    for key in sorted(values):
        name = str(key).strip()
        if not name or name.lower() in FORBIDDEN_FIELD_NAMES:
            raise HtmlExportError(f"{label} must not contain {name!r}")
        parts.append(
            f'<tr><th scope="row">{escape(name)}</th><td>{escape(str(values[key]))}</td></tr>'
        )
    return "".join(parts) or '<tr><td colspan="2">None</td></tr>'


def render_html(report: object, *, title: str | None = None) -> str:
    """Renders a complete, standalone HTML document for ``report``."""
    source = _validate(report)
    heading = escape(title or f"Impact report {source.id}")

    lines: list[str] = []
    for index, raw in enumerate(source.allocations):
        try:
            line = _as_mapping(raw)
        except HtmlExportError as exc:
            raise HtmlExportError(f"allocations[{index}]: {exc}") from exc
        asset = escape(str(line.get("asset", "")))
        program = escape(str(line.get("program", "")))
        amount = escape(str(line.get("amount", 0)))
        evidence = line.get("evidence", ())
        if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
            raise HtmlExportError(f"allocations[{index}].evidence must be a sequence")
        hashes = ", ".join(escape(str(item)) for item in evidence) or "none"
        lines.append(
            f"<tr><td>{asset}</td><td>{program}</td><td>{amount}</td><td>{hashes}</td></tr>"
        )
    allocation_rows = "".join(lines) or ('<tr><td colspan="4">No allocation lines</td></tr>')

    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{heading}</title>\n<style>"
        "body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;"
        "color:#17212b}table{border-collapse:collapse;width:100%;margin:1rem 0}"
        "th,td{border:1px solid #d0d7de;padding:.5rem;text-align:left}"
        "th{background:#f6f8fa}code{word-break:break-all}</style>\n</head>\n<body>\n"
        f"<h1>{heading}</h1>\n"
        f"<p>Schema version: {escape(str(source.version))}. "
        f"Fingerprint: <code>{escape(source.fingerprint())}</code>.</p>\n"
        "<h2>Budget</h2>\n<table><tbody>"
        f"{_rows(source.budget, 'budgets')}</tbody></table>\n"
        "<h2>Allocations</h2>\n<table><thead><tr>"
        "<th>Asset</th><th>Program</th><th>Amount (asset units)</th>"
        "<th>On-chain evidence</th></tr></thead><tbody>"
        f"{allocation_rows}</tbody></table>\n"
        "<h2>Assumptions</h2>\n<table><tbody>"
        f"{_rows(source.assumptions, 'assumptions')}</tbody></table>\n"
        "<h2>Model versions</h2>\n<table><tbody>"
        f"{_rows(source.model_versions, 'model_versions')}</tbody></table>\n"
        "<h2>Provenance</h2>\n<table><tbody>"
        f"{_rows(source.provenance, 'provenance')}</tbody></table>\n"
        "<p>Generated by funding-optimizer. The optimizer recommends allocations; "
        "it never signs or submits payouts.</p>\n</body>\n</html>\n"
    )


__all__ = ["HTML_REPORT_VERSION", "HtmlExportError", "render_html"]
