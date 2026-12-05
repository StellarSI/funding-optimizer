"""Impact reporting for the optimizer (issue #47).

The optimizer recommends allocations and never signs or submits payouts.
"""

from .schema import (
    FORBIDDEN_FIELD_NAMES,
    REPORT_SCHEMA_VERSION,
    SUPPORTED_REPORT_VERSIONS,
    AllocationLine,
    ImpactReport,
    ReportValidationError,
    parse_report,
    validate_report_document,
)

__all__ = [
    "FORBIDDEN_FIELD_NAMES",
    "REPORT_SCHEMA_VERSION",
    "SUPPORTED_REPORT_VERSIONS",
    "AllocationLine",
    "ImpactReport",
    "ReportValidationError",
    "parse_report",
    "validate_report_document",
]
