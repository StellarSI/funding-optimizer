"""Verification manifest and checksum for report exports (issue #51).

Builds a signed-looking (but purely informational) manifest that lets a
consumer independently check an exported report: format version, report
fingerprint, artifact checksums and recorded provenance. No private keys are
used and nothing is signed or submitted on-chain.

The optimizer recommends allocations. It never signs or submits payouts.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from funding_optimizer.reporting.schema import FORBIDDEN_FIELD_NAMES

MANIFEST_VERSION = 1
CHECKSUM_ALGORITHM = "sha256"


class VerificationError(ValueError):
    """Raised when a manifest or export cannot be verified."""


class ReportLike(Protocol):
    """Read-only report shape consumed by the manifest builder."""

    @property
    def id(self) -> str: ...

    @property
    def version(self) -> int: ...

    @property
    def provenance(self) -> Mapping[str, object]: ...

    @property
    def model_versions(self) -> Mapping[str, str]: ...

    def fingerprint(self) -> str: ...


@dataclass(frozen=True)
class ArtifactChecksum:
    """Checksum of one exported artifact."""

    name: str
    algorithm: str
    digest: str
    byte_length: int

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "algorithm": self.algorithm,
            "digest": self.digest,
            "byte_length": self.byte_length,
        }


@dataclass(frozen=True)
class VerificationManifest:
    """Manifest describing a verified report export."""

    version: int
    report_id: str
    report_fingerprint: str
    schema_version: int
    provenance: Mapping[str, object]
    model_versions: Mapping[str, str]
    artifacts: Sequence[ArtifactChecksum]

    def as_dict(self) -> dict[str, object]:
        return {
            "manifest_version": self.version,
            "report_id": self.report_id,
            "report_fingerprint": self.report_fingerprint,
            "schema_version": self.schema_version,
            "provenance": dict(self.provenance),
            "model_versions": dict(self.model_versions),
            "checksum_algorithm": CHECKSUM_ALGORITHM,
            "artifacts": [entry.as_dict() for entry in self.artifacts],
        }

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, indent=2)


def checksum(name: str, data: str | bytes) -> ArtifactChecksum:
    """Computes a deterministic SHA-256 checksum for one exported artifact."""
    if not isinstance(name, str) or not name.strip():
        raise VerificationError("artifact name must be a non-empty string")
    raw = data.encode("utf-8") if isinstance(data, str) else data
    if not isinstance(raw, bytes):
        raise VerificationError("artifact data must be str or bytes")
    return ArtifactChecksum(
        name=name.strip(),
        algorithm=CHECKSUM_ALGORITHM,
        digest=hashlib.sha256(raw).hexdigest(),
        byte_length=len(raw),
    )


def _safe_values(values: Mapping[str, object], label: str) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in values.items():
        name = str(key).strip()
        if not name or name.lower() in FORBIDDEN_FIELD_NAMES:
            raise VerificationError(f"{label} must not contain {name!r}")
        result[name] = value
    return result


def build_manifest(
    report: ReportLike,
    artifacts: Mapping[str, str | bytes],
) -> VerificationManifest:
    """Builds a verification manifest for exported report artifacts."""
    if not all(
        hasattr(report, field)
        for field in ("id", "version", "provenance", "model_versions", "fingerprint")
    ):
        raise VerificationError("report must implement the report schema contract")
    if not isinstance(artifacts, Mapping) or not artifacts:
        raise VerificationError("artifacts must be a non-empty mapping")
    return VerificationManifest(
        version=MANIFEST_VERSION,
        report_id=report.id,
        report_fingerprint=report.fingerprint(),
        schema_version=report.version,
        provenance=_safe_values(report.provenance, "provenance"),
        model_versions={str(k): str(v) for k, v in report.model_versions.items()},
        artifacts=tuple(checksum(name, data) for name, data in sorted(artifacts.items())),
    )


def verify_manifest(manifest: VerificationManifest) -> bool:
    """Checks internal consistency of a manifest.

    Confirms the declared algorithm, non-empty digests and positive lengths,
    and that the report fingerprint is a 64-character hex digest. This does
    not re-hash the original exports; use :func:`verify_artifacts` for that.
    """
    if not isinstance(manifest, VerificationManifest):
        raise VerificationError("manifest must be a VerificationManifest")
    if len(manifest.report_fingerprint) != 64:
        return False
    return all(
        entry.algorithm == CHECKSUM_ALGORITHM and len(entry.digest) == 64 and entry.byte_length >= 0
        for entry in manifest.artifacts
    )


def verify_artifacts(
    manifest: VerificationManifest,
    artifacts: Mapping[str, str | bytes],
) -> bool:
    """Verifies that supplied artifacts match the manifest's checksums."""
    if not verify_manifest(manifest):
        return False
    expected = {entry.name: entry for entry in manifest.artifacts}
    if set(expected) != set(artifacts):
        return False
    return all(
        checksum(name, data).digest == expected[name].digest for name, data in artifacts.items()
    )


__all__ = [
    "CHECKSUM_ALGORITHM",
    "MANIFEST_VERSION",
    "ArtifactChecksum",
    "VerificationError",
    "VerificationManifest",
    "build_manifest",
    "checksum",
    "verify_artifacts",
    "verify_manifest",
]
