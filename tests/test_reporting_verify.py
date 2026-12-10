"""Tests for report verification manifests (issue #51)."""

from __future__ import annotations

import json

import pytest

from funding_optimizer.reporting.schema import ImpactReport, parse_report
from funding_optimizer.reporting.verify import (
    CHECKSUM_ALGORITHM,
    MANIFEST_VERSION,
    VerificationError,
    build_manifest,
    checksum,
    verify_artifacts,
    verify_manifest,
)


def report() -> ImpactReport:
    return parse_report(
        {
            "version": 1,
            "id": "impact-2026",
            "title": "2026 Impact",
            "budgets": {"USDC": 150_000},
            "allocations": [
                {"asset": "USDC", "program": "cash-ng", "amount": 100_000, "evidence": []}
            ],
            "assumptions": {"cashout_rate": 0.8},
            "model_versions": {"forecast": "v2.1"},
            "provenance": {"source": "on-chain"},
        }
    )


def test_manifest_preserves_provenance_and_checksums() -> None:
    exports = {"report.json": '{"id":"impact-2026"}', "report.csv": "asset,program"}
    manifest = build_manifest(report(), exports)

    assert manifest.version == MANIFEST_VERSION
    assert manifest.report_id == "impact-2026"
    assert manifest.report_fingerprint == report().fingerprint()  # type: ignore[attr-defined]
    assert manifest.provenance["source"] == "on-chain"
    assert manifest.model_versions["forecast"] == "v2.1"
    assert [entry.name for entry in manifest.artifacts] == ["report.csv", "report.json"]
    assert all(entry.algorithm == CHECKSUM_ALGORITHM for entry in manifest.artifacts)
    assert all(len(entry.digest) == 64 for entry in manifest.artifacts)
    assert manifest.artifacts[1].byte_length == len(exports["report.json"])

    document = json.loads(manifest.to_json())
    assert document["checksum_algorithm"] == CHECKSUM_ALGORITHM
    assert document["artifacts"][0]["name"] == "report.csv"


def test_verification_detects_changed_or_missing_artifacts() -> None:
    exports = {"report.json": '{"id":"impact-2026"}'}
    manifest = build_manifest(report(), exports)

    assert verify_manifest(manifest) is True
    assert verify_artifacts(manifest, exports) is True
    assert verify_artifacts(manifest, {"report.json": "tampered"}) is False
    assert verify_artifacts(manifest, {}) is False
    assert verify_artifacts(manifest, {**exports, "extra.txt": "x"}) is False


def test_checksum_is_deterministic_for_text_and_bytes() -> None:
    assert checksum("a", "hello").digest == checksum("a", b"hello").digest
    assert checksum("a", "hello").digest != checksum("a", "world").digest
    assert checksum("a", "hello").as_dict()["name"] == "a"


def test_invalid_inputs_raise_or_fail() -> None:
    with pytest.raises(VerificationError):
        build_manifest(report(), {})
    with pytest.raises(VerificationError):
        build_manifest(report(), {" ": "x"})
    with pytest.raises(VerificationError):
        checksum("", "x")
    with pytest.raises(VerificationError):
        verify_manifest("not-a-manifest")  # type: ignore[arg-type]

    source = report()
    object.__setattr__(source, "provenance", {"api_key": "secret"})
    with pytest.raises(VerificationError):
        build_manifest(source, {"a.txt": "x"})
