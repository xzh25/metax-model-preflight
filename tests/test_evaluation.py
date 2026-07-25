from __future__ import annotations

import json
from pathlib import Path

from metax_model_preflight import evaluation
from metax_model_preflight.evaluation import evaluate_cases
from metax_model_preflight.util import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def test_committed_case_slice_meets_first_phase_thresholds() -> None:
    result = evaluate_cases(ROOT / "cases")

    assert result["failure_recall"]["total"] == 7
    assert result["failure_recall"]["hits"] >= 5
    assert result["failure_recall"]["rate"] >= 0.60
    assert result["false_block_rate"]["blocks"] == 0
    assert result["false_block_rate"]["total"] == 2
    assert result["false_block_rate"]["verified"] == 0
    assert result["false_block_rate"]["evidence_complete"] is False
    assert result["false_block_rate"]["meets_threshold"] is False
    assert result["process_block_rate"]["blocks"] == 2
    assert result["meets_thresholds"] is False


def test_known_good_replay_uses_verified_current_report(
    tmp_path: Path,
    monkeypatch,
) -> None:
    bundle = tmp_path / "bundle"
    runtime_dir = bundle / "runtime"
    runtime_dir.mkdir(parents=True)
    report_path = bundle / "report.json"
    runtime_path = runtime_dir / "runtime-result.json"
    manifest_path = bundle / "manifest.json"
    report = {
        "report_id": "report-1",
        "tool": {"build_revision": "build-1"},
        "request": {
            "options": {
                "tensor_parallel_size": 1,
                "max_model_len": 256,
            }
        },
        "model": {
            "source": "Qwen/example",
            "resolved_revision": "a" * 40,
            "structure_fingerprint": {
                "algorithm": "sha256",
                "value": "b" * 64,
            },
        },
        "environment": {
            "gpu_devices": [
                {
                    "model": "MetaX C500",
                    "memory_gib": 64.0,
                }
            ],
            "software_components": [
                {"name": "vllm", "version": "0.17.0"}
            ],
        },
        "stages": {
            "static_model": {"status": "PASS"},
            "environment": {"status": "UNKNOWN"},
            "capability_match": {"status": "UNKNOWN"},
            "runtime": {"status": "PASS"},
        },
        "findings": [
            {
                "rule_id": "MXPF-016-RUNTIME",
                "status": "PASS",
            }
        ],
        "decision": {"status": "PASS"},
    }
    runtime_result = {
        "status": "PASS",
        "phases": {
            name: {"status": "PASS"}
            for name in ("initialization", "weight_load", "prefill", "decode")
        },
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    runtime_path.write_text(json.dumps(runtime_result), encoding="utf-8")
    manifest_path.write_text("{}", encoding="utf-8")
    case = {
        "model": {
            "locator": "Qwen/example",
            "revision": "a" * 40,
            "structure_fingerprint": {
                "algorithm": "sha256",
                "value": "b" * 64,
            },
        },
        "environment": {
            "gpu_models": ["MetaX C500"],
            "minimum_device_count": 1,
            "minimum_memory_gib": 64,
            "software_versions": {"vllm": "0.17.0"},
        },
        "expected": {
            "final_status": "PASS",
            "stage_statuses": {
                "static_model": "PASS",
                "environment": "UNKNOWN",
                "capability_match": "UNKNOWN",
                "runtime": "PASS",
            },
            "required_findings": [
                {"rule_id": "MXPF-016-RUNTIME", "status": "PASS"}
            ],
            "forbidden_rule_ids": [],
        },
        "extensions": {
            "observation": {
                "report_id": "report-1",
                "tensor_parallel_size": 1,
                "max_model_len": 256,
                "build_revision": "build-1",
            }
        },
        "artifacts": [
            {
                "artifact_id": "manifest",
                "path": "bundle/manifest.json",
                "digest": {
                    "algorithm": "sha256",
                    "value": sha256_file(manifest_path),
                },
                "required": True,
            },
            {
                "artifact_id": "report",
                "path": "bundle/report.json",
                "digest": {
                    "algorithm": "sha256",
                    "value": sha256_file(report_path),
                },
                "required": True,
            },
            {
                "artifact_id": "runtime",
                "path": "bundle/runtime/runtime-result.json",
                "digest": {
                    "algorithm": "sha256",
                    "value": sha256_file(runtime_path),
                },
                "required": True,
            },
        ],
    }
    monkeypatch.setattr(evaluation, "_public_schema_errors", lambda report: [])
    monkeypatch.setattr(
        evaluation,
        "_bundle_integrity_errors",
        lambda report_path: [],
    )

    record = evaluation._known_good_replay(
        case,
        artifact_root=tmp_path,
        expected_build_revision="build-1",
        errors=[],
    )

    assert record["evidence_verified"] is True
    assert record["current_status"] == "PASS"
    assert record["blocked"] is False
    assert record["process_blocked"] is False


def test_known_good_replay_rejects_tampered_artifact(
    tmp_path: Path,
    monkeypatch,
) -> None:
    report = tmp_path / "report.json"
    report.write_text("{}", encoding="utf-8")
    case = {
        "artifacts": [
            {
                "artifact_id": "report",
                "path": "report.json",
                "digest": {"algorithm": "sha256", "value": "0" * 64},
                "required": True,
            }
        ]
    }
    monkeypatch.setattr(evaluation, "_public_schema_errors", lambda report: [])
    monkeypatch.setattr(
        evaluation,
        "_bundle_integrity_errors",
        lambda report_path: [],
    )

    record = evaluation._known_good_replay(
        case,
        artifact_root=tmp_path,
        expected_build_revision=None,
        errors=[],
    )

    assert record["evidence_verified"] is False
    assert any("digest mismatch" in error for error in record["errors"])
