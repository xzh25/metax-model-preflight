"""End-to-end preflight orchestration."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .checks import capability_findings, environment_findings, model_findings
from .errors import ModelResolutionError
from .metax.capabilities import load_capabilities
from .metax.environment import collect_environment, installed_package_versions
from .model.inspector import ModelInspection, inspect_model
from .model.resolver import resolve_model
from .models import Finding, Stage, StageResult, Status, aggregate_findings
from .reporting.evidence import write_evidence_bundle
from .reporting.schema_adapter import adapt_report
from .reporting.validity import (
    RULE_CATALOG_VERSION,
    make_validity,
    validity_keys,
)
from .runtime.runner import run_minimal_runtime
from .util import detect_build_revision, redact, safe_output_dir, sha256_json


@dataclass(frozen=True)
class DoctorOptions:
    model: str
    output_dir: Path
    revision: str | None = None
    allow_download: bool = False
    capability_path: Path | None = None
    probe_hardware: bool = False
    run_runtime: bool = False
    tensor_parallel_size: int = 1
    max_model_len: int = 256
    runtime_timeout_seconds: int = 1800


@dataclass
class DoctorResult:
    status: Status
    report: dict[str, Any]
    evidence: dict[str, Any]


def new_report_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:10]}"


def _stage(
    *,
    name: Stage,
    findings: list[Finding],
    required: bool,
    executed: bool,
    summary: str,
    duration_ms: int,
    evidence: dict[str, Any] | None = None,
) -> StageResult:
    return StageResult(
        name=name,
        status=aggregate_findings(findings),
        required=required,
        executed=executed,
        summary=summary,
        findings=findings,
        evidence=evidence or {},
        duration_ms=duration_ms,
    )


def _resolution_error_stage(exc: ModelResolutionError, duration_ms: int) -> StageResult:
    finding = Finding(
        rule_id="MXPF-000-RESOLUTION",
        status=Status.UNKNOWN,
        stage=Stage.RESOLUTION,
        summary=str(exc),
        suggestion=exc.suggestion,
    )
    return _stage(
        name=Stage.RESOLUTION,
        findings=[finding],
        required=True,
        executed=False,
        summary="model reference could not be resolved",
        duration_ms=duration_ms,
    )


def _overall_status(stages: list[StageResult]) -> tuple[Status, str]:
    runtime = next(stage for stage in stages if stage.name is Stage.RUNTIME)
    environment_conflicts = [
        finding
        for stage in stages
        for finding in stage.findings
        if finding.rule_id == "MXPF-ENV-001"
        and isinstance(finding.evidence.get("collector_mismatches"), list)
        and finding.evidence["collector_mismatches"]
    ]
    other_failures = [
        finding
        for stage in stages
        if stage.name is not Stage.RUNTIME
        for finding in stage.findings
        if finding.status is Status.FAIL
    ]
    if runtime.executed and runtime.status is Status.PASS:
        if environment_conflicts:
            return (
                Status.UNKNOWN,
                "runtime passed but official and local environment evidence conflict",
            )
        if other_failures:
            return (
                Status.UNKNOWN,
                "runtime passed but conflicts with one or more deterministic checks",
            )
        hardware_pass = any(
            finding.rule_id == "MXPF-000-HARDWARE-TARGET"
            and finding.status is Status.PASS
            for stage in stages
            for finding in stage.findings
        )
        if hardware_pass:
            return Status.PASS, "the exact model/environment completed C500 minimal inference"
        return Status.UNKNOWN, "runtime passed, but the target C500 environment was not proven"

    if runtime.status is Status.FAIL:
        return Status.FAIL, runtime.summary
    if other_failures:
        return Status.FAIL, "one or more deterministic preflight checks failed"
    return (
        Status.UNKNOWN,
        "no deterministic failure found, but required C500 evidence is incomplete",
    )


def run_doctor(options: DoctorOptions) -> DoctorResult:
    report_id = new_report_id()
    output_dir = safe_output_dir(options.output_dir)
    if any(output_dir.iterdir()):
        raise ValueError(
            f"evidence directory must be new and empty: {output_dir}"
        )
    profile = load_capabilities(options.capability_path)
    capability_snapshot = redact(profile.raw) if profile.raw else None
    capability_fingerprint = (
        sha256_json(capability_snapshot)
        if capability_snapshot is not None
        else profile.fingerprint
    )
    capability_report = profile.public_dict()
    capability_report["fingerprint"] = capability_fingerprint
    if capability_snapshot is not None:
        capability_report["capabilities"] = capability_snapshot
        capability_report["snapshot_artifact"] = "capability-snapshot.json"
    stages: list[StageResult] = []
    inspection: ModelInspection | None = None

    started = time.monotonic()
    try:
        resolved = resolve_model(
            options.model,
            revision=options.revision,
            allow_download=options.allow_download,
        )
    except ModelResolutionError as exc:
        stages.append(
            _resolution_error_stage(exc, int((time.monotonic() - started) * 1000))
        )
        resolved = None
    else:
        finding = Finding(
            rule_id="MXPF-000-RESOLUTION",
            status=Status.PASS,
            stage=Stage.RESOLUTION,
            summary="model reference resolved",
            evidence=resolved.to_dict(),
        )
        stages.append(
            _stage(
                name=Stage.RESOLUTION,
                findings=[finding],
                required=True,
                executed=True,
                summary="model reference resolved",
                duration_ms=int((time.monotonic() - started) * 1000),
            )
        )

    if resolved is not None:
        started = time.monotonic()
        try:
            inspection = inspect_model(resolved)
            target_software = installed_package_versions()
            findings = model_findings(
                inspection,
                tensor_parallel_size=options.tensor_parallel_size,
                vllm_version=target_software.get("vllm"),
            )
            stages.append(
                _stage(
                    name=Stage.MODEL,
                    findings=findings,
                    required=True,
                    executed=True,
                    summary="static model metadata checks completed",
                    duration_ms=int((time.monotonic() - started) * 1000),
                    evidence={
                        "weight_structure": inspection.fingerprints.get(
                            "weight_structure"
                        )
                    },
                )
            )
        except Exception as exc:
            deterministic = isinstance(
                exc,
                (json.JSONDecodeError, UnicodeDecodeError, ValueError),
            ) and not isinstance(exc, OSError)
            finding = Finding(
                rule_id="MXPF-WEIGHT-003",
                status=Status.FAIL if deterministic else Status.UNKNOWN,
                stage=Stage.MODEL,
                summary=(
                    "checkpoint metadata is malformed"
                    if deterministic
                    else "static model inspection could not be completed"
                ),
                details=f"{type(exc).__name__}: {exc}",
                suggestion=(
                    "Restore JSON/index metadata from the exact model revision."
                    if deterministic
                    else "Check filesystem permissions and CPU inspection dependencies, then retry."
                ),
            )
            stages.append(
                _stage(
                    name=Stage.MODEL,
                    findings=[finding],
                    required=True,
                    executed=True,
                    summary=(
                        "checkpoint metadata is malformed"
                        if deterministic
                        else "static model inspection could not be completed"
                    ),
                    duration_ms=int((time.monotonic() - started) * 1000),
                )
            )
    else:
        finding = Finding(
            rule_id="MXPF-MODEL-NOT-INSPECTED",
            status=Status.UNKNOWN,
            stage=Stage.MODEL,
            summary="static model inspection was not executed",
        )
        stages.append(
            _stage(
                name=Stage.MODEL,
                findings=[finding],
                required=True,
                executed=False,
                summary="static model inspection was not executed",
                duration_ms=0,
            )
        )

    started = time.monotonic()
    if inspection is not None:
        findings = capability_findings(inspection, profile)
        executed = True
    else:
        findings = [
            Finding(
                rule_id="MXPF-CAPABILITY-AUTHORITY",
                status=Status.UNKNOWN,
                stage=Stage.CAPABILITY,
                summary="capabilities cannot be matched without model metadata",
            )
        ]
        executed = False
    stages.append(
        _stage(
            name=Stage.CAPABILITY,
            findings=findings,
            required=True,
            executed=executed,
            summary="MetaX capability matching completed" if executed else "capability matching skipped",
            duration_ms=int((time.monotonic() - started) * 1000),
            evidence={
                "profile_id": profile.profile_id,
                "authority": profile.authority_level,
                "fingerprint": profile.fingerprint,
            },
        )
    )

    started = time.monotonic()
    environment = collect_environment(probe_hardware=options.probe_hardware)
    findings = environment_findings(environment, profile, inspection)
    stages.append(
        _stage(
            name=Stage.ENVIRONMENT,
            findings=findings,
            required=True,
            executed=True,
            summary="environment facts collected without importing accelerator libraries",
            duration_ms=int((time.monotonic() - started) * 1000),
            evidence={"fingerprint": environment.get("fingerprint")},
        )
    )

    if resolved is not None:
        runtime = run_minimal_runtime(
            model_path=resolved.root,
            work_dir=output_dir / "runtime",
            enabled=options.run_runtime,
            tensor_parallel_size=options.tensor_parallel_size,
            max_model_len=options.max_model_len,
            timeout_seconds=options.runtime_timeout_seconds,
        )
    else:
        runtime = run_minimal_runtime(
            model_path=Path(options.model),
            work_dir=output_dir / "runtime",
            enabled=False,
        )
    stages.append(runtime)

    status, summary = _overall_status(stages)
    generated_at = datetime.now(timezone.utc).isoformat()
    keys = validity_keys(
        model_root=resolved.root if resolved else None,
        environment=environment,
        capability_fingerprint=capability_fingerprint,
    )
    model_report = inspection.to_dict(include_tensors=False) if inspection else None
    if model_report is not None:
        model_report["tensor_manifest_artifact"] = "tensor-manifest.jsonl"
    all_findings = [
        finding.to_dict()
        for stage in stages
        for finding in stage.findings
    ]
    internal_report: dict[str, Any] = redact(
        {
            "schema_version": "1.0",
            "report_id": report_id,
            "generated_at": generated_at,
            "status": status.value,
            "summary": summary,
            "execution_mode": "gpu-runtime" if options.run_runtime else "cpu-static",
            "tool": {
                "name": "metax-model-preflight",
                "version": __version__,
                "rule_catalog_version": RULE_CATALOG_VERSION,
                "build_revision": detect_build_revision(),
            },
            "request": {
                "model": options.model,
                "revision": options.revision,
                "allow_download": options.allow_download,
                "probe_hardware": options.probe_hardware,
                "run_runtime": options.run_runtime,
                "tensor_parallel_size": options.tensor_parallel_size,
                "max_model_len": options.max_model_len,
                "runtime_timeout_seconds": options.runtime_timeout_seconds,
            },
            "model": model_report,
            "environment": environment,
            "capability": capability_report,
            "runtime": runtime.to_dict(),
            "stages": [stage.to_dict() for stage in stages],
            "findings": all_findings,
            "validity": make_validity(keys),
            "statistics": {
                "finding_counts": {
                    value.value: sum(
                        finding["status"] == value.value for finding in all_findings
                    )
                    for value in Status
                }
            },
        }
    )
    report = adapt_report(internal_report)
    evidence = write_evidence_bundle(
        output_dir,
        report,
        tensor_manifest=inspection.tensor_manifest if inspection else [],
        capability_snapshot=capability_snapshot,
    )
    return DoctorResult(status=status, report=report, evidence=evidence)
