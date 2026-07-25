"""Evaluate the bounded historical and observed regression-case slice."""

from __future__ import annotations

import json
import sysconfig
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from .reporting.validity import _bundle_integrity_errors, _public_schema_errors
from .runtime.classifier import classify_runtime_error
from .util import detect_build_revision, sha256_file

MIN_FAILURE_RECALL = 0.60
MAX_FALSE_BLOCK_RATE = 0.05
_RUNTIME_RULE_ID = "MXPF-016-RUNTIME"
_PHASES = ("initialization", "weight_load", "prefill", "decode")


def _case_paths(cases_dir: Path) -> list[Path]:
    return sorted(
        [
            *cases_dir.glob("historical/CASE-*.json"),
            *cases_dir.glob("observed/CASE-*.json"),
        ]
    )


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _case_schema_path() -> Path:
    source_tree = (
        Path(__file__).resolve().parents[2]
        / "schemas"
        / "regression-case.schema.json"
    )
    installed = (
        Path(sysconfig.get_path("data"))
        / "share"
        / "metax-model-preflight"
        / "schemas"
        / "regression-case.schema.json"
    )
    for candidate in (source_tree, installed):
        if candidate.is_file():
            return candidate
    raise ValueError("bundled regression-case.schema.json is unavailable")


def _schema_errors(
    case: Mapping[str, Any],
    validator: Draft202012Validator,
) -> list[str]:
    errors = sorted(
        validator.iter_errors(case),
        key=lambda error: tuple(str(item) for item in error.absolute_path),
    )
    return [
        (
            f"{'/'.join(str(item) for item in error.absolute_path) or '<root>'}: "
            f"{error.message}"
        )
        for error in errors
    ]


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _historical_replay(
    case: Mapping[str, Any],
    *,
    errors: list[str],
) -> dict[str, Any]:
    extensions = _mapping(case.get("extensions"))
    classifier = _mapping(extensions.get("classifier"))
    text = classifier.get("input")
    if not isinstance(text, str) or not text:
        result = {"category": "UNMEASURED", "status": "UNKNOWN"}
        errors.append("case has no captured runtime classifier input")
    else:
        result = classify_runtime_error(text)

    current_findings = [
        {
            "rule_id": _RUNTIME_RULE_ID,
            "status": str(result["status"]),
        }
    ]
    expected = _mapping(case.get("expected"))
    required = expected.get("required_findings")
    required = required if isinstance(required, list) else []
    missing_required = [
        item
        for item in required
        if isinstance(item, Mapping)
        and not any(
            finding["rule_id"] == item.get("rule_id")
            and finding["status"] == item.get("status")
            for finding in current_findings
        )
    ]
    forbidden = set(expected.get("forbidden_rule_ids") or [])
    forbidden_seen = [
        finding["rule_id"]
        for finding in current_findings
        if finding["rule_id"] in forbidden
    ]
    expected_category = classifier.get("expected_category")
    if expected_category is not None and result["category"] != expected_category:
        errors.append(
            f"classifier category is {result['category']}, expected {expected_category}"
        )
    if missing_required:
        errors.append(f"required findings were not reproduced: {missing_required}")
    if forbidden_seen:
        errors.append(f"forbidden findings were produced: {forbidden_seen}")

    detected = result["status"] == "FAIL" and not errors
    return {
        "counted": True,
        "metric": "failure_recall",
        "hit": detected,
        "current_status": result["status"],
        "category": result["category"],
        "detection_stage": "minimal_runtime",
        "current_findings": current_findings,
        "errors": errors,
    }


def _safe_artifact_path(root: Path, relative: str) -> Path | None:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def _artifact_paths(
    case: Mapping[str, Any],
    *,
    artifact_root: Path | None,
    errors: list[str],
) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    artifacts = case.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, list) else []
    if artifact_root is None:
        errors.append("artifact root was not supplied")
        return resolved
    for raw in artifacts:
        if not isinstance(raw, Mapping):
            errors.append("case artifact entry is not an object")
            continue
        artifact_id = str(raw.get("artifact_id") or "<missing>")
        relative = raw.get("path")
        if not isinstance(relative, str) or not relative:
            errors.append(f"{artifact_id}: artifact path is missing")
            continue
        candidate = _safe_artifact_path(artifact_root, relative)
        if candidate is None:
            errors.append(f"{artifact_id}: artifact path escapes artifact root")
            continue
        if not candidate.is_file():
            if raw.get("required") is True:
                errors.append(f"{artifact_id}: required artifact is missing")
            continue
        digest = _mapping(raw.get("digest"))
        if digest.get("algorithm") != "sha256" or not isinstance(
            digest.get("value"), str
        ):
            errors.append(f"{artifact_id}: SHA-256 digest is missing")
            continue
        actual_digest = sha256_file(candidate)
        if actual_digest != str(digest["value"]).lower():
            errors.append(f"{artifact_id}: SHA-256 digest mismatch")
            continue
        resolved[artifact_id] = candidate
    return resolved


def _report_artifact(
    case: Mapping[str, Any],
    paths: Mapping[str, Path],
) -> Path | None:
    artifacts = case.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, list) else []
    report_ids = [
        str(item.get("artifact_id"))
        for item in artifacts
        if isinstance(item, Mapping)
        and str(item.get("path", "")).endswith("/report.json")
    ]
    if len(report_ids) != 1:
        return None
    return paths.get(report_ids[0])


def _runtime_result_artifact(
    case: Mapping[str, Any],
    paths: Mapping[str, Path],
) -> Path | None:
    artifacts = case.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, list) else []
    result_ids = [
        str(item.get("artifact_id"))
        for item in artifacts
        if isinstance(item, Mapping)
        and str(item.get("path", "")).endswith("/runtime-result.json")
    ]
    if len(result_ids) != 1:
        return None
    return paths.get(result_ids[0])


def _source_matches(actual: Any, expected: Any) -> bool:
    actual_text = str(actual or "").rstrip("/")
    expected_text = str(expected or "").strip("/")
    return bool(
        actual_text == expected_text
        or actual_text.endswith(f"/{expected_text}")
    )


def _known_good_semantic_errors(
    case: Mapping[str, Any],
    *,
    report: Mapping[str, Any],
    runtime_result: Mapping[str, Any],
    expected_build_revision: str | None,
) -> list[str]:
    errors: list[str] = []
    expected = _mapping(case.get("expected"))
    decision = _mapping(report.get("decision"))
    if decision.get("status") != expected.get("final_status"):
        errors.append(
            f"decision is {decision.get('status')}, "
            f"expected {expected.get('final_status')}"
        )

    report_stages = _mapping(report.get("stages"))
    expected_stages = _mapping(expected.get("stage_statuses"))
    for stage_name, expected_status in expected_stages.items():
        actual_status = _mapping(report_stages.get(stage_name)).get("status")
        if actual_status != expected_status:
            errors.append(
                f"stage {stage_name} is {actual_status}, expected {expected_status}"
            )

    findings = report.get("findings")
    findings = findings if isinstance(findings, list) else []
    for required in expected.get("required_findings") or []:
        if not isinstance(required, Mapping):
            continue
        if not any(
            isinstance(finding, Mapping)
            and finding.get("rule_id") == required.get("rule_id")
            and finding.get("status") == required.get("status")
            for finding in findings
        ):
            errors.append(f"required finding was not reproduced: {dict(required)}")
    forbidden = set(expected.get("forbidden_rule_ids") or [])
    forbidden_seen = sorted(
        {
            str(finding.get("rule_id"))
            for finding in findings
            if isinstance(finding, Mapping) and finding.get("rule_id") in forbidden
        }
    )
    if forbidden_seen:
        errors.append(f"forbidden findings were produced: {forbidden_seen}")

    model = _mapping(case.get("model"))
    reported_model = _mapping(report.get("model"))
    if not _source_matches(reported_model.get("source"), model.get("locator")):
        errors.append("report model source does not match the pinned case locator")
    if reported_model.get("resolved_revision") != model.get("revision"):
        errors.append("report model revision does not match the pinned case revision")
    expected_structure = _mapping(model.get("structure_fingerprint")).get("value")
    actual_structure = _mapping(
        reported_model.get("structure_fingerprint")
    ).get("value")
    if actual_structure != expected_structure:
        errors.append("report structure fingerprint does not match the case")

    request = _mapping(report.get("request"))
    options = _mapping(request.get("options"))
    observation = _mapping(_mapping(case.get("extensions")).get("observation"))
    if options.get("tensor_parallel_size") != observation.get(
        "tensor_parallel_size"
    ):
        errors.append("report tensor_parallel_size does not match the observation")
    if options.get("max_model_len") != observation.get("max_model_len"):
        errors.append("report max_model_len does not match the observation")
    if report.get("report_id") != observation.get("report_id"):
        errors.append("report_id does not match the observation")

    environment = _mapping(case.get("environment"))
    reported_environment = _mapping(report.get("environment"))
    devices = reported_environment.get("gpu_devices")
    devices = devices if isinstance(devices, list) else []
    reported_models = {
        str(device.get("model"))
        for device in devices
        if isinstance(device, Mapping) and device.get("model") is not None
    }
    for required_model in environment.get("gpu_models") or []:
        if not any(
            str(required_model).lower() in value.lower()
            or value.lower() in str(required_model).lower()
            for value in reported_models
        ):
            errors.append(f"required GPU model was not observed: {required_model}")
    if len(devices) < int(environment.get("minimum_device_count") or 0):
        errors.append("report contains fewer devices than the case requires")
    minimum_memory = environment.get("minimum_memory_gib")
    if isinstance(minimum_memory, (int, float)) and not any(
        isinstance(device, Mapping)
        and isinstance(device.get("memory_gib"), (int, float))
        and not isinstance(device.get("memory_gib"), bool)
        and device["memory_gib"] >= minimum_memory
        for device in devices
    ):
        errors.append("report does not prove the required device memory")

    components = reported_environment.get("software_components")
    components = components if isinstance(components, list) else []
    reported_versions = {
        str(component.get("name")): component.get("version")
        for component in components
        if isinstance(component, Mapping)
    }
    for name, version in _mapping(environment.get("software_versions")).items():
        if version is not None and reported_versions.get(name) != version:
            errors.append(
                f"software {name} is {reported_versions.get(name)}, expected {version}"
            )

    tool = _mapping(report.get("tool"))
    case_build_revision = observation.get("build_revision")
    required_build_revision = expected_build_revision or case_build_revision
    if (
        required_build_revision is not None
        and tool.get("build_revision") != required_build_revision
    ):
        errors.append(
            "report build_revision does not match the evaluated project revision"
        )

    if runtime_result.get("status") != "PASS":
        errors.append("runtime-result status is not PASS")
    phases = _mapping(runtime_result.get("phases"))
    incomplete_phases = [
        phase
        for phase in _PHASES
        if _mapping(phases.get(phase)).get("status") != "PASS"
    ]
    if incomplete_phases:
        errors.append(
            f"runtime-result does not prove four PASS phases: {incomplete_phases}"
        )
    return errors


def _known_good_replay(
    case: Mapping[str, Any],
    *,
    artifact_root: Path | None,
    expected_build_revision: str | None,
    errors: list[str],
) -> dict[str, Any]:
    paths = _artifact_paths(case, artifact_root=artifact_root, errors=errors)
    report_path = _report_artifact(case, paths)
    runtime_result_path = _runtime_result_artifact(case, paths)
    report: dict[str, Any] = {}
    runtime_result: dict[str, Any] = {}
    if report_path is None:
        errors.append("exactly one verified report.json artifact is required")
    else:
        try:
            report = _load_object(report_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"report.json is unreadable: {type(exc).__name__}: {exc}")
        else:
            errors.extend(_public_schema_errors(report))
            errors.extend(_bundle_integrity_errors(report_path))
    if runtime_result_path is None:
        errors.append("exactly one verified runtime-result.json artifact is required")
    else:
        try:
            runtime_result = _load_object(runtime_result_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(
                f"runtime-result.json is unreadable: {type(exc).__name__}: {exc}"
            )

    if report and runtime_result:
        errors.extend(
            _known_good_semantic_errors(
                case,
                report=report,
                runtime_result=runtime_result,
                expected_build_revision=expected_build_revision,
            )
        )
    verified = not errors
    status = _mapping(report.get("decision")).get("status") or "UNMEASURED"
    return {
        "counted": True,
        "metric": "false_block_rate",
        "evidence_verified": verified,
        "current_status": status,
        "blocked": verified and status == "FAIL",
        "process_blocked": not verified or status != "PASS",
        "errors": errors,
    }


def evaluate_cases(
    cases_dir: Path,
    *,
    artifact_root: Path | None = None,
    expected_build_revision: str | None = None,
) -> dict[str, Any]:
    """Execute the current detectors and verify retained known-good evidence.

    Historical failures replay the current minimal-runtime classifier and its
    required finding contract. Known-good cases are counted only after the
    external report, runtime result, case digests, public schema, and complete
    evidence manifest all verify.
    """

    paths = _case_paths(cases_dir)
    if not paths:
        raise ValueError(f"no regression cases found under {cases_dir}")
    if artifact_root is not None:
        artifact_root = artifact_root.expanduser().resolve()
    if expected_build_revision is None:
        expected_build_revision = detect_build_revision()

    schema = _load_object(_case_schema_path())
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    failure_total = 0
    failure_hits = 0
    known_good_total = 0
    known_good_verified = 0
    known_good_passes = 0
    false_blocks = 0
    process_blocks = 0
    per_case: list[dict[str, Any]] = []
    for path in paths:
        case = _load_object(path)
        case_id = str(case.get("case_id") or path.stem)
        kind = case.get("kind")
        metrics = case.get("metrics") or []
        errors = _schema_errors(case, validator)
        record: dict[str, Any] = {
            "case_id": case_id,
            "kind": kind,
            "counted": False,
        }

        if kind == "historical_failure" and "failure_recall" in metrics:
            failure_total += 1
            record.update(_historical_replay(case, errors=errors))
            failure_hits += int(bool(record["hit"]))
        elif kind == "known_good" and "false_block_rate" in metrics:
            known_good_total += 1
            record.update(
                _known_good_replay(
                    case,
                    artifact_root=artifact_root,
                    expected_build_revision=expected_build_revision,
                    errors=errors,
                )
            )
            known_good_verified += int(bool(record["evidence_verified"]))
            known_good_passes += int(
                bool(
                    record["evidence_verified"]
                    and record["current_status"] == "PASS"
                )
            )
            false_blocks += int(bool(record["blocked"]))
            process_blocks += int(bool(record["process_blocked"]))
        elif errors:
            record["errors"] = errors
        per_case.append(record)

    failure_recall = failure_hits / failure_total if failure_total else None
    false_block_rate = (
        false_blocks / known_good_total if known_good_total else None
    )
    process_block_rate = (
        process_blocks / known_good_total if known_good_total else None
    )
    meets_failure_recall = (
        failure_recall is not None and failure_recall >= MIN_FAILURE_RECALL
    )
    known_good_evidence_complete = (
        known_good_total > 0
        and known_good_verified == known_good_total
        and known_good_passes == known_good_total
    )
    meets_false_block_rate = (
        false_block_rate is not None
        and false_block_rate < MAX_FALSE_BLOCK_RATE
        and known_good_evidence_complete
    )
    return {
        "schema_version": "1.0.0",
        "case_directory": str(cases_dir),
        "artifact_root": str(artifact_root) if artifact_root else None,
        "expected_build_revision": expected_build_revision,
        "failure_recall": {
            "hits": failure_hits,
            "total": failure_total,
            "rate": failure_recall,
            "minimum": MIN_FAILURE_RECALL,
            "meets_threshold": meets_failure_recall,
        },
        "false_block_rate": {
            "blocks": false_blocks,
            "total": known_good_total,
            "verified": known_good_verified,
            "passes": known_good_passes,
            "rate": false_block_rate,
            "maximum_exclusive": MAX_FALSE_BLOCK_RATE,
            "evidence_complete": known_good_evidence_complete,
            "meets_threshold": meets_false_block_rate,
        },
        "process_block_rate": {
            "blocks": process_blocks,
            "total": known_good_total,
            "rate": process_block_rate,
            "note": "Includes UNKNOWN and unverified evidence; it is not the false-block metric.",
        },
        "meets_thresholds": meets_failure_recall and meets_false_block_rate,
        "cases": per_case,
        "scope_notes": [
            "Failure recall covers the committed, provenance-aware minimal-runtime classifier slice.",
            "Static expectations that lack retained model fixtures are not claimed as replayed.",
            "Known-good metrics require pinned reports, runtime results, case digests, public-schema validity, and complete bundle integrity.",
            "These bounded metrics do not claim coverage of uncollected production failures or model families.",
        ],
    }
