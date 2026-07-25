"""Adapt internal pipeline details to the versioned public report contract.

The pipeline deliberately keeps richer implementation-facing stages.  This
module is the only place that maps those details to the stable four-stage JSON
shape in ``schemas/report.schema.json``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..assessment import AssessmentResult, FinalDecision, assess_public_stages
from ..runtime.protocol import (
    REQUIRED_RUNTIME_PHASES,
    runtime_evidence_passes,
)
from ..util import sha256_json

PUBLIC_SCHEMA_ID = "urn:metax:model-preflight:schema:report:1.0.0"
PUBLIC_SCHEMA_VERSION = "1.0.0"
EVIDENCE_BUNDLE_FORMAT = "metax-preflight-evidence/1"

_STATUS_VALUES = {"PASS", "FAIL", "UNKNOWN"}
_PUBLIC_RULE_ID = re.compile(
    r"^MXPF-(?:[A-Z]+-[0-9]{3}|(?:000|016)-[A-Z0-9-]+)$"
)

# Temporary aliases for the original implementation IDs.  They are retained in
# finding.details and extensions.internal, so old evidence remains auditable.
_RULE_ID_ALIASES = {
    "MXPF-001-CONFIG": "MXPF-WEIGHT-003",
    "MXPF-002-WEIGHTS": "MXPF-WEIGHT-001",
    "MXPF-003-INDEX": "MXPF-WEIGHT-001",
    "MXPF-004-QUANT-METHOD": "MXPF-MODEL-001",
    "MXPF-005-QUANT-PARAMS": "MXPF-WEIGHT-003",
    "MXPF-006-ARCHITECTURE": "MXPF-MODEL-002",
    "MXPF-007-BITS": "MXPF-QUANT-001",
    "MXPF-008-GROUP-SIZE": "MXPF-QUANT-002",
    "MXPF-009-PACKING": "MXPF-QUANT-003",
    "MXPF-010-SCALE-DTYPE": "MXPF-QUANT-004",
    "MXPF-011-ZERO-POINT": "MXPF-QUANT-006",
    "MXPF-012-DESC-ACT": "MXPF-QUANT-007",
    "MXPF-013-TENSOR-LAYOUT": "MXPF-WEIGHT-002",
    "MXPF-014-SOFTWARE": "MXPF-ENV-001",
    "MXPF-015-HARDWARE": "MXPF-RESOURCE-001",
    "MXPF-CAPABILITY-AUTHORITY": "MXPF-000-CAPABILITY",
    "MXPF-MODEL-NOT-INSPECTED": "MXPF-000-RESOLUTION",
}


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _status(value: Any) -> str:
    text = getattr(value, "value", value)
    return str(text) if str(text) in _STATUS_VALUES else "UNKNOWN"


def _integer(value: Any, *, minimum: int = 0) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= minimum:
        return value
    return None


def _digest(value: Any) -> dict[str, str] | None:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Fa-f0-9]{64}", value):
        return None
    return {"algorithm": "sha256", "value": value.lower()}


def _source_kind(model_input: str, source: Mapping[str, Any]) -> str:
    declared = source.get("source_kind")
    if declared in {"local", "huggingface"}:
        return str(declared)
    lowered = model_input.lower()
    if "huggingface.co/" in lowered:
        return "huggingface"
    candidate = Path(model_input).expanduser()
    if not candidate.is_absolute() and len(candidate.parts) == 2:
        return "huggingface"
    return "local"


def _rule_id(legacy: str, stage_name: str) -> str:
    if _PUBLIC_RULE_ID.fullmatch(legacy):
        return legacy
    alias = _RULE_ID_ALIASES.get(legacy)
    if alias is not None:
        return alias
    if stage_name == "runtime":
        return "MXPF-016-RUNTIME"
    if stage_name == "resolution":
        return "MXPF-000-RESOLUTION"
    if stage_name == "capability":
        return "MXPF-000-CAPABILITY"
    if stage_name == "environment":
        return "MXPF-ENV-001"
    return "MXPF-WEIGHT-003"


def _finding_category(rule_id: str, stage_name: str) -> str:
    if stage_name == "runtime" or rule_id.startswith("MXPF-016-"):
        return "runtime"
    if stage_name == "capability":
        return "capability_match"
    if rule_id.startswith("MXPF-WEIGHT-"):
        return "structure_integrity"
    if rule_id.startswith("MXPF-QUANT-"):
        return "capability_match"
    if rule_id.startswith("MXPF-ENV-"):
        return "environment_compatibility"
    if rule_id.startswith("MXPF-KERNEL-"):
        return "kernel_availability"
    if rule_id.startswith("MXPF-RESOURCE-"):
        return "resource_capacity"
    return "model_metadata"


def _stage_evidence_refs(
    stage_name: str,
    stage: Mapping[str, Any],
) -> list[str]:
    if stage_name == "model":
        return ["artifact:tensor-manifest"]
    if stage_name == "capability":
        evidence = _mapping(stage.get("evidence"))
        if evidence.get("profile_id") not in {None, "", "none"}:
            return ["artifact:capability-snapshot"]
    if stage_name == "runtime" and stage.get("executed"):
        return [
            "artifact:runtime-result",
            "artifact:runtime-stdout",
            "artifact:runtime-stderr",
        ]
    return []


def _public_findings(
    internal_stages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[str]], dict[str, str]]:
    public: list[dict[str, Any]] = []
    ids_by_stage: dict[str, list[str]] = {}
    aliases_used: dict[str, str] = {}
    counter = 0

    for stage in internal_stages:
        stage_name = str(stage.get("name") or "unknown")
        for raw_finding in stage.get("findings") or []:
            finding = _mapping(raw_finding)
            counter += 1
            finding_id = f"finding:{counter:03d}"
            legacy_rule_id = str(finding.get("rule_id") or "")
            public_rule_id = _rule_id(legacy_rule_id, stage_name)
            if public_rule_id != legacy_rule_id:
                aliases_used[legacy_rule_id or "<missing>"] = public_rule_id
            status = _status(finding.get("status"))
            source = finding.get("source")
            source_ids = (
                [str(source)]
                if source not in {None, "", "none", "unknown"}
                else []
            )
            evidence = finding.get("evidence")
            inputs = _mapping(evidence)
            details_text = finding.get("details")
            details: dict[str, Any] = {
                "internal_stage": stage_name,
                "legacy_rule_id": legacy_rule_id or None,
            }
            if details_text:
                details["text"] = str(details_text)
            public.append(
                {
                    "finding_id": finding_id,
                    "rule_id": public_rule_id,
                    "status": status,
                    "category": _finding_category(public_rule_id, stage_name),
                    "severity": (
                        "error"
                        if status == "FAIL"
                        else "warning"
                        if status == "UNKNOWN"
                        else "info"
                    ),
                    "message": str(
                        finding.get("summary") or "Preflight check completed."
                    ),
                    "inputs": inputs,
                    "evidence_refs": _stage_evidence_refs(stage_name, stage),
                    "source_ids": source_ids,
                    "remediation": (
                        str(finding["suggestion"])
                        if finding.get("suggestion")
                        else None
                    ),
                    "details": details,
                }
            )
            ids_by_stage.setdefault(stage_name, []).append(finding_id)
    return public, ids_by_stage, aliases_used


def _stage_reason_code(name: str, status: str, executed: bool) -> str:
    if not executed:
        return f"{name}.not_run"
    if status == "PASS":
        return f"{name}.passed"
    if status == "FAIL":
        return f"{name}.failed"
    return f"{name}.incomplete"


def _aggregate_status(stages: list[dict[str, Any]]) -> str:
    if not stages:
        return "UNKNOWN"
    statuses = [_status(stage.get("status")) for stage in stages]
    if "FAIL" in statuses:
        return "FAIL"
    if "UNKNOWN" in statuses or any(not bool(stage.get("executed")) for stage in stages):
        return "UNKNOWN"
    return "PASS"


def _public_stage(
    public_name: str,
    internal_names: tuple[str, ...],
    internal_stages: list[dict[str, Any]],
    finding_ids: Mapping[str, list[str]],
) -> dict[str, Any]:
    selected = [
        stage
        for stage in internal_stages
        if str(stage.get("name")) in internal_names
    ]
    status = _aggregate_status(selected)
    executed = bool(selected) and all(bool(stage.get("executed")) for stage in selected)
    summaries = [
        str(stage.get("summary"))
        for stage in selected
        if stage.get("summary")
    ]
    checks = []
    stage_finding_ids: list[str] = []
    duration_ms = 0
    for stage in selected:
        internal_name = str(stage.get("name"))
        internal_status = _status(stage.get("status"))
        internal_executed = bool(stage.get("executed"))
        duration_ms += _integer(stage.get("duration_ms"), minimum=0) or 0
        stage_finding_ids.extend(finding_ids.get(internal_name, []))
        if internal_name == "runtime" and internal_executed:
            evidence = _mapping(stage.get("evidence"))
            result = _mapping(evidence.get("result"))
            phases = _mapping(result.get("phases"))
            for phase_name in REQUIRED_RUNTIME_PHASES:
                phase = _mapping(phases.get(phase_name))
                phase_status = _status(phase.get("status"))
                checks.append(
                    {
                        "name": f"runtime.{phase_name}",
                        "status": phase_status,
                        "reason_code": _stage_reason_code(
                            f"runtime.{phase_name}",
                            phase_status,
                            internal_executed,
                        ),
                        "duration_ms": _integer(
                            phase.get("duration_ms"),
                            minimum=0,
                        ),
                        "evidence_refs": _stage_evidence_refs(
                            internal_name,
                            stage,
                        ),
                    }
                )
            if (
                internal_status == "PASS"
                and not runtime_evidence_passes(result, require_runner=True)
            ):
                status = "UNKNOWN"
                summaries.append(
                    "runtime success evidence lacks a required phase, cleanup, "
                    "or clean worker exit"
                )
            continue
        checks.append(
            {
                "name": internal_name,
                "status": internal_status,
                "reason_code": _stage_reason_code(
                    internal_name, internal_status, internal_executed
                ),
                "duration_ms": _integer(stage.get("duration_ms"), minimum=0),
                "evidence_refs": _stage_evidence_refs(internal_name, stage),
            }
        )
    return {
        "status": status,
        "reason_code": _stage_reason_code(public_name, status, executed),
        "summary": "; ".join(summaries) if summaries else f"{public_name} unavailable",
        "started_at": None,
        "finished_at": None,
        "duration_ms": duration_ms if selected else None,
        "finding_ids": stage_finding_ids,
        "checks": checks,
    }


def _public_stages(
    internal_stages: list[dict[str, Any]],
    finding_ids: Mapping[str, list[str]],
) -> dict[str, Any]:
    return {
        "static_model": _public_stage(
            "static_model",
            ("resolution", "model"),
            internal_stages,
            finding_ids,
        ),
        "environment": _public_stage(
            "environment",
            ("environment",),
            internal_stages,
            finding_ids,
        ),
        "capability_match": _public_stage(
            "capability_match",
            ("capability",),
            internal_stages,
            finding_ids,
        ),
        "runtime": _public_stage(
            "runtime",
            ("runtime",),
            internal_stages,
            finding_ids,
        ),
    }


def _zero_point_mode(quantization: Mapping[str, Any]) -> str | None:
    symmetric = quantization.get("symmetric")
    zero_point = quantization.get("zero_point")
    if symmetric is True:
        return "symmetric"
    if symmetric is False:
        return "asymmetric"
    if zero_point is True:
        return "enabled"
    if zero_point is False:
        return "disabled"
    return None


def _public_quantization(raw: Any) -> dict[str, Any] | None:
    quantization = _mapping(raw)
    algorithm = quantization.get("family") or quantization.get("method")
    meaningful = any(
        value is not None
        for value in (
            algorithm,
            quantization.get("bits"),
            quantization.get("group_size"),
            quantization.get("packing"),
            quantization.get("scale_dtype"),
            quantization.get("compute_dtype"),
            quantization.get("zero_point"),
            quantization.get("symmetric"),
        )
    )
    if not meaningful:
        return None
    bits = _integer(quantization.get("bits"), minimum=1)
    parameters = {
        "family": quantization.get("family"),
        "symmetric": quantization.get("symmetric"),
        "desc_act": quantization.get("desc_act"),
        "raw": _mapping(quantization.get("raw")),
    }
    if bits is None and quantization.get("bits") is not None:
        parameters["unparsed_bits"] = quantization.get("bits")
    group_size = quantization.get("group_size")
    if not isinstance(group_size, (int, str)) or isinstance(group_size, bool):
        group_size = None
    return {
        "algorithm": str(algorithm) if algorithm is not None else None,
        "bits": bits,
        "group_size": group_size,
        "packing_layout": (
            str(quantization["packing"])
            if quantization.get("packing") is not None
            else None
        ),
        "scale_dtype": (
            str(quantization["scale_dtype"])
            if quantization.get("scale_dtype") is not None
            else None
        ),
        "compute_dtype": (
            str(quantization["compute_dtype"])
            if quantization.get("compute_dtype") is not None
            else None
        ),
        "zero_point_mode": _zero_point_mode(quantization),
        "parameters": parameters,
    }


def _public_model(
    internal: Mapping[str, Any],
    *,
    model_status: str,
    model_input: str,
    requested_revision: Any,
) -> dict[str, Any]:
    source = _mapping(internal.get("source"))
    source_value = str(source.get("requested") or model_input)
    files = []
    for raw_file in internal.get("weight_files") or []:
        item = _mapping(raw_file)
        path = item.get("path")
        size = _integer(item.get("size"), minimum=0)
        if path is None or size is None:
            continue
        files.append(
            {
                "path": str(path),
                "size_bytes": size,
                "digest": _digest(item.get("sha256")),
                "header_digest": None,
            }
        )

    config = _mapping(internal.get("config"))
    tensor_summary = _mapping(internal.get("tensor_summary"))
    config_summary = {
        "config_present": bool(internal.get("config_present")),
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "hidden_size": config.get("hidden_size"),
        "intermediate_size": config.get("intermediate_size"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "vocab_size": config.get("vocab_size"),
        "tensor_summary": tensor_summary,
        "weight_index": _mapping(internal.get("weight_index")),
        "missing_shards": list(internal.get("missing_shards") or []),
        "scan_error_count": len(internal.get("scan_errors") or []),
    }
    fingerprints = _mapping(internal.get("fingerprints"))
    return {
        "inspection_status": model_status,
        "source_kind": _source_kind(model_input, source),
        "source": source_value,
        "resolved_revision": source.get("resolved_revision") or requested_revision,
        "architecture": (
            str(internal["architecture"])
            if internal.get("architecture") is not None
            else None
        ),
        "quantization": _public_quantization(internal.get("quantization")),
        "files": files,
        "config_summary": config_summary,
        "structure_fingerprint": _digest(fingerprints.get("weight_structure")),
    }


def environment_fingerprints(
    internal: Mapping[str, Any],
) -> tuple[str, str]:
    """Return the hardware/software hashes used by public staleness inputs."""

    hardware = _mapping(internal.get("hardware"))
    software = _mapping(internal.get("software"))
    system = _mapping(internal.get("system"))
    maca = _mapping(internal.get("maca"))
    hardware_facts = {
        "probe_executed": bool(hardware.get("probe_executed")),
        "attached_gpu_count": hardware.get("attached_gpu_count"),
        "gpu_models": list(hardware.get("gpu_models") or []),
        "gpu_memory_total_mib": list(hardware.get("gpu_memory_total_mib") or []),
        "driver_version": hardware.get("driver_version"),
        "maca_version": hardware.get("maca_version") or maca.get("version"),
    }
    software_facts = {
        "software": software,
        "python": system.get("python"),
        "platform": system.get("platform"),
    }
    return sha256_json(hardware_facts), sha256_json(software_facts)


def _public_environment(
    internal: Mapping[str, Any],
    *,
    probe_status: str,
) -> dict[str, Any]:
    hardware = _mapping(internal.get("hardware"))
    software = _mapping(internal.get("software"))
    system = _mapping(internal.get("system"))
    maca = _mapping(internal.get("maca"))
    official_collector = _mapping(internal.get("official_collector"))
    collector_facts = _mapping(official_collector.get("facts"))
    collector_verification = _mapping(official_collector.get("verification"))

    def observation_source(field: str, fallback: Any) -> Any:
        verification = _mapping(collector_verification.get(field))
        if verification.get("state") == "FILLED_FROM_OFFICIAL":
            return "vllm_collect_env"
        return fallback

    models = list(hardware.get("gpu_models") or [])
    memories = list(hardware.get("gpu_memory_total_mib") or [])
    attached = _integer(hardware.get("attached_gpu_count"), minimum=0) or 0
    device_count = max(attached, len(models), len(memories))
    devices = []
    probe_executed = bool(hardware.get("probe_executed"))
    for index in range(device_count):
        model = (
            models[index]
            if index < len(models)
            else models[0]
            if len(models) == 1
            else None
        )
        memory_mib = (
            memories[index]
            if index < len(memories)
            else memories[0]
            if len(memories) == 1
            else None
        )
        memory_gib = (
            float(memory_mib) / 1024
            if isinstance(memory_mib, (int, float))
            and not isinstance(memory_mib, bool)
            and memory_mib > 0
            else None
        )
        devices.append(
            {
                "index": index,
                "vendor": "MetaX" if model and "metax" in str(model).lower() else None,
                "model": str(model) if model is not None else None,
                "memory_gib": memory_gib,
                "device_id": None,
                "probe_status": (
                    "PASS" if probe_executed and model is not None else "UNKNOWN"
                ),
            }
        )

    components = []
    for name, version in sorted(software.items()):
        source = observation_source(
            f"software.{name}",
            "python-package-metadata",
        )
        components.append(
            {
                "name": str(name),
                "version": str(version) if version is not None else None,
                "probe_status": "PASS" if version is not None else "UNKNOWN",
                "source": str(source),
                "evidence_refs": [],
            }
        )
    observed_versions = (
        (
            "driver",
            hardware.get("driver_version"),
            observation_source("hardware.driver_version", "mx-smi"),
        ),
        (
            "maca",
            hardware.get("maca_version") or maca.get("version"),
            observation_source(
                "hardware.maca_version",
                hardware.get("mx_smi_path") or maca.get("source"),
            ),
        ),
        ("python", system.get("python"), "python-runtime"),
    )
    for name, version, source in observed_versions:
        components.append(
            {
                "name": name,
                "version": str(version) if version is not None else None,
                "probe_status": "PASS" if version is not None else "UNKNOWN",
                "source": str(source) if source is not None else None,
                "evidence_refs": [],
            }
        )
    if official_collector:
        status = str(official_collector.get("status") or "UNKNOWN").upper()
        mismatched = any(
            _mapping(value).get("state") == "MISMATCH"
            for value in collector_verification.values()
        )
        stable_fact_observed = any(
            value is not None and value != "" and value != []
            for value in collector_facts.values()
        )
        source_parts = [
            "collector=vllm_collect_env",
            f"executed={str(official_collector.get('executed') is True).lower()}",
            f"status={status}",
        ]
        stdout_digest = _digest(official_collector.get("stdout_sha256"))
        executable_digest = _digest(
            official_collector.get("executable_sha256")
        )
        if stdout_digest is not None:
            source_parts.append(f"stdout_sha256={stdout_digest['value']}")
        if executable_digest is not None:
            source_parts.append(
                f"executable_sha256={executable_digest['value']}"
            )
        components.append(
            {
                "name": "vllm_collect_env",
                "version": (
                    str(collector_facts["vllm_metax_version"])
                    if collector_facts.get("vllm_metax_version") is not None
                    else None
                ),
                "probe_status": (
                    "PASS"
                    if status == "COMPLETED"
                    and official_collector.get("executed") is True
                    and not mismatched
                    and stable_fact_observed
                    else "UNKNOWN"
                ),
                "source": ";".join(source_parts),
                "evidence_refs": [],
            }
        )
    hostname = system.get("hostname")
    host_id = (
        f"sha256:{sha256_json({'hostname': str(hostname)})}"
        if hostname
        else None
    )
    hardware_fingerprint, software_fingerprint = environment_fingerprints(internal)
    return {
        "probe_status": probe_status,
        "host_id": host_id,
        "gpu_devices": devices,
        "software_components": components,
        "hardware_fingerprint": _digest(hardware_fingerprint),
        "software_fingerprint": _digest(software_fingerprint),
    }


def _authority(value: Any) -> str | None:
    if isinstance(value, Mapping):
        value = value.get("level") or value.get("status")
    normalized = str(value).lower() if value is not None else ""
    aliases = {
        "authoritative": "official",
        "official": "official",
        "verified": "verified",
        "observed": "observed",
        "provisional": "provisional",
    }
    return aliases.get(normalized)


def _public_capability(
    internal: Mapping[str, Any],
    *,
    match_status: str,
) -> dict[str, Any]:
    raw = _mapping(internal.get("capabilities"))
    capability_id = (
        internal.get("capability_id")
        or internal.get("profile_id")
        or raw.get("capability_id")
    )
    if capability_id in {None, "", "none"} or not raw:
        capability_id = None
    authority = _authority(internal.get("authority") or internal.get("authority_level"))
    notes = [
        str(item)
        for item in raw.get("notes") or []
        if isinstance(item, str) and item
    ]
    if authority == "provisional":
        notes.append("Provisional capability data cannot independently establish PASS or FAIL.")
    if authority in {"official", "verified"} and internal.get("authoritative") is not True:
        assessment = _mapping(internal.get("authority_assessment"))
        reasons = [
            str(item)
            for item in assessment.get("reasons") or []
            if isinstance(item, str) and item
        ]
        notes.append(
            "Declared authority is not effective for this report"
            + (f": {'; '.join(reasons)}." if reasons else ".")
        )
    return {
        "match_status": match_status,
        "capability_id": str(capability_id) if capability_id is not None else None,
        "schema_version": (
            str(internal["schema_version"])
            if internal.get("schema_version")
            else None
        ),
        "authority": authority,
        "digest": _digest(internal.get("fingerprint")),
        "snapshot_artifact": (
            str(internal.get("snapshot_artifact") or internal.get("source_path"))
            if internal.get("snapshot_artifact") or internal.get("source_path")
            else None
        ),
        "matched_profile_ids": [],
        "notes": notes,
    }


def _decision(
    assessment: AssessmentResult,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    final_decision = assessment.final_decision
    if final_decision is FinalDecision.BLOCKED:
        status = "FAIL"
        deployable = False
        decisive_status = "FAIL"
    elif final_decision is FinalDecision.OBSERVED_RUNTIME_PASS:
        status = "PASS"
        deployable = None
        decisive_status = None
    else:
        status = "UNKNOWN"
        deployable = None
        decisive_status = (
            "UNKNOWN"
            if final_decision is FinalDecision.UNKNOWN
            else None
        )
    decisive = [
        item["finding_id"]
        for item in findings
        if decisive_status is not None and item["status"] == decisive_status
    ]
    return {
        "final_decision": final_decision.value,
        "status": status,
        "deployable": deployable,
        "summary": assessment.summary,
        "reason_code": assessment.reason_code,
        "decisive_finding_ids": decisive,
    }


def _artifact(
    artifact_id: str,
    path: str,
    media_type: str,
    *,
    redacted: bool,
) -> dict[str, Any]:
    return {
        "artifact_id": artifact_id,
        "path": path,
        "media_type": media_type,
        "digest": None,
        "size_bytes": None,
        "redacted": redacted,
    }


def _reproduction_command(internal: Mapping[str, Any]) -> list[str]:
    request = _mapping(internal.get("request"))
    capability = _mapping(internal.get("capability"))
    command = [
        "metax-model-preflight",
        "doctor",
        str(request.get("model") or "<model>"),
    ]
    if request.get("revision"):
        command.extend(("--revision", str(request["revision"])))
    if request.get("allow_download"):
        command.append("--allow-download")
    if capability.get("source_path"):
        command.extend(("--capabilities", str(capability["source_path"])))
    if request.get("probe_hardware"):
        command.append("--probe-hardware")
    if request.get("run_runtime"):
        command.append("--run-runtime")
    command.extend(
        (
            "--tensor-parallel-size",
            str(request.get("tensor_parallel_size") or 1),
            "--max-model-len",
            str(request.get("max_model_len") or 256),
            "--runtime-timeout",
            str(request.get("runtime_timeout_seconds") or 1800),
        )
    )
    return command


def _public_evidence(internal: Mapping[str, Any]) -> dict[str, Any]:
    artifacts = [
        _artifact(
            "artifact:report-json",
            "report.json",
            "application/json",
            redacted=True,
        ),
        _artifact(
            "artifact:report-text",
            "report.txt",
            "text/plain",
            redacted=True,
        ),
        _artifact(
            "artifact:tensor-manifest",
            "tensor-manifest.jsonl",
            "application/x-ndjson",
            redacted=False,
        ),
        _artifact(
            "artifact:bundle-manifest",
            "manifest.json",
            "application/json",
            redacted=False,
        ),
    ]
    runtime = _mapping(internal.get("runtime"))
    runtime_evidence = _mapping(runtime.get("evidence"))
    if runtime.get("executed"):
        artifacts.append(
            _artifact(
                "artifact:runtime-result",
                "runtime/runtime-result.json",
                "application/json",
                redacted=False,
            )
        )
        runtime_paths = (
            ("stdout_log", "runtime-stdout", "text/plain"),
            ("stderr_log", "runtime-stderr", "text/plain"),
        )
        for key, label, media_type in runtime_paths:
            value = runtime_evidence.get(key)
            if not value:
                continue
            artifacts.append(
                _artifact(
                    f"artifact:{label}",
                    f"runtime/{Path(str(value)).name}",
                    media_type,
                    redacted=False,
                )
            )
    capability = _mapping(internal.get("capability"))
    capability_snapshot = capability.get("snapshot_artifact")
    if capability_snapshot:
        artifacts.append(
            _artifact(
                "artifact:capability-snapshot",
                str(capability_snapshot),
                "application/json",
                redacted=False,
            )
        )
    request = _mapping(internal.get("request"))
    gpu_required = bool(request.get("probe_hardware") or request.get("run_runtime"))
    return {
        "bundle_format": EVIDENCE_BUNDLE_FORMAT,
        "artifacts": artifacts,
        "redactions": [
            "credential-like keys are replaced with <redacted>",
            "Hugging Face access-token patterns are replaced with <redacted-hf-token>",
            "host_id is one-way hashed in the public environment section",
        ],
        "reproduction": {
            "command": _reproduction_command(internal),
            "network_required": bool(request.get("allow_download")),
            "gpu_required": gpu_required,
            "notes": [
                "Use a fresh output directory for every reproduction.",
                (
                    "GPU runtime was requested and still requires the explicit environment gate."
                    if request.get("run_runtime")
                    else "Runtime was not requested; this runtime path is NOT_RUN."
                ),
            ],
        },
    }


def _public_validity(
    internal: Mapping[str, Any],
    *,
    generated_at: str,
    hardware_fingerprint: Any,
    software_fingerprint: Any,
    ruleset_version: str,
    tool_version: str,
) -> dict[str, Any]:
    keys = _mapping(internal.get("keys"))
    legacy_status = str(internal.get("status") or "UNKNOWN").upper()
    model_fingerprint = _digest(keys.get("model_state"))
    capability_digest = _digest(keys.get("capability"))
    status = {
        "CURRENT": "VALID",
        "VALID": "VALID",
        "STALE": "STALE",
    }.get(legacy_status, "UNKNOWN")
    if status == "VALID" and (
        model_fingerprint is None
        or hardware_fingerprint is None
        or software_fingerprint is None
        or capability_digest is None
    ):
        status = "UNKNOWN"
    return {
        "status": status,
        "assessed_at": generated_at,
        "reason": (
            "Evidence fingerprints were captured for this report."
            if status == "VALID"
            else "Evidence validity could not be fully established."
        ),
        "staleness_inputs": {
            "model_fingerprint": model_fingerprint,
            "hardware_fingerprint": hardware_fingerprint,
            "software_fingerprint": software_fingerprint,
            "capability_digest": capability_digest,
            "ruleset_version": str(
                keys.get("rule_catalog_version") or ruleset_version
            ),
            "tool_version": str(keys.get("tool_version") or tool_version),
        },
        "invalidated_by": [
            "model",
            "hardware",
            "driver",
            "maca",
            "mcoplib",
            "vllm_metax",
            "pytorch",
            "capability",
            "ruleset",
            "tool",
        ],
    }


def adapt_report(internal_report: Mapping[str, Any]) -> dict[str, Any]:
    """Return a report that conforms to the public Draft 2020-12 schema."""

    internal = dict(internal_report)
    internal_stages = [
        _mapping(stage) for stage in internal.get("stages") or []
    ]
    findings, finding_ids, aliases_used = _public_findings(internal_stages)
    stages = _public_stages(internal_stages, finding_ids)
    request = _mapping(internal.get("request"))
    tool = _mapping(internal.get("tool"))
    model_input = str(request.get("model") or "<model>")
    model_internal = _mapping(internal.get("model"))
    environment_internal = _mapping(internal.get("environment"))
    capability_internal = _mapping(internal.get("capability"))
    status = _status(internal.get("status"))
    summary = str(internal.get("summary") or "Preflight decision is unavailable.")
    if (
        request.get("run_runtime")
        and status == "PASS"
        and stages["runtime"]["status"] != "PASS"
    ):
        status = "UNKNOWN"
        summary = (
            "Runtime was requested, but complete four-phase and worker lifecycle "
            "evidence is unavailable."
        )
    assessment = assess_public_stages(
        stages,
        legacy_status=status,
        legacy_summary=summary,
    )
    generated_at = str(internal.get("generated_at"))
    tool_version = str(tool.get("version") or "unknown")
    ruleset_version = str(
        tool.get("rule_catalog_version")
        or tool.get("ruleset_version")
        or "unknown"
    )
    environment = _public_environment(
        environment_internal,
        probe_status=stages["environment"]["status"],
    )
    public = {
        "$schema": PUBLIC_SCHEMA_ID,
        "schema_version": PUBLIC_SCHEMA_VERSION,
        "report_id": str(internal.get("report_id") or "report:unknown"),
        "generated_at": generated_at,
        "tool": {
            "name": "metax-model-preflight",
            "version": tool_version,
            "ruleset_version": ruleset_version,
            "build_revision": tool.get("build_revision"),
        },
        "request": {
            "model_input": model_input,
            "requested_revision": request.get("revision"),
            "mode": "full" if request.get("run_runtime") else "static-only",
            "options": {
                "allow_download": bool(request.get("allow_download")),
                "probe_hardware": bool(request.get("probe_hardware")),
                "run_runtime": bool(request.get("run_runtime")),
                "tensor_parallel_size": request.get("tensor_parallel_size"),
                "max_model_len": request.get("max_model_len"),
                "runtime_timeout_seconds": request.get("runtime_timeout_seconds"),
            },
        },
        "model": _public_model(
            model_internal,
            model_status=stages["static_model"]["status"],
            model_input=model_input,
            requested_revision=request.get("revision"),
        ),
        "environment": environment,
        "capability": _public_capability(
            capability_internal,
            match_status=stages["capability_match"]["status"],
        ),
        "stages": stages,
        "assessment": assessment.components.to_dict(),
        "findings": findings,
        "decision": _decision(assessment, findings),
        "evidence": _public_evidence(internal),
        "validity": _public_validity(
            _mapping(internal.get("validity")),
            generated_at=generated_at,
            hardware_fingerprint=environment["hardware_fingerprint"],
            software_fingerprint=environment["software_fingerprint"],
            ruleset_version=ruleset_version,
            tool_version=tool_version,
        ),
        "extensions": {
            "internal": internal,
            "rule_id_aliases": aliases_used,
        },
    }
    return public
