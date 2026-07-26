"""CPU-safe Route B static lint orchestration.

Unlike ``doctor``, this path does not collect MetaX capabilities, environment
facts, hardware state, or runtime evidence.  It resolves a checkpoint, reads
JSON and safetensors headers, and evaluates only the packaged static contracts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import metadata
from typing import Any

from . import __version__
from .checks import model_findings
from .checks.tp_contracts import (
    RulesetContractError,
    StaticRuleset,
    load_static_ruleset,
    normalize_stable_version,
)
from .errors import ModelResolutionError
from .model.inspector import ModelInspection, inspect_model
from .model.resolver import ResolvedModel, resolve_model
from .models import Finding, Stage, Status, aggregate_findings
from .util import redact


@dataclass(frozen=True)
class LintOptions:
    model: str
    revision: str | None = None
    allow_download: bool = False
    tensor_parallel_size: int = 1
    target_vllm_version: str | None = None


@dataclass(frozen=True)
class TargetVersion:
    requested_version: str | None
    version: str | None
    normalized_version: str | None
    source: str
    required_for_selected_checks: bool
    observation: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": "vllm",
            "requested_version": self.requested_version,
            "version": self.version,
            "normalized_version": self.normalized_version,
            "source": self.source,
            "required_for_selected_checks": self.required_for_selected_checks,
            "observation": self.observation,
            "error": self.error,
        }


@dataclass(frozen=True)
class LintResult:
    status: Status
    report: dict[str, Any]


_STABLE_ROUTE_B_RULE_IDS = (
    "MXPF-WEIGHT-001",
    "MXPF-WEIGHT-002",
    "MXPF-WEIGHT-003",
)


def _complete_stable_findings(
    findings: list[Finding],
    stable_rule_ids: tuple[str, ...],
) -> list[Finding]:
    """Guarantee exactly one finding for every stable Route B rule."""

    completed = list(findings)
    for rule_id in stable_rule_ids:
        matches = [
            finding for finding in completed if finding.rule_id == rule_id
        ]
        if len(matches) == 1:
            continue
        completed = [
            finding for finding in completed if finding.rule_id != rule_id
        ]
        completed.append(
            Finding(
                rule_id=rule_id,
                status=Status.UNKNOWN,
                stage=Stage.MODEL,
                summary=(
                    "stable rule could not produce one trustworthy conclusion"
                ),
                details=(
                    "the rule was not reached"
                    if not matches
                    else "the evaluator produced duplicate conclusions"
                ),
                suggestion=(
                    "Resolve the earlier workflow error and retry; do not "
                    "interpret an incomplete stable rule set as PASS."
                ),
                evidence={"observed_finding_count": len(matches)},
            )
        )
    return completed


def _target_version(
    explicit: str | None,
    *,
    tensor_parallel_size: int,
) -> TargetVersion:
    required = tensor_parallel_size >= 1
    if explicit is not None:
        value = explicit.strip()
        return TargetVersion(
            requested_version=explicit,
            version=value or None,
            normalized_version=normalize_stable_version(value),
            source="cli",
            required_for_selected_checks=required,
            observation="--target-vllm-version",
        )
    try:
        observed = metadata.version("vllm")
    except metadata.PackageNotFoundError:
        return TargetVersion(
            requested_version=None,
            version=None,
            normalized_version=None,
            source="unavailable",
            required_for_selected_checks=required,
            observation="importlib.metadata",
            error="installed vllm distribution metadata was not found",
        )
    except Exception as exc:
        return TargetVersion(
            requested_version=None,
            version=None,
            normalized_version=None,
            source="unavailable",
            required_for_selected_checks=required,
            observation="importlib.metadata",
            error=f"{type(exc).__name__}: {exc}",
        )
    return TargetVersion(
        requested_version=None,
        version=observed,
        normalized_version=normalize_stable_version(observed),
        source="installed-package-metadata",
        required_for_selected_checks=required,
        observation="importlib.metadata.version('vllm')",
    )


def _target_finding(
    target: TargetVersion,
    ruleset: StaticRuleset | None,
) -> Finding:
    if target.version is None:
        return Finding(
            rule_id="MXPF-TARGET-VLLM",
            status=Status.UNKNOWN,
            stage=Stage.MODEL,
            summary="target vLLM version is unavailable",
            details=target.error or "",
            suggestion=(
                "Pass --target-vllm-version, or run lint where vLLM distribution "
                "metadata is installed."
            ),
            evidence=target.to_dict(),
        )
    if target.normalized_version is None:
        return Finding(
            rule_id="MXPF-TARGET-VLLM",
            status=Status.UNKNOWN,
            stage=Stage.MODEL,
            summary="target vLLM version is not a stable X.Y.Z version",
            suggestion="Pass the exact stable target version, for example 0.20.0.",
            evidence=target.to_dict(),
        )
    supported = sorted(
        {
            str(version)
            for contract in ruleset.contracts
            for version in contract["target_vllm_versions"]
        }
    ) if ruleset is not None else []
    if ruleset is not None and target.normalized_version not in supported:
        return Finding(
            rule_id="MXPF-TARGET-VLLM",
            status=Status.UNKNOWN,
            stage=Stage.MODEL,
            summary="target vLLM version is outside the reviewed static ruleset",
            suggestion=(
                "Use a reviewed target version or contribute a source-pinned "
                "contract for this exact release."
            ),
            evidence={**target.to_dict(), "supported_versions": supported},
        )
    return Finding(
        rule_id="MXPF-TARGET-VLLM",
        status=Status.PASS,
        stage=Stage.MODEL,
        summary="target vLLM version is explicit or observable",
        evidence=target.to_dict(),
    )


def _ruleset_finding(
    ruleset: StaticRuleset | None,
    error: RulesetContractError | None,
) -> Finding:
    if ruleset is None:
        return Finding(
            rule_id="MXPF-STATIC-RULESET",
            status=Status.UNKNOWN,
            stage=Stage.MODEL,
            summary="the packaged static ruleset is unavailable or untrusted",
            details=f"{type(error).__name__}: {error}" if error else "",
            suggestion="Reinstall a complete metax-model-preflight package.",
        )
    return Finding(
        rule_id="MXPF-STATIC-RULESET",
        status=Status.PASS,
        stage=Stage.MODEL,
        summary="the versioned Route B static ruleset is loaded",
        evidence=ruleset.public_dict(),
    )


def _resolution_finding(resolved: ResolvedModel) -> Finding:
    return Finding(
        rule_id="MXPF-000-RESOLUTION",
        status=Status.PASS,
        stage=Stage.RESOLUTION,
        summary="model reference resolved",
        evidence=resolved.to_dict(),
    )


def _resolution_error_finding(exc: Exception) -> Finding:
    suggestion = (
        exc.suggestion
        if isinstance(exc, ModelResolutionError)
        else "Check the path, cache, network access, credentials, and filesystem permissions."
    )
    return Finding(
        rule_id="MXPF-000-RESOLUTION",
        status=Status.UNKNOWN,
        stage=Stage.RESOLUTION,
        summary="model reference could not be resolved",
        details=f"{type(exc).__name__}: {exc}",
        suggestion=suggestion,
    )


def _inspection_error_finding(exc: Exception) -> Finding:
    deterministic = isinstance(
        exc,
        (json.JSONDecodeError, UnicodeDecodeError, ValueError),
    ) and not isinstance(exc, OSError)
    return Finding(
        rule_id="MXPF-WEIGHT-003",
        status=Status.FAIL if deterministic else Status.UNKNOWN,
        stage=Stage.MODEL,
        summary=(
            "checkpoint metadata is malformed"
            if deterministic
            else "checkpoint metadata could not be inspected"
        ),
        details=f"{type(exc).__name__}: {exc}",
        suggestion=(
            "Restore config/index metadata from the exact model revision."
            if deterministic
            else "Check read permissions and install the CPU lint dependencies, then retry."
        ),
    )


def _model_summary(
    resolved: ResolvedModel | None,
    inspection: ModelInspection | None,
) -> dict[str, Any] | None:
    if resolved is None:
        return None
    result: dict[str, Any] = {
        "source": resolved.to_dict(),
        "architecture": None,
        "model_type": None,
        "quantization": None,
        "tensor_summary": None,
        "fingerprints": None,
    }
    if inspection is None:
        return result
    quantization = {
        key: inspection.quantization.get(key)
        for key in (
            "method",
            "bits",
            "group_size",
            "zero_point",
            "symmetric",
            "desc_act",
            "packing",
            "scale_dtype",
            "compute_dtype",
            "family",
        )
    }
    result.update(
        {
            "architecture": inspection.architecture,
            "model_type": inspection.config.get("model_type"),
            "quantization": quantization,
            "tensor_summary": inspection.tensor_summary,
            "fingerprints": inspection.fingerprints,
        }
    )
    return redact(result)


def _summary(status: Status) -> str:
    if status is Status.FAIL:
        return "one or more deterministic static checkpoint contracts failed"
    if status is Status.UNKNOWN:
        return "no complete static conclusion is possible from the trusted evidence"
    return "all applicable Route B static checkpoint contracts passed"


def run_lint(options: LintOptions) -> LintResult:
    """Run static lint without collecting any MetaX environment/runtime state."""

    findings: list[Finding] = []
    target = _target_version(
        options.target_vllm_version,
        tensor_parallel_size=options.tensor_parallel_size,
    )
    ruleset: StaticRuleset | None
    ruleset_error: RulesetContractError | None = None
    try:
        ruleset = load_static_ruleset()
    except RulesetContractError as exc:
        ruleset = None
        ruleset_error = exc
    findings.append(_target_finding(target, ruleset))
    findings.append(_ruleset_finding(ruleset, ruleset_error))

    resolved: ResolvedModel | None = None
    inspection: ModelInspection | None = None
    try:
        resolved = resolve_model(
            options.model,
            revision=options.revision,
            allow_download=options.allow_download,
        )
    except Exception as exc:
        findings.append(_resolution_error_finding(exc))
    else:
        findings.append(_resolution_finding(resolved))
        try:
            inspection = inspect_model(resolved)
        except Exception as exc:
            findings.append(_inspection_error_finding(exc))
        else:
            try:
                static_findings = model_findings(
                    inspection,
                    tensor_parallel_size=options.tensor_parallel_size,
                    vllm_version=target.version,
                )
            except Exception as exc:
                findings.append(
                    Finding(
                        rule_id="MXPF-STATIC-LINT",
                        status=Status.UNKNOWN,
                        stage=Stage.MODEL,
                        summary="static rules could not be evaluated completely",
                        details=f"{type(exc).__name__}: {exc}",
                        suggestion=(
                            "Verify the installed package and retry; do not treat "
                            "this incomplete run as a compatibility failure."
                        ),
                    )
                )
            else:
                findings.extend(static_findings)

    stable_rule_ids = (
        ruleset.stable_rule_ids
        if ruleset is not None
        else _STABLE_ROUTE_B_RULE_IDS
    )
    findings = _complete_stable_findings(findings, stable_rule_ids)
    findings.sort(
        key=lambda finding: (
            finding.stage.value,
            finding.rule_id,
            finding.status.value,
            finding.summary,
        )
    )
    status = aggregate_findings(findings)
    finding_dicts = [finding.to_dict() for finding in findings]
    ruleset_record = (
        ruleset.public_dict()
        if ruleset is not None
        else {
            "id": None,
            "version": None,
            "sha256": None,
            "stable_rule_ids": [],
            "preview_rule_ids": [],
            "layout_contract_ids": [],
            "contract_ids": [],
            "error": (
                f"{type(ruleset_error).__name__}: {ruleset_error}"
                if ruleset_error
                else "unknown ruleset error"
            ),
        }
    )
    report: dict[str, Any] = {
        "$schema": "urn:metax:model-preflight:schema:lint-report:1.0.0",
        "schema_version": "1.0.0",
        "command": "lint",
        "status": status.value,
        "summary": _summary(status),
        "tool": {
            "name": "metax-model-preflight",
            "version": __version__,
        },
        "request": {
            "model": options.model,
            "revision": options.revision,
            "allow_download": options.allow_download,
            "tensor_parallel_size": options.tensor_parallel_size,
        },
        "target_vllm": target.to_dict(),
        "ruleset": ruleset_record,
        "scope": {
            "model_static_metadata": "COLLECTED" if inspection is not None else "UNKNOWN",
            "quantized_projection_contracts": (
                "EVALUATED" if inspection is not None else "UNKNOWN"
            ),
            "non_quantized_weight_completeness": "NOT_CHECKED",
            "metax_environment": "NOT_COLLECTED",
            "metax_capabilities": "NOT_COLLECTED",
            "hardware": "NOT_PROBED",
            "runtime": "NOT_RUN",
        },
        "model": _model_summary(resolved, inspection),
        "findings": finding_dicts,
        "statistics": {
            "finding_counts": {
                candidate.value: sum(
                    finding.status is candidate for finding in findings
                )
                for candidate in Status
            }
        },
    }
    return LintResult(status=status, report=redact(report))


def render_lint_text(report: dict[str, Any]) -> str:
    """Render a compact view from the JSON source of truth."""

    target = report["target_vllm"]
    ruleset = report["ruleset"]
    target_label = target["version"] or "unavailable"
    lines = [
        "MetaX Model Preflight - Route B static lint",
        f"Status: {report['status']}",
        f"Summary: {report['summary']}",
        f"Target vLLM: {target_label} ({target['source']})",
        (
            "Ruleset: "
            f"{ruleset.get('id') or 'unavailable'} "
            f"{ruleset.get('version') or ''} "
            f"sha256:{ruleset.get('sha256') or 'unavailable'}"
        ).rstrip(),
        "Findings:",
    ]
    for finding in report["findings"]:
        lines.append(
            f"  [{finding['status']}] {finding['rule_id']}: {finding['summary']}"
        )
        if finding.get("suggestion"):
            lines.append(f"    Suggestion: {finding['suggestion']}")
    lines.extend(
        [
            "Scope: static checkpoint metadata only; no MetaX environment, "
            "hardware, capability, or runtime data was collected.",
            "Non-quantized architecture weight completeness is not checked.",
            "PASS is not a deployment certification.",
        ]
    )
    return "\n".join(lines) + "\n"


__all__ = [
    "LintOptions",
    "LintResult",
    "TargetVersion",
    "render_lint_text",
    "run_lint",
]
