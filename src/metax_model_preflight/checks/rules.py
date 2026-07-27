"""First-phase GPTQ/AWQ rules.

Rule mechanics live here; target-specific allowed values live in capability
manifests. Missing capability data is UNKNOWN, never an implicit rejection.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable
from typing import Any

from ..metax.capabilities import CapabilityProfile
from ..model.inspector import ModelInspection
from ..models import Finding, Stage, Status
from .tp_contracts import (
    RulesetContractError,
    select_layout_contract,
    select_tp_contract,
)


def _finding(
    rule_id: str,
    status: Status,
    stage: Stage,
    summary: str,
    *,
    details: str = "",
    suggestion: str = "",
    evidence: dict[str, Any] | None = None,
    source: str = "",
) -> Finding:
    return Finding(
        rule_id=rule_id,
        status=status,
        stage=stage,
        summary=summary,
        details=details,
        suggestion=suggestion,
        evidence=evidence or {},
        source=source,
    )


def _config_value_for_contract(
    model: ModelInspection,
    keys: list[str],
) -> tuple[Any, str | None]:
    raw = model.quantization.get("raw")
    if not isinstance(raw, dict):
        return None, None
    for key in keys:
        if key in raw and raw[key] is not None:
            return raw[key], key
    return None, None


def _format_contract_check(
    model: ModelInspection,
    *,
    family: str,
) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "family": family,
        "architecture": model.architecture,
        "model_type": model.config.get("model_type"),
    }

    def result(
        status: Status,
        reason: str,
        **extra: Any,
    ) -> dict[str, Any]:
        return {
            **evidence,
            "status": status.value,
            "reason": reason,
            **extra,
        }

    try:
        selection = select_layout_contract(
            family=family,
            architecture=model.architecture,
            model_type=model.config.get("model_type"),
        )
    except RulesetContractError as exc:
        return result(
            Status.UNKNOWN,
            "the packaged checkpoint format ruleset could not be trusted",
            ruleset_error=f"{type(exc).__name__}: {exc}",
        )
    contract = selection.contract
    if contract is None:
        return result(
            Status.UNKNOWN,
            "no reviewed checkpoint format contract matches this model",
        )
    constraint = contract["format_constraints"][family]
    evidence.update(
        {
            "contract_id": contract["contract_id"],
            "ruleset_id": selection.ruleset.ruleset_id,
            "ruleset_version": selection.ruleset.version,
            "ruleset_sha256": selection.ruleset.sha256,
            "contract_sources": selection.sources,
            "constraint": constraint,
        }
    )

    required_fields = list(constraint["required_config_fields"])
    expected_types = dict(constraint["required_config_types"])
    accepted_keys = dict(constraint["accepted_config_keys"])
    allowed_config_values = dict(constraint["allowed_config_values"])
    required_fields.extend(constraint["family_identity_config_fields"])
    expected_types.update(constraint["family_identity_config_types"])
    accepted_keys.update(constraint["family_identity_config_keys"])
    allowed_config_values.update(
        constraint["family_identity_allowed_values"]
    )
    selected_keys: dict[str, str] = {}
    values: dict[str, Any] = {}
    for field in required_fields:
        value, selected_key = _config_value_for_contract(
            model,
            accepted_keys[field],
        )
        values[field] = value
        if selected_key is not None:
            selected_keys[field] = selected_key
    missing = sorted(field for field, value in values.items() if value is None)
    if missing:
        deterministic_required = {
            "gptq": {"bits", "group_size", "desc_act"},
            "awq": {"bits", "group_size", "zero_point"},
        }[family]
        status = (
            Status.FAIL
            if set(missing) & deterministic_required
            else Status.UNKNOWN
        )
        return result(
            status,
            "required quantization configuration fields are missing",
            missing_config_fields=missing,
            accepted_config_keys={
                field: accepted_keys[field] for field in missing
            },
        )

    invalid_types: dict[str, str] = {}
    for field, expected in expected_types.items():
        value = values[field]
        valid = (
            expected == "boolean"
            and isinstance(value, bool)
            or expected == "integer"
            and isinstance(value, int)
            and not isinstance(value, bool)
            or expected == "string"
            and isinstance(value, str)
            and bool(value.strip())
        )
        if not valid:
            invalid_types[field] = type(value).__name__
    if invalid_types:
        return result(
            Status.UNKNOWN,
            "quantization configuration field types are outside the reviewed contract",
            invalid_config_field_types=invalid_types,
        )

    bits = values["bits"]
    if bits not in constraint["allowed_bits"]:
        return result(
            Status.UNKNOWN,
            "quantization bit width is outside the reviewed stable contract",
            bits=bits,
            allowed_bits=constraint["allowed_bits"],
        )
    group_size = values["group_size"]
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
        return result(
            Status.UNKNOWN,
            "group_size mode is outside the reviewed stable contract",
            group_size=group_size,
            group_size_modes=constraint["group_size_modes"],
        )

    disallowed_values: dict[str, Any] = {}
    for field, allowed in allowed_config_values.items():
        value = values[field]
        normalized = (
            value.strip().lower().replace("-", "_")
            if isinstance(value, str)
            else value
        )
        normalized_allowed = [
            item.strip().lower().replace("-", "_")
            if isinstance(item, str)
            else item
            for item in allowed
        ]
        if normalized not in normalized_allowed:
            disallowed_values[field] = value
    if disallowed_values:
        return result(
            Status.UNKNOWN,
            "quantization configuration values are outside the reviewed contract",
            disallowed_config_values=disallowed_values,
        )

    packing = model.quantization.get("packing")
    if packing is not None:
        normalized_packing = str(packing).strip().lower().replace("-", "_")
        if normalized_packing not in constraint[
            "allowed_explicit_checkpoint_formats"
        ]:
            return result(
                Status.UNKNOWN,
                "explicit checkpoint packing is outside the reviewed contract",
                checkpoint_format=packing,
                allowed_explicit_checkpoint_formats=constraint[
                    "allowed_explicit_checkpoint_formats"
                ],
            )

    raw = model.quantization.get("raw")
    unsupported_nonempty: list[str] = []
    if isinstance(raw, dict):
        for field in constraint["unsupported_nonempty_config_fields"]:
            value = raw.get(field)
            if value not in (None, False, "", [], {}):
                unsupported_nonempty.append(field)
    if unsupported_nonempty:
        return result(
            Status.UNKNOWN,
            "optional quantization scope or override fields are not modeled",
            unsupported_nonempty_config_fields=sorted(unsupported_nonempty),
        )

    return result(
        Status.PASS,
        "quantization configuration matches the reviewed format contract",
        observed_config={
            field: values[field]
            for field in required_fields
        },
        selected_config_keys=selected_keys,
        checkpoint_format=packing,
    )


def _quantization_source_contract_check(
    model: ModelInspection,
    *,
    format_check: dict[str, Any],
) -> dict[str, Any]:
    constraint = format_check.get("constraint")
    sources = model.quantization.get("metadata_sources", [])
    selected = model.quantization.get("selected_source")
    conflicts = model.quantization.get("source_conflicts", [])
    comparison_unknowns = model.quantization.get(
        "source_comparison_unknowns",
        [],
    )
    evidence = {
        "selected_source": selected,
        "metadata_sources": sources,
        "source_conflicts": conflicts,
        "source_comparison_unknowns": comparison_unknowns,
    }
    if not isinstance(constraint, dict):
        return {
            **evidence,
            "status": Status.UNKNOWN.value,
            "reason": "no trusted loader source-selection contract is available",
        }
    source_names = [
        str(source.get("source"))
        for source in sources
        if isinstance(source, dict)
    ]
    embedded = str(constraint["embedded_config_source"])
    invalid_embedded = any(
        isinstance(issue, dict)
        and issue.get("field") == "quantization_config"
        for issue in comparison_unknowns
    )
    if invalid_embedded:
        return {
            **evidence,
            "status": Status.FAIL.value,
            "reason": "embedded quantization_config is not a JSON object",
        }
    if embedded in source_names:
        if selected != embedded:
            return {
                **evidence,
                "status": Status.FAIL.value,
                "reason": (
                    "embedded quantization_config exists but cannot provide "
                    "the selected quantization fields"
                ),
            }
        return {
            **evidence,
            "status": Status.PASS.value,
            "reason": (
                "embedded quantization_config is the authoritative loader source"
            ),
            "ignored_sidecars": sorted(
                name for name in source_names if name != embedded
            ),
        }

    allowed = set(constraint["fallback_sidecar_filenames"])
    applicable = sorted(name for name in source_names if name in allowed)
    ignored = sorted(name for name in source_names if name not in allowed)
    evidence.update(
        {
            "allowed_fallback_sidecars": sorted(allowed),
            "applicable_sidecars": applicable,
            "ignored_sidecars": ignored,
        }
    )
    invalid_sources = {
        str(issue.get("source") or issue.get("left_source"))
        for issue in comparison_unknowns
        if isinstance(issue, dict)
        and (issue.get("source") or issue.get("left_source"))
    }
    if len(applicable) != 1:
        return {
            **evidence,
            "status": Status.FAIL.value,
            "reason": (
                "the target loader requires exactly one applicable "
                "fallback quantization config file"
            ),
        }
    if applicable[0] in invalid_sources:
        issue_status = (
            Status.UNKNOWN
            if any(
                isinstance(issue, dict)
                and str(
                    issue.get("source") or issue.get("left_source")
                ) == applicable[0]
                and issue.get("classification") == "UNKNOWN"
                for issue in comparison_unknowns
            )
            else Status.FAIL
        )
        return {
            **evidence,
            "status": issue_status.value,
            "reason": (
                "the loader-selected quantization sidecar is unreadable"
                if issue_status is Status.UNKNOWN
                else "the loader-selected quantization sidecar is malformed"
            ),
        }
    if selected != applicable[0]:
        return {
            **evidence,
            "status": Status.UNKNOWN.value,
            "reason": (
                "inspected quantization fields do not come from the loader-selected sidecar"
            ),
        }
    return {
        **evidence,
        "status": Status.PASS.value,
        "reason": "one loader-recognized fallback quantization config was selected",
    }


def model_findings(
    model: ModelInspection,
    *,
    tensor_parallel_size: int = 1,
    vllm_version: str | None = None,
) -> list[Finding]:
    findings = [_weight_consistency_finding(model)]
    findings.extend(
        _tensor_layout_findings(
            model,
            tensor_parallel_size=tensor_parallel_size,
            vllm_version=vllm_version,
        )
    )
    return findings


def _weight_consistency_finding(model: ModelInspection) -> Finding:
    subchecks: list[dict[str, Any]] = []

    def add(
        name: str,
        status: Status,
        summary: str,
        *,
        evidence: dict[str, Any] | None = None,
        suggestion: str = "",
    ) -> None:
        subchecks.append(
            {
                "name": name,
                "status": status.value,
                "summary": summary,
                "evidence": evidence or {},
                "suggestion": suggestion,
            }
        )

    if model.config_present:
        add(
            "config",
            Status.PASS,
            "config.json is present and readable",
            evidence={"architecture": model.architecture},
        )
    else:
        add(
            "config",
            Status.FAIL,
            "config.json is missing",
            suggestion="Restore the model's Hugging Face config.json.",
        )

    if model.weight_files_present:
        add(
            "weight_files",
            Status.PASS,
            f"found {len(model.weight_files)} safetensors shard(s)",
            evidence={
                "shard_count": len(model.weight_files),
                "total_bytes": sum(
                    int(item.get("size", 0)) for item in model.weight_files
                ),
            },
        )
    elif model.unsupported_weight_files:
        add(
            "weight_files",
            Status.UNKNOWN,
            "weight files exist, but their format is outside the safetensors contract",
            evidence={
                "unsupported_weight_files": model.unsupported_weight_files,
            },
            suggestion=(
                "Use a safetensors checkpoint for static linting, or treat this "
                "checkpoint's weight integrity as unverified."
            ),
        )
    else:
        add(
            "weight_files",
            Status.FAIL,
            "no safetensors weights were found",
            suggestion=(
                "Check that all safetensors shards are present in the model directory."
            ),
        )

    if model.missing_shards:
        add(
            "index_and_headers",
            Status.FAIL,
            "the safetensors index references missing shards",
            suggestion="Re-fetch the exact model revision and verify Git LFS completion.",
            evidence={"missing_shards": model.missing_shards},
        )
    elif (
        model.index_missing_tensors
        or model.index_unlisted_tensors
        or model.index_wrong_shard_tensors
        or model.duplicate_tensor_locations
    ):
        add(
            "index_and_headers",
            Status.FAIL,
            "the safetensors index and shard headers disagree",
            suggestion="Restore a consistent index and shard set from one model revision.",
            evidence={
                "missing_tensor_count": len(model.index_missing_tensors),
                "unlisted_tensor_count": len(model.index_unlisted_tensors),
                "wrong_shard_tensor_count": len(
                    model.index_wrong_shard_tensors
                ),
                "duplicate_tensor_count": len(
                    model.duplicate_tensor_locations
                ),
                "missing_tensor_sample": model.index_missing_tensors[:20],
                "unlisted_tensor_sample": model.index_unlisted_tensors[:20],
                "wrong_shard_tensor_sample": (
                    model.index_wrong_shard_tensors[:20]
                ),
                "duplicate_tensor_sample": (
                    model.duplicate_tensor_locations[:20]
                ),
            },
        )
    elif model.scan_errors:
        corrupt = [
            error
            for error in model.scan_errors
            if error.get("error_type") in {"SafetensorError", "InvalidHeader"}
        ]
        add(
            "index_and_headers",
            Status.FAIL if corrupt else Status.UNKNOWN,
            (
                "one or more safetensors headers are invalid"
                if corrupt
                else "safetensors metadata could not be fully scanned"
            ),
            suggestion=(
                "Restore the affected shard."
                if corrupt
                else "Install safetensors in the preflight environment and retry."
            ),
            evidence={"scan_errors": model.scan_errors},
        )
    else:
        add(
            "index_and_headers",
            Status.PASS,
            "safetensors shard metadata is internally consistent",
            evidence={
                "indexed_tensor_count": model.index.get("tensor_count"),
                "scanned_tensor_count": len(model.tensor_manifest),
            },
        )

    family = model.quantization.get("family")
    invalid_embedded = any(
        isinstance(issue, dict)
        and issue.get("field") == "quantization_config"
        for issue in model.quantization.get(
            "source_comparison_unknowns",
            [],
        )
    )
    format_check = (
        _format_contract_check(model, family=family)
        if family in {"gptq", "awq"}
        else None
    )
    source_check = (
        {
            "status": Status.FAIL.value,
            "reason": "embedded quantization_config is not a JSON object",
            "metadata_sources": model.quantization.get(
                "metadata_sources",
                [],
            ),
            "source_comparison_unknowns": model.quantization.get(
                "source_comparison_unknowns",
                [],
            ),
        }
        if invalid_embedded
        else _quantization_source_contract_check(
            model,
            format_check=format_check,
        )
        if format_check is not None
        else {
            "status": Status.UNKNOWN.value,
            "reason": "quantization family is not identifiable",
            "metadata_sources": model.quantization.get(
                "metadata_sources",
                [],
            ),
            "selected_source": model.quantization.get("selected_source"),
        }
    )
    source_status = Status(source_check["status"])
    if source_status is Status.FAIL:
        add(
            "quantization_sources",
            Status.FAIL,
            str(source_check["reason"]),
            suggestion=(
                "Keep an embedded quantization_config, or exactly one "
                "loader-recognized fallback sidecar for the declared family."
            ),
            evidence=source_check,
        )
    elif source_status is Status.UNKNOWN:
        add(
            "quantization_sources",
            Status.UNKNOWN,
            str(source_check["reason"]),
            suggestion=(
                "Use one source and exact canonical configuration fields."
            ),
            evidence=source_check,
        )
    else:
        add(
            "quantization_sources",
            Status.PASS,
            str(source_check["reason"]),
            evidence=source_check,
        )

    if format_check is not None:
        format_status = Status(format_check["status"])
        add(
            "quantization_fields",
            format_status,
            (
                "quantization configuration matches the reviewed format contract"
                if format_status is Status.PASS
                else str(format_check["reason"])
            ),
            suggestion=(
                "Restore quantization_config from the exact checkpoint export "
                "or propose a sourced contract for the unreviewed format."
                if format_status is not Status.PASS
                else ""
            ),
            evidence=format_check,
        )
    else:
        add(
            "quantization_fields",
            Status.UNKNOWN,
            "GPTQ/AWQ quantization metadata is not identifiable",
            suggestion=(
                "Provide a checkpoint whose quantization_config declares GPTQ or AWQ."
            ),
        )

    statuses = [Status(item["status"]) for item in subchecks]
    status = (
        Status.FAIL
        if Status.FAIL in statuses
        else Status.UNKNOWN
        if Status.UNKNOWN in statuses
        else Status.PASS
    )
    decisive = next(
        item
        for preferred_name in (
            "index_and_headers",
            "config",
            "quantization_sources",
            "quantization_fields",
            "weight_files",
        )
        for item in subchecks
        if item["name"] == preferred_name and item["status"] == status.value
    )
    suggestions = list(
        dict.fromkeys(
            str(item["suggestion"])
            for item in subchecks
            if item["status"] == status.value and item["suggestion"]
        )
    )
    return _finding(
        "MXPF-WEIGHT-003",
        status,
        Stage.MODEL,
        (
            "checkpoint configuration, shards, and quantization metadata "
            "are internally consistent"
            if status is Status.PASS
            else str(decisive["summary"])
        ),
        suggestion=" ".join(suggestions),
        evidence={"subchecks": subchecks},
    )


_QUANT_TENSOR_SUFFIXES = {
    "qweight": ("qweight",),
    "qzeros": ("qzeros",),
    "scales": ("scales",),
    "g_idx": ("g_idx",),
}
_UNREVIEWED_QUANT_TENSOR_ALIASES = (
    "weight_packed",
    "packed_weight",
    "qzero",
    "zeros",
    "scale",
    "weight_scale",
    "gidx",
)
def _quant_tensor_groups(
    model: ModelInspection,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], list[str]]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    ungrouped: list[str] = []
    for record in model.tensor_manifest:
        name = str(record.get("name", ""))
        matched = False
        for kind, suffixes in _QUANT_TENSOR_SUFFIXES.items():
            for suffix in suffixes:
                marker = f".{suffix}"
                if name.endswith(marker):
                    base = name[: -len(marker)]
                    groups.setdefault(base, {}).setdefault(kind, []).append(record)
                    matched = True
                    break
            if matched:
                break
        canonical_elsewhere = any(
            name.endswith(f".{suffix}") or f".{suffix}." in name
            for suffixes in _QUANT_TENSOR_SUFFIXES.values()
            for suffix in suffixes
        )
        lowered = name.lower()
        case_variant = any(
            (
                lowered.endswith(f".{suffix}")
                and not name.endswith(f".{suffix}")
            )
            or (
                f".{suffix}." in lowered
                and f".{suffix}." not in name
            )
            for suffixes in _QUANT_TENSOR_SUFFIXES.values()
            for suffix in suffixes
        )
        alias_present = any(
            lowered.endswith(f".{suffix}") or f".{suffix}." in lowered
            for suffix in _UNREVIEWED_QUANT_TENSOR_ALIASES
        )
        if not matched and (
            canonical_elsewhere or case_variant or alias_present
        ):
            ungrouped.append(name)
    return groups, ungrouped


def _layout_coverage_check(
    model: ModelInspection,
    *,
    family: str,
    groups: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "family": family,
        "architecture": model.architecture,
        "model_type": model.config.get("model_type"),
        "observed_tensor_group_count": len(groups),
    }

    def unknown(reason: str, **extra: Any) -> dict[str, Any]:
        return {
            **evidence,
            "status": Status.UNKNOWN.value,
            "reason": reason,
            **extra,
        }

    try:
        selection = select_layout_contract(
            family=family,
            architecture=model.architecture,
            model_type=model.config.get("model_type"),
        )
    except RulesetContractError as exc:
        return unknown(
            "the packaged checkpoint layout ruleset could not be trusted",
            ruleset_error=f"{type(exc).__name__}: {exc}",
        )
    contract = selection.contract
    if contract is None:
        return unknown(
            "no reviewed checkpoint layout contract matches this model"
        )
    architecture = contract["architecture"]
    layer_count_field = architecture["layer_count_field"]
    max_layer_count = architecture["max_layer_count"]
    layer_count = model.config.get(layer_count_field)
    evidence.update(
        {
            "contract_id": contract["contract_id"],
            "ruleset_id": selection.ruleset.ruleset_id,
            "ruleset_version": selection.ruleset.version,
            "ruleset_sha256": selection.ruleset.sha256,
            "contract_sources": selection.sources,
            "layer_count_field": layer_count_field,
            "layer_count": layer_count,
            "max_layer_count": max_layer_count,
            "required_group_templates": contract["required_group_templates"],
            "format_constraints": contract["format_constraints"][family],
        }
    )
    if (
        not isinstance(layer_count, int)
        or isinstance(layer_count, bool)
        or layer_count < 1
    ):
        return unknown(
            f"{layer_count_field} is required to prove tensor-group coverage"
        )
    if layer_count > max_layer_count:
        return unknown(
            f"{layer_count_field} exceeds the bounded static-lint safety limit"
        )

    expected = {
        template.format(layer=layer)
        for layer in range(layer_count)
        for template in contract["required_group_templates"]
    }
    observed = set(groups)
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    coverage = {
        "expected_tensor_group_count": len(expected),
        "observed_expected_tensor_group_count": len(expected & observed),
        "missing_tensor_groups": missing[:20],
        "unexpected_tensor_groups": unexpected[:20],
    }
    if missing:
        return unknown(
            "checkpoint tensor-group coverage is incomplete",
            **coverage,
        )
    if unexpected:
        return unknown(
            "checkpoint contains quantized tensor groups outside the reviewed layout",
            **coverage,
        )
    return {
        **evidence,
        **coverage,
        "status": Status.PASS.value,
        "reason": "all required Qwen2 dense projection groups are present",
    }


def _positive_shape(record: dict[str, Any]) -> list[int] | None:
    shape = record.get("shape")
    if (
        not isinstance(shape, list)
        or not shape
        or not all(isinstance(dim, int) and dim > 0 for dim in shape)
    ):
        return None
    return shape


def _packing_factor(record: dict[str, Any], bits: int) -> int | None:
    if str(record.get("dtype", "")).upper() != "I32":
        return None
    if bits <= 0 or 32 % bits:
        return None
    return 32 // bits


def _configured_projection_dimensions(
    base: str,
    config: dict[str, Any],
) -> tuple[int, int] | None:
    def positive_int(name: str) -> int | None:
        value = config.get(name)
        return (
            value
            if isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
            else None
        )

    hidden = positive_int("hidden_size")
    intermediate = positive_int("intermediate_size")
    attention_heads = positive_int("num_attention_heads")
    key_value_heads = positive_int("num_key_value_heads")
    head_dim = positive_int("head_dim")
    if (
        head_dim is None
        and hidden is not None
        and attention_heads
        and hidden % attention_heads == 0
    ):
        head_dim = hidden // attention_heads

    lowered = base.lower()
    attention_width = (
        attention_heads * head_dim if attention_heads and head_dim else None
    )
    key_value_width = (
        key_value_heads * head_dim if key_value_heads and head_dim else None
    )
    if lowered.endswith(".q_proj") and hidden and attention_width:
        return hidden, attention_width
    if lowered.endswith((".k_proj", ".v_proj")) and hidden and key_value_width:
        return hidden, key_value_width
    if lowered.endswith(".o_proj") and attention_width and hidden:
        return attention_width, hidden
    if lowered.endswith((".gate_proj", ".up_proj")) and hidden and intermediate:
        return hidden, intermediate
    if lowered.endswith(".down_proj") and intermediate and hidden:
        return intermediate, hidden
    return None


def _target_tp_partition_check(
    model: ModelInspection,
    *,
    family: str,
    bits: int,
    group_size: int,
    validated_groups: list[dict[str, Any]],
    tensor_parallel_size: int,
    vllm_version: str | None,
) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "target_vllm_version": vllm_version,
        "tensor_parallel_size": tensor_parallel_size,
        "architecture": model.architecture,
        "model_type": model.config.get("model_type"),
    }

    def unknown(reason: str, **extra: Any) -> dict[str, Any]:
        return {
            **evidence,
            "status": Status.UNKNOWN.value,
            "reason": reason,
            **extra,
        }

    if (
        not isinstance(tensor_parallel_size, int)
        or isinstance(tensor_parallel_size, bool)
        or tensor_parallel_size < 1
    ):
        return unknown("target tensor_parallel_size is not a positive integer")
    if tensor_parallel_size == 1:
        return {
            **evidence,
            "status": "NOT_APPLICABLE",
            "reason": (
                "TP1 uses the full input size; base shape checks already proved "
                "full-input group divisibility for every required projection"
            ),
        }
    try:
        selection = select_tp_contract(
            target_vllm_version=vllm_version,
            family=family,
        )
    except RulesetContractError as exc:
        return unknown(
            "the packaged target-TP ruleset could not be trusted",
            ruleset_error=f"{type(exc).__name__}: {exc}",
        )
    evidence.update(
        {
            "ruleset_id": selection.ruleset.ruleset_id,
            "ruleset_version": selection.ruleset.version,
            "ruleset_sha256": selection.ruleset.sha256,
            "normalized_target_vllm_version": selection.normalized_version,
            "supported_target_vllm_versions": selection.supported_versions,
        }
    )
    contract = selection.contract
    if contract is None:
        return unknown(
            "no reviewed TP contract matches the target vLLM version and quantization family"
        )
    architecture_contract = contract["architecture"]
    evidence.update(
        {
            "contract_id": contract["contract_id"],
            "input_contract_expression": contract["constraint"][
                "input_expression"
            ],
            "output_contract_expression": contract["constraint"][
                "output_expression"
            ],
            "contract_sources": selection.sources,
            "row_parallel_group_templates": contract["row_parallel"][
                "group_templates"
            ],
            "column_parallel_group_templates": contract["column_parallel"][
                "group_templates"
            ],
            "topology_contract": contract["topology"],
        }
    )
    if model.architecture not in architecture_contract["architectures"] or (
        model.config.get("model_type") not in architecture_contract["model_types"]
    ):
        return unknown(
            "the reviewed TP contract does not cover this architecture metadata",
            supported_architectures=architecture_contract["architectures"],
            supported_model_types=architecture_contract["model_types"],
        )
    layer_count_field = architecture_contract["layer_count_field"]
    max_layer_count = architecture_contract["max_layer_count"]
    layer_count = model.config.get(layer_count_field)
    if (
        not isinstance(layer_count, int)
        or isinstance(layer_count, bool)
        or layer_count < 1
    ):
        return unknown(
            f"{layer_count_field} is required to prove TP layer coverage"
        )
    if layer_count > max_layer_count:
        return unknown(
            f"{layer_count_field} exceeds the bounded static-lint safety limit",
            max_layer_count=max_layer_count,
        )
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
        return unknown(
            "a positive group_size is required by the selected partition contract"
        )
    attention_heads = model.config.get("num_attention_heads")
    if (
        not isinstance(attention_heads, int)
        or isinstance(attention_heads, bool)
        or attention_heads <= 0
    ):
        return unknown(
            "num_attention_heads is required to prove Qwen TP topology"
        )
    if attention_heads % tensor_parallel_size:
        return {
            **evidence,
            "status": Status.FAIL.value,
            "reason": (
                "num_attention_heads is not divisible by target "
                "tensor_parallel_size"
            ),
            "checked_tp_groups": [],
            "violations": [
                {
                    "field": "num_attention_heads",
                    "value": attention_heads,
                    "tensor_parallel_size": tensor_parallel_size,
                    "remainder": attention_heads
                    % tensor_parallel_size,
                }
            ],
        }

    column_output_kinds = {
        template: rule["kind"]
        for rule in contract["column_parallel"]["output_partition_rules"]
        for template in rule["group_templates"]
    }
    expected_specs = {
        template.format(layer=layer): {
            "parallelism": parallelism,
            "output_partition": (
                "full"
                if parallelism == "row"
                else column_output_kinds[template]
            ),
        }
        for layer in range(layer_count)
        for parallelism, templates in (
            ("row", contract["row_parallel"]["group_templates"]),
            ("column", contract["column_parallel"]["group_templates"]),
        )
        for template in templates
    }
    expected = set(expected_specs)
    observed = {
        str(item["tensor_group"]): item
        for item in validated_groups
        if str(item["tensor_group"]) in expected
    }
    missing = sorted(expected - observed.keys())
    if missing:
        return unknown(
            "TP tensor coverage is incomplete",
            expected_tp_group_count=len(expected),
            observed_tp_group_count=len(observed),
            missing_tp_groups=missing[:20],
        )
    unverified_dimensions = sorted(
        base
        for base in expected
        if observed[base].get("configured_dimensions_verified") is not True
    )
    if unverified_dimensions:
        return unknown(
            "TP dimensions cannot be verified against config",
            unverified_config_tp_groups=unverified_dimensions[:20],
        )

    checks: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    pack_factor = (
        contract["constraint"]["packed_storage_bits"] // bits
        if (
            isinstance(bits, int)
            and not isinstance(bits, bool)
            and bits > 0
            and contract["constraint"]["packed_storage_bits"] % bits == 0
        )
        else None
    )
    if pack_factor is None:
        return unknown(
            "the selected bit width has no exact packed-storage factor",
            bits=bits,
            packed_storage_bits=contract["constraint"][
                "packed_storage_bits"
            ],
        )
    for base in sorted(expected):
        input_features = observed[base].get("input_features")
        output_features = observed[base].get("output_features")
        spec = expected_specs[base]
        parallelism = spec["parallelism"]
        if (
            not isinstance(input_features, int)
            or isinstance(input_features, bool)
            or input_features <= 0
            or not isinstance(output_features, int)
            or isinstance(output_features, bool)
            or output_features <= 0
        ):
            return unknown(
                "one or more TP dimensions are not positive integers",
                tensor_group=base,
                input_features=input_features,
                output_features=output_features,
            )
        partition_divisor = tensor_parallel_size if parallelism == "row" else 1
        if input_features % partition_divisor:
            violations.append(
                {
                    "tensor_group": base,
                    "parallelism": parallelism,
                    "input_features": input_features,
                    "partition_divisor": partition_divisor,
                    "reason": "input features are not divisible by the partition divisor",
                }
            )
            continue
        input_partition = input_features // partition_divisor
        input_remainder = input_partition % group_size
        output_partition_kind = spec["output_partition"]
        output_partition: int | None = None
        output_partition_error: str | None = None
        if output_partition_kind == "full":
            output_partition = output_features
        elif output_partition_kind == "tensor_parallel_size":
            if output_features % tensor_parallel_size:
                output_partition_error = (
                    "output features are not divisible by target TP"
                )
            else:
                output_partition = output_features // tensor_parallel_size
        elif output_partition_kind == "qwen_kv_heads":
            kv_heads = model.config.get("num_key_value_heads")
            head_dim = model.config.get("head_dim")
            if (
                head_dim is None
                and isinstance(attention_heads, int)
                and attention_heads > 0
            ):
                hidden_size = model.config.get("hidden_size")
                if (
                    isinstance(hidden_size, int)
                    and not isinstance(hidden_size, bool)
                    and hidden_size > 0
                    and hidden_size % attention_heads == 0
                ):
                    head_dim = hidden_size // attention_heads
            if (
                not isinstance(kv_heads, int)
                or isinstance(kv_heads, bool)
                or kv_heads <= 0
                or not isinstance(head_dim, int)
                or isinstance(head_dim, bool)
                or head_dim <= 0
                or output_features != kv_heads * head_dim
            ):
                return unknown(
                    "Qwen KV output partition cannot be proven from config",
                    tensor_group=base,
                    output_features=output_features,
                    num_key_value_heads=kv_heads,
                    head_dim=head_dim,
                )
            if kv_heads >= tensor_parallel_size:
                if kv_heads % tensor_parallel_size:
                    output_partition_error = (
                        "KV heads are not divisible by target TP"
                    )
                else:
                    output_partition = (
                        kv_heads // tensor_parallel_size
                    ) * head_dim
            elif tensor_parallel_size % kv_heads:
                output_partition_error = (
                    "target TP is not divisible by replicated KV heads"
                )
            else:
                output_partition = head_dim
        else:
            return unknown(
                "the selected output partition rule is unsupported",
                output_partition_kind=output_partition_kind,
            )
        output_remainder = (
            output_partition % pack_factor
            if output_partition is not None
            else None
        )
        check = {
            "tensor_group": base,
            "parallelism": parallelism,
            "input_features": input_features,
            "output_features": output_features,
            "partition_divisor": partition_divisor,
            "input_size_per_partition": input_partition,
            "output_partition_kind": output_partition_kind,
            "output_size_per_partition": output_partition,
            "group_size": group_size,
            "pack_factor": pack_factor,
            "input_group_remainder": input_remainder,
            "output_pack_remainder": output_remainder,
        }
        checks.append(check)
        if output_partition_error or input_remainder or output_remainder:
            violations.append(
                {
                    **check,
                    "reason": output_partition_error
                    or (
                        "input partition is not divisible by group_size"
                        if input_remainder
                        else "output partition is not divisible by pack factor"
                    ),
                }
            )

    if violations:
        return {
            **evidence,
            "status": Status.FAIL.value,
            "reason": (
                "target TP produces an invalid input partition or a partition "
                "not divisible by group_size"
            ),
            "checked_tp_groups": checks,
            "violations": violations,
        }
    return {
        **evidence,
        "status": Status.PASS.value,
        "reason": "all verified Qwen linear input partitions satisfy the contract",
        "checked_tp_groups": checks,
        "violations": [],
    }


def _shape_consistency_finding(
    model: ModelInspection,
    *,
    family: str,
    groups: dict[str, dict[str, list[dict[str, Any]]]],
    ungrouped: list[str],
    required: set[str],
    layout_coverage: dict[str, Any],
    format_check: dict[str, Any],
    tensor_parallel_size: int,
    vllm_version: str | None,
) -> Finding:
    bits = model.quantization.get("bits")
    group_size = model.quantization.get("group_size")
    if (
        not isinstance(bits, int)
        or isinstance(bits, bool)
        or bits <= 0
        or not isinstance(group_size, int)
        or isinstance(group_size, bool)
        or group_size <= 0
    ):
        return _finding(
            "MXPF-WEIGHT-002",
            Status.UNKNOWN,
            Stage.MODEL,
            "packed tensor dimensions cannot be checked without valid bits and group_size",
            evidence={"bits": bits, "group_size": group_size},
        )

    constraint = format_check.get("constraint")
    if not isinstance(constraint, dict):
        return _finding(
            "MXPF-WEIGHT-002",
            Status.UNKNOWN,
            Stage.MODEL,
            "packed tensor shape checks lack a trusted format contract",
            details=str(format_check.get("reason", "")),
            evidence={"format_contract": format_check},
        )
    if format_check.get("status") != Status.PASS.value:
        return _finding(
            "MXPF-WEIGHT-002",
            Status.UNKNOWN,
            Stage.MODEL,
            "packed tensor shapes lack a complete reviewed format contract",
            details=str(format_check.get("reason", "")),
            evidence={"format_contract": format_check},
        )

    contradictions: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    validated = 0
    validated_groups: list[dict[str, Any]] = []
    for base, tensors in sorted(groups.items()):
        if not {"qweight", "scales"}.issubset(tensors):
            continue
        if not required.issubset(tensors):
            continue
        if any(len(records) != 1 for records in tensors.values()):
            contradictions.append(
                {
                    "tensor_group": base,
                    "reason": "duplicate quantization tensors for one logical layer",
                }
            )
            continue

        qweight = tensors["qweight"][0]
        scales = tensors["scales"][0]
        qzeros = tensors.get("qzeros", [None])[0]
        g_idx = tensors.get("g_idx", [None])[0]
        qweight_shape = _positive_shape(qweight)
        scales_shape = _positive_shape(scales)
        qzeros_shape = _positive_shape(qzeros) if qzeros is not None else None
        shapes = [qweight_shape, scales_shape]
        if qzeros is not None:
            shapes.append(qzeros_shape)
        if any(shape is None or len(shape) != 2 for shape in shapes):
            unsupported.append(
                {
                    "tensor_group": base,
                    "reason": "only positive-rank-2 dense tensor groups are covered",
                    "qweight_shape": qweight.get("shape"),
                    "scales_shape": scales.get("shape"),
                    "qzeros_shape": qzeros.get("shape") if qzeros else None,
                }
            )
            continue

        assert qweight_shape is not None
        assert scales_shape is not None
        qweight_pack = _packing_factor(qweight, bits)
        if qweight_pack is None:
            unsupported.append(
                {
                    "tensor_group": base,
                    "reason": "qweight dtype is outside the reviewed I32 packing contract",
                    "dtype": qweight.get("dtype"),
                    "bits": bits,
                }
            )
            continue
        scale_dtype = str(scales.get("dtype", "")).upper()
        if scale_dtype not in constraint["allowed_scale_dtypes"]:
            unsupported.append(
                {
                    "tensor_group": base,
                    "reason": "scales dtype is outside the reviewed float contract",
                    "dtype": scales.get("dtype"),
                    "allowed_scale_dtypes": constraint["allowed_scale_dtypes"],
                }
            )
            continue

        if family == "gptq":
            input_features = qweight_shape[0] * qweight_pack
            output_features = qweight_shape[1]
        else:
            input_features = qweight_shape[0]
            output_features = qweight_shape[1] * qweight_pack
        group_errors: list[str] = []
        if g_idx is not None:
            g_idx_shape = _positive_shape(g_idx)
            if family != "gptq":
                unsupported.append(
                    {
                        "tensor_group": base,
                        "reason": "AWQ g_idx tensors are outside the reviewed layout",
                        "g_idx_shape": g_idx.get("shape"),
                        "g_idx_dtype": g_idx.get("dtype"),
                    }
                )
                continue
            if (
                str(g_idx.get("dtype", "")).upper() != "I32"
                or g_idx_shape != [input_features]
            ):
                group_errors.append(
                    "g_idx must be I32 with shape "
                    f"[{input_features}], got dtype={g_idx.get('dtype')} "
                    f"shape={g_idx.get('shape')}"
                )
        if input_features % group_size:
            group_errors.append(
                f"input_features={input_features} is not divisible by "
                f"group_size={group_size}"
            )
        group_count = input_features // group_size
        expected_scales = [group_count, output_features]
        if scales_shape != expected_scales:
            group_errors.append(
                f"scales={scales_shape}, expected {expected_scales}"
            )

        if qzeros is not None:
            assert qzeros_shape is not None
            qzero_pack = _packing_factor(qzeros, bits)
            if qzero_pack is None:
                unsupported.append(
                    {
                        "tensor_group": base,
                        "reason": "qzeros dtype is outside the reviewed I32 packing contract",
                        "dtype": qzeros.get("dtype"),
                        "bits": bits,
                    }
                )
                continue
            if output_features % qzero_pack:
                group_errors.append(
                    f"output_features={output_features} is not divisible by "
                    f"qzeros pack factor {qzero_pack}"
                )
            else:
                expected_qzeros = [group_count, output_features // qzero_pack]
                if qzeros_shape != expected_qzeros:
                    group_errors.append(
                        f"qzeros={qzeros_shape}, expected {expected_qzeros}"
                    )

        configured = _configured_projection_dimensions(base, model.config)
        if configured and configured != (input_features, output_features):
            group_errors.append(
                "packed dimensions "
                f"{[input_features, output_features]} disagree with config "
                f"{list(configured)}"
            )
        if group_errors:
            contradictions.append(
                {
                    "tensor_group": base,
                    "reason": "; ".join(group_errors),
                    "qweight_shape": qweight_shape,
                    "scales_shape": scales_shape,
                    "qzeros_shape": qzeros_shape,
                    "g_idx_shape": (
                        g_idx.get("shape") if g_idx is not None else None
                    ),
                    "g_idx_dtype": (
                        g_idx.get("dtype") if g_idx is not None else None
                    ),
                }
            )
        else:
            if (
                layout_coverage["status"] == Status.PASS.value
                and configured is None
            ):
                unsupported.append(
                    {
                        "tensor_group": base,
                        "reason": (
                            "configured projection dimensions are unavailable "
                            "for a required layout group"
                        ),
                    }
                )
                continue
            validated += 1
            validated_groups.append(
                {
                    "tensor_group": base,
                    "input_features": input_features,
                    "output_features": output_features,
                    "configured_dimensions": (
                        list(configured) if configured is not None else None
                    ),
                    "configured_dimensions_verified": configured is not None,
                }
            )

    evidence = {
        "format_invariant": (
            "auto-gptq-dense" if family == "gptq" else "awq-gemm-dense"
        ),
        "bits": bits,
        "group_size": group_size,
        "tensor_group_count": len(groups),
        "validated_tensor_group_count": validated,
        "layout_coverage": layout_coverage,
        "format_contract": format_check,
    }
    if contradictions:
        evidence["contradiction_sample"] = contradictions[:20]
        return _finding(
            "MXPF-WEIGHT-002",
            Status.FAIL,
            Stage.MODEL,
            f"{family.upper()} packed tensor dimensions contradict the declared format",
            suggestion=(
                "Restore config and safetensors shards from the same quantized export; "
                "do not guess or manually reshape packed tensors."
            ),
            evidence=evidence,
        )
    if unsupported or ungrouped or validated != len(groups):
        evidence["unsupported_sample"] = unsupported[:20]
        evidence["ungrouped_tensor_sample"] = ungrouped[:20]
        return _finding(
            "MXPF-WEIGHT-002",
            Status.UNKNOWN,
            Stage.MODEL,
            "not every packed tensor group matched a covered shape invariant",
            details="Architecture-specific, fused, or non-GEMM layouts require a reviewed invariant.",
            evidence=evidence,
        )
    target_tp = _target_tp_partition_check(
        model,
        family=family,
        bits=bits,
        group_size=group_size,
        validated_groups=validated_groups,
        tensor_parallel_size=tensor_parallel_size,
        vllm_version=vllm_version,
    )
    evidence["target_tp_partition"] = target_tp
    if target_tp["status"] == Status.FAIL.value:
        return _finding(
            "MXPF-WEIGHT-002",
            Status.FAIL,
            Stage.MODEL,
            (
                "target tensor parallelism violates the reviewed "
                f"{family.upper()} group partition contract"
            ),
            suggestion=(
                "Reduce tensor_parallel_size or use a checkpoint whose Qwen "
                "linear input partitions are divisible by group_size."
            ),
            evidence=evidence,
            source=str(target_tp.get("contract_id", "")),
        )
    if layout_coverage["status"] == Status.UNKNOWN.value:
        return _finding(
            "MXPF-WEIGHT-002",
            Status.UNKNOWN,
            Stage.MODEL,
            "packed tensor shapes are consistent but full model coverage is unproven",
            details=str(layout_coverage["reason"]),
            evidence=evidence,
            source=str(layout_coverage.get("contract_id", "")),
        )
    if target_tp["status"] == Status.UNKNOWN.value:
        return _finding(
            "MXPF-WEIGHT-002",
            Status.UNKNOWN,
            Stage.MODEL,
            "packed tensor shapes are consistent but target TP partition safety is unproven",
            details=(
                "A hard TP conclusion requires the verified vLLM version, exact Qwen "
                "parallel-linear naming, and complete config/tensor coverage."
            ),
            evidence=evidence,
            source=str(target_tp.get("contract_id", "")),
        )
    return _finding(
        "MXPF-WEIGHT-002",
        Status.PASS,
        Stage.MODEL,
        f"{family.upper()} packed tensor shape consistency checks passed",
        evidence=evidence,
    )


def _tensor_layout_findings(
    model: ModelInspection,
    *,
    tensor_parallel_size: int,
    vllm_version: str | None,
) -> list[Finding]:
    family = model.quantization.get("family")
    counts = model.tensor_summary.get("quant_tensor_counts", {})
    if family not in {"gptq", "awq"}:
        return [
            _finding(
                "MXPF-WEIGHT-001",
                Status.UNKNOWN,
                Stage.MODEL,
                "tensor naming rule requires a recognized GPTQ/AWQ family",
            ),
            _finding(
                "MXPF-WEIGHT-002",
                Status.UNKNOWN,
                Stage.MODEL,
                "packed tensor shape rule requires a recognized GPTQ/AWQ family",
            ),
        ]
    if model.scan_errors or not model.tensor_manifest:
        return [
            _finding(
                "MXPF-WEIGHT-001",
                Status.UNKNOWN,
                Stage.MODEL,
                "tensor names were not available for verification",
                evidence={"scan_errors": model.scan_errors},
            ),
            _finding(
                "MXPF-WEIGHT-002",
                Status.UNKNOWN,
                Stage.MODEL,
                "packed tensor shapes were not available for verification",
                evidence={"scan_errors": model.scan_errors},
            ),
        ]
    groups, ungrouped = _quant_tensor_groups(model)
    format_check = _format_contract_check(model, family=family)
    constraint = format_check.get("constraint")
    required = (
        set(constraint["required_tensor_kinds"])
        if isinstance(constraint, dict)
        else {"qweight", "scales"}
    )
    layout_coverage = _layout_coverage_check(
        model,
        family=family,
        groups=groups,
    )
    missing = sorted(name for name in required if not counts.get(name))
    missing_by_group = {
        base: sorted(required - tensors.keys())
        for base, tensors in groups.items()
        if (required - tensors.keys())
    }
    if missing and ungrouped:
        name_finding = _finding(
            "MXPF-WEIGHT-001",
            Status.UNKNOWN,
            Stage.MODEL,
            f"{family.upper()} tensors use names outside the reviewed exact suffix contract",
            evidence={
                "quant_tensor_counts": counts,
                "missing_canonical_tensor_kinds": missing,
                "unreviewed_tensor_name_sample": ungrouped[:20],
                "layout_coverage": layout_coverage,
            },
        )
    elif missing:
        name_finding = _finding(
            "MXPF-WEIGHT-001",
            Status.FAIL,
            Stage.MODEL,
            f"declared {family.upper()} layout is missing {', '.join(missing)} tensors",
            suggestion="Verify that config.json and the weight shards come from the same export.",
            evidence={"quant_tensor_counts": counts},
        )
    elif missing_by_group:
        name_finding = _finding(
            "MXPF-WEIGHT-001",
            Status.FAIL,
            Stage.MODEL,
            f"declared {family.upper()} layout has incomplete per-layer tensor sets",
            suggestion="Restore all quantization tensors from the same model revision.",
            evidence={
                "quant_tensor_counts": counts,
                "missing_by_tensor_group": dict(
                    list(sorted(missing_by_group.items()))[:20]
                ),
            },
        )
    elif ungrouped or not groups:
        name_finding = _finding(
            "MXPF-WEIGHT-001",
            Status.UNKNOWN,
            Stage.MODEL,
            f"{family.upper()} tensors use an unverified grouping convention",
            evidence={
                "quant_tensor_counts": counts,
                "ungrouped_tensor_sample": ungrouped[:20],
                "layout_coverage": layout_coverage,
            },
        )
    elif layout_coverage["status"] == Status.UNKNOWN.value:
        name_finding = _finding(
            "MXPF-WEIGHT-001",
            Status.UNKNOWN,
            Stage.MODEL,
            "tensor sets are internally grouped but full model coverage is unproven",
            details=str(layout_coverage["reason"]),
            evidence={
                "quant_tensor_counts": counts,
                "layout_coverage": layout_coverage,
            },
        )
    else:
        name_finding = _finding(
            "MXPF-WEIGHT-001",
            Status.PASS,
            Stage.MODEL,
            f"{family.upper()} tensor name and set checks passed",
            evidence={
                "quant_tensor_counts": counts,
                "layout_coverage": layout_coverage,
            },
        )

    shape_finding = _shape_consistency_finding(
        model,
        family=family,
        groups=groups,
        ungrouped=ungrouped,
        required=required,
        layout_coverage=layout_coverage,
        format_check=format_check,
        tensor_parallel_size=tensor_parallel_size,
        vllm_version=vllm_version,
    )
    return [name_finding, shape_finding]


def _normalized(value: Any) -> Any:
    return value.lower().replace("-", "_") if isinstance(value, str) else value


def _zero_point_mode(quantization: dict[str, Any]) -> str | None:
    symmetric = quantization.get("symmetric")
    zero_point = quantization.get("zero_point")
    if symmetric is True:
        return "symmetric"
    if symmetric is False or zero_point is True:
        return "asymmetric"
    if zero_point is False:
        return "symmetric"
    return None


def _constraint(
    *,
    profile: CapabilityProfile,
    section: dict[str, Any] | None,
    field_names: tuple[str, ...],
    actual: Any,
    rule_id: str,
    label: str,
) -> Finding:
    supported: Any = None
    if section is not None:
        for name in field_names:
            if name in section:
                supported = section[name]
                break
    source = profile.profile_id
    if actual is None:
        return _finding(
            rule_id,
            Status.UNKNOWN,
            Stage.CAPABILITY,
            f"model does not declare {label}",
            suggestion=f"Add or recover {label} in quantization_config.",
            source=source,
        )
    if supported is None:
        return _finding(
            rule_id,
            Status.UNKNOWN,
            Stage.CAPABILITY,
            f"capability profile does not state supported {label}",
            evidence={"actual": actual, "supported": None},
            source=source,
        )
    values = supported if isinstance(supported, list) else [supported]
    matches = _normalized(actual) in {_normalized(item) for item in values}
    coverage_by_field = (
        section.get("_coverage_by_field", {}) if isinstance(section, dict) else {}
    )
    coverage = "unknown"
    if isinstance(coverage_by_field, dict):
        for name in field_names:
            if name in coverage_by_field:
                coverage = str(coverage_by_field[name])
                break
    if coverage == "unknown" and isinstance(section, dict):
        coverage = str(section.get("_coverage", "unknown"))
    if matches:
        return _finding(
            rule_id,
            Status.PASS if profile.is_authoritative else Status.UNKNOWN,
            Stage.CAPABILITY,
            (
                f"{label} matches the capability profile"
                if profile.is_authoritative
                else f"{label} matches non-authoritative capability data"
            ),
            details=(
                ""
                if profile.is_authoritative
                else "Provisional/observed capability data cannot establish support."
            ),
            evidence={
                "actual": actual,
                "supported": supported,
                "coverage": coverage,
            },
            source=source,
        )
    if profile.is_authoritative and coverage == "exhaustive":
        return _finding(
            rule_id,
            Status.FAIL,
            Stage.CAPABILITY,
            f"{label} is not supported by the target capability profile",
            suggestion="Choose a supported checkpoint or request an updated kernel capability.",
            evidence={
                "actual": actual,
                "supported": supported,
                "coverage": coverage,
            },
            source=source,
        )
    return _finding(
        rule_id,
        Status.UNKNOWN,
        Stage.CAPABILITY,
        f"{label} is not proven unsupported by the capability data",
        details=(
            "A negative decision requires official/verified authority and exhaustive coverage."
        ),
        evidence={"actual": actual, "supported": supported, "coverage": coverage},
        source=source,
    )


def capability_findings(
    model: ModelInspection, profile: CapabilityProfile
) -> list[Finding]:
    findings: list[Finding] = []
    authority = profile.authority_assessment
    if profile.is_missing:
        findings.append(
            _finding(
                "MXPF-CAPABILITY-AUTHORITY",
                Status.UNKNOWN,
                Stage.CAPABILITY,
                "no MetaX capability manifest was provided",
                suggestion="Obtain a machine-readable manifest from the kernel/mcoplib owner.",
            )
        )
    elif profile.is_authoritative:
        findings.append(
            _finding(
                "MXPF-CAPABILITY-AUTHORITY",
                Status.PASS,
                Stage.CAPABILITY,
                f"using authoritative capability profile {profile.profile_id}",
                evidence={
                    "fingerprint": profile.fingerprint,
                    "authority_assessment": authority,
                },
                source=profile.profile_id,
            )
        )
    else:
        findings.append(
            _finding(
                "MXPF-CAPABILITY-AUTHORITY",
                Status.UNKNOWN,
                Stage.CAPABILITY,
                (
                    f"capability profile {profile.profile_id} does not have "
                    "effective authority"
                ),
                details="; ".join(str(item) for item in authority["reasons"]),
                suggestion=(
                    "Add auditable issuer/source provenance and a current lifecycle, "
                    "or obtain a current manifest from the MetaX kernel/mcoplib owner."
                ),
                evidence={
                    "fingerprint": profile.fingerprint,
                    "authority_assessment": authority,
                },
                source=profile.profile_id,
            )
        )

    family = model.quantization.get("family")
    profile_facts = {
        "model_architectures": model.architecture,
        "bits": model.quantization.get("bits"),
        "group_sizes": model.quantization.get("group_size"),
        "packing_layouts": model.quantization.get("packing"),
        "scale_dtypes": model.quantization.get("scale_dtype"),
        "compute_dtypes": model.quantization.get("compute_dtype"),
        "zero_point_modes": _zero_point_mode(model.quantization),
        "desc_act": model.quantization.get("desc_act"),
    }
    section = (
        profile.quantization(str(family), facts=profile_facts)
        if family
        else None
    )
    if family is None:
        findings.append(
            _finding(
                "MXPF-MODEL-001",
                Status.UNKNOWN,
                Stage.CAPABILITY,
                "quantization family cannot be matched to MetaX capabilities",
            )
        )
        return findings
    if section is None:
        findings.append(
            _finding(
                "MXPF-MODEL-001",
                Status.UNKNOWN,
                Stage.CAPABILITY,
                f"capability profile has no {family} entry",
                source=profile.profile_id,
            )
        )
    else:
        enabled = section.get("enabled")
        method_coverage = str(section.get("_coverage", "unknown"))
        combination_compatible = bool(section.get("_combination_compatible", True))
        combination_matched = bool(section.get("_combination_matched", True))
        if (
            (
                enabled is False
                or (enabled is True and not combination_compatible)
            )
            and profile.is_authoritative
            and method_coverage == "exhaustive"
        ):
            method_status = Status.FAIL
        elif enabled is True and combination_matched and profile.is_authoritative:
            method_status = Status.PASS
        else:
            method_status = Status.UNKNOWN
        findings.append(
            _finding(
                "MXPF-MODEL-001",
                method_status,
                Stage.CAPABILITY,
                (
                    f"{family} capability has a matching complete profile"
                    if method_status is Status.PASS
                    else (
                        f"the exact {family} model facts do not match one capability profile"
                        if not combination_compatible
                        else (
                            f"{family} profile is compatible but does not fully declare "
                            "the model facts"
                        )
                    )
                ),
                evidence={
                    "enabled": enabled,
                    "coverage": method_coverage,
                    "candidate_profile_ids": section.get(
                        "_candidate_profile_ids", []
                    ),
                    "compatible_profile_ids": section.get(
                        "_compatible_profile_ids", []
                    ),
                    "matched_profile_ids": section.get("_profile_ids", []),
                },
                source=profile.profile_id,
            )
        )

    architecture = model.architecture
    using_profiles = bool(
        isinstance(section, dict)
        and section.get("_uses_quantization_profiles")
    )
    supported_architectures = (
        section.get("model_architectures")
        if using_profiles and section is not None
        else profile.architectures()
    )
    architecture_coverage = profile.coverage(
        "quantization_profiles" if using_profiles else "model_architectures"
    )
    if architecture is None or supported_architectures is None:
        architecture_status = Status.UNKNOWN
    else:
        match = any(
            fnmatch.fnmatchcase(architecture.lower(), item.lower())
            for item in supported_architectures
        )
        architecture_status = Status.UNKNOWN
        if match and profile.is_authoritative:
            architecture_status = Status.PASS
        elif (
            not match
            and profile.is_authoritative
            and architecture_coverage == "exhaustive"
        ):
            architecture_status = Status.FAIL
    findings.append(
        _finding(
            "MXPF-MODEL-002",
            architecture_status,
            Stage.CAPABILITY,
            (
                "model architecture matches the target profile"
                if architecture_status is Status.PASS
                else "model architecture support is not established"
            ),
            evidence={
                "actual": architecture,
                "supported": supported_architectures,
            },
            source=profile.profile_id,
        )
    )

    for spec in (
        (("bits", "weight_bits"), "bits", "MXPF-QUANT-001"),
        (("group_sizes", "group_size"), "group_size", "MXPF-QUANT-002"),
        (("packing_layouts", "packing"), "packing", "MXPF-QUANT-003"),
        (("scale_dtypes", "scale_dtype"), "scale_dtype", "MXPF-QUANT-004"),
        (("compute_dtypes", "compute_dtype"), "compute_dtype", "MXPF-QUANT-005"),
        (("zero_point_modes", "zero_point"), "zero_point_mode", "MXPF-QUANT-006"),
        (("desc_act", "desc_act_values"), "desc_act", "MXPF-QUANT-007"),
    ):
        field_names, model_key, rule_id = spec
        findings.append(
            _constraint(
                profile=profile,
                section=section,
                field_names=field_names,
                actual=(
                    _zero_point_mode(model.quantization)
                    if model_key == "zero_point_mode"
                    else model.quantization.get(model_key)
                ),
                rule_id=rule_id,
                label=model_key,
            )
        )
    return findings


def _version_tuple(value: str) -> tuple[int, ...]:
    numbers: list[int] = []
    for part in value.split("."):
        digits = "".join(character for character in part if character.isdigit())
        if not digits:
            break
        numbers.append(int(digits))
    return tuple(numbers)


def _matches_version(value: str | None, specifier: str | None) -> bool:
    """Small fallback matcher for exact, >= and <= constraints."""

    if value is None or not specifier:
        return False
    if specifier.startswith(">="):
        return _version_tuple(value) >= _version_tuple(specifier[2:])
    if specifier.startswith("<="):
        return _version_tuple(value) <= _version_tuple(specifier[2:])
    if specifier.startswith("=="):
        return value == specifier[2:]
    return value == specifier


def _version_condition_is_supported(value: str, specifier: str) -> bool:
    if not specifier:
        return False
    if specifier.startswith((">=", "<=")):
        return bool(_version_tuple(value) and _version_tuple(specifier[2:]))
    if specifier.startswith("=="):
        return bool(specifier[2:])
    return True


_COMPONENT_ALIASES = {
    "pytorch": "torch",
    "python3": "python",
}
_INCOMPATIBILITY_CONDITION_EXTENSION = (
    "metax_model_preflight.known_incompatibility_condition_language"
)
_SUPPORTED_INCOMPATIBILITY_CONDITION_LANGUAGE = {
    "name": "software_versions",
    "version": "1",
}


def _component_name(value: Any) -> str:
    normalized = str(value).lower().replace("-", "_")
    return _COMPONENT_ALIASES.get(normalized, normalized)


def _environment_software_versions(environment: dict[str, Any]) -> dict[str, str]:
    """Flatten the collector's component-bearing sections for matrix checks."""

    versions: dict[str, str] = {}
    software = environment.get("software")
    if isinstance(software, dict):
        for name, value in software.items():
            if isinstance(value, str) and value:
                versions[_component_name(name)] = value

    system = environment.get("system")
    if isinstance(system, dict):
        python_version = system.get("python")
        if isinstance(python_version, str) and python_version:
            versions["python"] = python_version

    hardware = environment.get("hardware")
    if isinstance(hardware, dict):
        driver_version = hardware.get("driver_version")
        if isinstance(driver_version, str) and driver_version:
            versions["driver"] = driver_version
        maca_version = hardware.get("maca_version")
        if isinstance(maca_version, str) and maca_version:
            versions["maca"] = maca_version

    maca = environment.get("maca")
    if "maca" not in versions and isinstance(maca, dict):
        maca_version = maca.get("version")
        if isinstance(maca_version, str) and maca_version:
            versions["maca"] = maca_version
    return versions


def _incompatibility_language(profile: CapabilityProfile) -> bool:
    extensions = profile.raw.get("extensions")
    if not isinstance(extensions, dict):
        return False
    declaration = extensions.get(_INCOMPATIBILITY_CONDITION_EXTENSION)
    if not isinstance(declaration, dict):
        return False
    return all(
        str(declaration.get(field)) == expected
        for field, expected in _SUPPORTED_INCOMPATIBILITY_CONDITION_LANGUAGE.items()
    )


def _incompatibility_condition_matches(
    item: dict[str, Any],
    versions: dict[str, str],
    *,
    language_supported: bool,
) -> bool | None:
    """Return True/False for understood conditions and None when undecidable."""

    if not language_supported:
        return None
    condition = item.get("condition")
    if not isinstance(condition, dict) or set(condition) != {"versions"}:
        return None
    requirements = condition.get("versions")
    if not isinstance(requirements, dict) or not requirements:
        return None

    normalized_requirements: list[tuple[str, str]] = []
    for name, requirement in requirements.items():
        if not isinstance(name, str) or not name or not isinstance(requirement, str):
            return None
        normalized_requirements.append((_component_name(name), requirement))

    missing_actual = False
    for name, requirement in normalized_requirements:
        actual = versions.get(name)
        if actual is None:
            missing_actual = True
            continue
        if not _version_condition_is_supported(actual, requirement):
            return None
        if not _matches_version(actual, requirement):
            return False
    return None if missing_actual else True


def _hardware_name(value: Any) -> str:
    normalized = str(value).lower().replace("metax", "").strip()
    return "".join(character for character in normalized if character.isalnum())


def _kernel_requirement_context(model: ModelInspection) -> dict[str, Any]:
    return {
        "quantization_algorithms": model.quantization.get("family"),
        "model_architectures": model.architecture,
        "bits": model.quantization.get("bits"),
        "group_sizes": model.quantization.get("group_size"),
        "packing_layouts": model.quantization.get("packing"),
        "scale_dtypes": model.quantization.get("scale_dtype"),
        "compute_dtypes": model.quantization.get("compute_dtype"),
        "zero_point_modes": _zero_point_mode(model.quantization),
        "desc_act": model.quantization.get("desc_act"),
    }


def _required_for_matches(
    required_for: Any,
    context: dict[str, Any],
) -> bool:
    if not isinstance(required_for, dict) or not required_for:
        return False
    if any(name not in context for name in required_for):
        return False
    for name, supported in required_for.items():
        actual = context.get(name)
        if actual is None or supported is None:
            return False
        values = supported if isinstance(supported, list) else [supported]
        if _normalized(actual) not in {_normalized(item) for item in values}:
            return False
    return True


def _required_kernel_features(
    profile: CapabilityProfile,
    model: ModelInspection | None,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Resolve model requirements from source-linked capability declarations."""

    if model is None:
        return [], ["model inspection is unavailable"], {}
    declarations = profile.constraints().get("kernel_features")
    if not isinstance(declarations, list):
        return [], ["capability does not declare kernel_features"], {}

    context = _kernel_requirement_context(model)
    auditable_ids = set(
        profile.authority_assessment.get("auditable_source_ids", [])
    )
    required: list[str] = []
    issues: list[str] = []
    for item in declarations:
        if not isinstance(item, dict):
            issues.append("kernel feature declaration is not an object")
            continue
        parameters = item.get("parameters")
        required_for = (
            parameters.get("required_for")
            if isinstance(parameters, dict)
            else None
        )
        if not _required_for_matches(required_for, context):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            issues.append("applicable kernel feature has no name")
            continue
        if item.get("state") != "supported":
            issues.append(f"required kernel feature {name!r} is not declared supported")
            continue
        source_ids = item.get("source_ids")
        if (
            not isinstance(source_ids, list)
            or not source_ids
            or not set(source_ids) & auditable_ids
        ):
            issues.append(
                f"required kernel feature {name!r} has no linked auditable source"
            )
            continue
        required.append(name)
    return sorted(set(required)), issues, context


def _inventory_producer_name(inventory: dict[str, Any]) -> str | None:
    producer = inventory.get("producer")
    if isinstance(producer, str) and producer.strip():
        return producer.strip()
    if isinstance(producer, dict):
        name = producer.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def _kernel_inventory_finding(
    environment: dict[str, Any],
    profile: CapabilityProfile,
    model: ModelInspection | None,
) -> Finding:
    declarations = profile.constraints().get("kernel_features")
    required, requirement_issues, requirement_context = _required_kernel_features(
        profile,
        model,
    )
    raw_inventory = environment.get("kernel_inventory")
    evidence: dict[str, Any] = {
        "declared_kernel_features": declarations,
        "required_features": required,
        "requirement_context": requirement_context,
        "requirement_issues": requirement_issues,
        "runtime_inventory": raw_inventory,
        "kernel_feature_coverage": profile.coverage("kernel_features"),
        "authority_assessment": profile.authority_assessment,
    }

    def unknown(summary: str) -> Finding:
        return _finding(
            "MXPF-KERNEL-001",
            Status.UNKNOWN,
            Stage.ENVIRONMENT,
            summary,
            suggestion=(
                "Use a reviewed mcoplib/kernel inventory producer that reports the "
                "exact model-required feature set and per-feature states."
            ),
            evidence=evidence,
            source=profile.profile_id,
        )

    if not profile.is_authoritative:
        return unknown("kernel requirements lack effective official/verified authority")
    if profile.coverage("kernel_features") != "exhaustive":
        return unknown("model-required kernel feature coverage is not exhaustive")
    if requirement_issues:
        return unknown("model-required kernel features are not fully auditable")
    if not required:
        return unknown("no kernel feature requirement is aligned with the model")
    if not isinstance(raw_inventory, dict):
        return unknown("kernel inventory is absent or does not use the auditable contract")

    producer_name = _inventory_producer_name(raw_inventory)
    evidence["inventory_producer"] = producer_name
    if producer_name is None:
        return unknown("kernel inventory does not identify its producer")
    if raw_inventory.get("probe_executed") is not True:
        return unknown("kernel inventory probe was not explicitly completed")
    if raw_inventory.get("complete") is not True:
        return unknown("kernel inventory does not declare complete coverage")

    inventory_requirements = raw_inventory.get("required_features")
    if (
        not isinstance(inventory_requirements, list)
        or not all(isinstance(item, str) and item for item in inventory_requirements)
        or set(inventory_requirements) != set(required)
    ):
        evidence["inventory_required_features"] = inventory_requirements
        return unknown("kernel inventory is not aligned with the model-required features")

    features = raw_inventory.get("features")
    if not isinstance(features, list):
        return unknown("kernel inventory has no per-feature records")
    records: dict[str, list[dict[str, Any]]] = {}
    for item in features:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if isinstance(name, str) and name:
            records.setdefault(name, []).append(item)

    positive_states = {"available", "present", "loaded", "supported"}
    negative_states = {"missing", "unavailable", "unsupported", "not_found"}
    missing: list[str] = []
    unknown_states: list[dict[str, Any]] = []
    for name in required:
        matched = records.get(name, [])
        if len(matched) != 1:
            unknown_states.append(
                {"name": name, "state": "absent_or_ambiguous_record"}
            )
            continue
        state = str(matched[0].get("state", "")).lower()
        if state in negative_states:
            missing.append(name)
        elif state not in positive_states:
            unknown_states.append({"name": name, "state": state or None})

    evidence["missing_features"] = missing
    evidence["unknown_feature_states"] = unknown_states
    if missing:
        return _finding(
            "MXPF-KERNEL-001",
            Status.FAIL,
            Stage.ENVIRONMENT,
            "complete kernel inventory reports missing model-required features",
            suggestion="Install a compatible mcoplib/kernel build for this model profile.",
            evidence=evidence,
            source=profile.profile_id,
        )
    if unknown_states:
        return unknown("kernel inventory cannot prove every model-required feature state")
    return _finding(
        "MXPF-KERNEL-001",
        Status.PASS,
        Stage.ENVIRONMENT,
        "kernel inventory proves all model-required features are available",
        evidence=evidence,
        source=profile.profile_id,
    )


def environment_findings(
    environment: dict[str, Any],
    profile: CapabilityProfile,
    model: ModelInspection | None = None,
) -> list[Finding]:
    findings: list[Finding] = []
    software = _environment_software_versions(environment)
    official_collector = environment.get("official_collector")
    collector_verification = (
        official_collector.get("verification", {})
        if isinstance(official_collector, dict)
        else {}
    )
    collector_mismatches = [
        {"field": field, **value}
        for field, value in collector_verification.items()
        if isinstance(value, dict) and value.get("state") == "MISMATCH"
    ]
    missing = [
        name
        for name in ("torch", "vllm", "vllm_metax", "mcoplib")
        if not software.get(name)
    ]
    incompatible_hits: list[dict[str, Any]] = []
    software_capability = profile.software()
    matrix = software_capability.get("known_incompatible", [])
    incompatibility_coverage = profile.coverage("known_incompatibilities")
    unresolved_incompatibilities: list[dict[str, Any]] = []
    language_supported = _incompatibility_language(profile)
    if isinstance(matrix, list):
        for item in matrix:
            if not isinstance(item, dict):
                continue
            condition_matches = _incompatibility_condition_matches(
                item,
                software,
                language_supported=language_supported,
            )
            if condition_matches is True:
                incompatible_hits.append(item)
            elif condition_matches is None:
                unresolved_incompatibilities.append(item)

    declared_components = software_capability.get("components")
    component_coverage = profile.coverage("software_components")
    supported_components: list[dict[str, Any]] = []
    component_failures: list[dict[str, Any]] = []
    component_matches: list[dict[str, Any]] = []
    component_mismatches: list[dict[str, Any]] = []
    unknown_components: list[dict[str, Any]] = []
    if isinstance(declared_components, list):
        for component in declared_components:
            if not isinstance(component, dict):
                continue
            name = _component_name(component.get("name", ""))
            actual = software.get(name)
            requirement = component.get("version_spec")
            matches = (
                actual is not None
                and (requirement is None or _matches_version(actual, str(requirement)))
            )
            state = component.get("state")
            if state == "unsupported" and matches:
                component_failures.append(component)
            elif state == "supported":
                supported_components.append(component)
                if matches:
                    component_matches.append(component)
                else:
                    component_mismatches.append(
                        {
                            **component,
                            "actual_version": actual,
                        }
                    )
            elif state == "unknown":
                unknown_components.append(component)

    if collector_mismatches:
        software_status = Status.UNKNOWN
        software_summary = "official and local environment sources disagree"
    elif (
        (
            incompatible_hits
            and incompatibility_coverage == "exhaustive"
        )
        or (
            component_failures
            and component_coverage == "exhaustive"
        )
    ) and profile.is_authoritative:
        software_status = Status.FAIL
        software_summary = "installed software matches an explicit unsupported declaration"
    elif missing:
        software_status = Status.UNKNOWN
        software_summary = "required MetaX runtime package versions are incomplete"
    elif component_mismatches:
        software_status = Status.UNKNOWN
        software_summary = "one or more supported software declarations do not match"
    elif unknown_components:
        software_status = Status.UNKNOWN
        software_summary = "one or more software declarations remain unknown"
    elif incompatible_hits or component_failures:
        software_status = Status.UNKNOWN
        software_summary = "software incompatibility evidence is not authoritative and exhaustive"
    elif unresolved_incompatibilities:
        software_status = Status.UNKNOWN
        software_summary = "one or more known-incompatibility conditions cannot be evaluated"
    elif (
        supported_components
        and len(component_matches) == len(supported_components)
        and profile.is_authoritative
    ):
        software_status = Status.PASS
        software_summary = "all supported software declarations match the installed environment"
    else:
        software_status = Status.UNKNOWN
        software_summary = (
            "software versions were collected but no complete authoritative matrix is available"
        )
    findings.append(
        _finding(
            "MXPF-ENV-001",
            software_status,
            Stage.ENVIRONMENT,
            software_summary,
            suggestion=(
                "Run inside the intended vLLM-MetaX environment and provide a reviewed matrix."
                if software_status is Status.UNKNOWN
                else "Use a known compatible driver/MACA/PyTorch/vLLM-MetaX/mcoplib set."
                if software_status is Status.FAIL
                else ""
            ),
            evidence={
                "versions": software,
                "missing": missing,
                "incompatible_hits": incompatible_hits,
                "unresolved_incompatibilities": unresolved_incompatibilities,
                "incompatibility_condition_language_supported": language_supported,
                "component_failures": component_failures,
                "component_matches": component_matches,
                "component_mismatches": component_mismatches,
                "component_coverage": component_coverage,
                "incompatibility_coverage": incompatibility_coverage,
                "official_collector": (
                    {
                        "status": official_collector.get("status"),
                        "executed": official_collector.get("executed"),
                        "stdout_sha256": official_collector.get("stdout_sha256"),
                        "verification": collector_verification,
                    }
                    if isinstance(official_collector, dict)
                    else None
                ),
                "collector_mismatches": collector_mismatches,
            },
            source=profile.profile_id,
        )
    )

    hardware = environment.get("hardware", {})
    executed = bool(hardware.get("probe_executed"))
    models = hardware.get("gpu_models") or []
    target_models = profile.target().get("gpu_models")
    if not executed:
        hardware_status = Status.UNKNOWN
        hardware_summary = "GPU probe was deliberately not executed"
    elif not models:
        hardware_status = Status.UNKNOWN
        hardware_summary = "mx-smi did not report an attached GPU"
    elif target_models is None:
        hardware_status = Status.UNKNOWN
        hardware_summary = "GPU was detected but the capability target is unspecified"
    else:
        allowed = target_models if isinstance(target_models, list) else [target_models]
        match = all(
            any(
                _hardware_name(model) == _hardware_name(item)
                or fnmatch.fnmatchcase(_hardware_name(model), _hardware_name(item))
                for item in allowed
            )
            for model in models
        )
        hardware_status = (
            Status.PASS
            if match
            else Status.FAIL if profile.is_authoritative else Status.UNKNOWN
        )
        hardware_summary = (
            "detected GPU matches the target profile"
            if hardware_status is Status.PASS
            else "detected GPU does not have established target support"
        )
    findings.append(
        _finding(
            "MXPF-000-HARDWARE-TARGET",
            hardware_status,
            Stage.ENVIRONMENT,
            hardware_summary,
            evidence={
                "probe_executed": executed,
                "gpu_models": models,
                "gpu_memory_total_mib": hardware.get("gpu_memory_total_mib"),
                "driver_version": hardware.get("driver_version"),
                "maca_version": hardware.get("maca_version"),
                "target_gpu_models": target_models,
            },
            source=profile.profile_id,
        )
    )

    findings.append(_kernel_inventory_finding(environment, profile, model))

    weight_gib = None
    if model is not None and model.weight_files:
        weight_gib = sum(
            int(item.get("size", 0)) for item in model.weight_files
        ) / (1024**3)
    resource_limits = profile.constraints().get("resource_limits")
    device_memory_gib = [
        float(value) / 1024
        for value in hardware.get("gpu_memory_total_mib", [])
    ]
    resource_status = Status.UNKNOWN
    resource_summary = "resource capacity cannot be proven from checkpoint size alone"
    resource_evidence: dict[str, Any] = {
        "weight_files_gib": weight_gib,
        "device_memory_gib": device_memory_gib,
        "resource_limits": resource_limits,
    }
    if isinstance(resource_limits, dict) and profile.is_authoritative:
        maximum_model = resource_limits.get("maximum_model_size_gib")
        minimum_memory = resource_limits.get("minimum_device_memory_gib")
        minimum_devices = resource_limits.get("minimum_device_count")
        violations: list[str] = []
        if maximum_model is not None and weight_gib is not None and weight_gib > maximum_model:
            violations.append("model_size")
        if minimum_memory is not None and device_memory_gib and any(
            memory < float(minimum_memory) for memory in device_memory_gib
        ):
            violations.append("device_memory")
        if (
            minimum_devices is not None
            and hardware.get("attached_gpu_count") is not None
            and int(hardware["attached_gpu_count"]) < int(minimum_devices)
        ):
            violations.append("device_count")
        if violations:
            resource_status = Status.FAIL
            resource_summary = "authoritative resource limits are violated"
            resource_evidence["violations"] = violations
    findings.append(
        _finding(
            "MXPF-RESOURCE-001",
            resource_status,
            Stage.ENVIRONMENT,
            resource_summary,
            suggestion=(
                "Use a versioned memory estimator and confirm capacity with minimal runtime."
            ),
            evidence=resource_evidence,
            source=profile.profile_id,
        )
    )
    return findings


def statuses(findings: Iterable[Finding]) -> list[str]:
    return [finding.status.value for finding in findings]
