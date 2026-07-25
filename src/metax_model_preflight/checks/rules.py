"""First-phase GPTQ/AWQ rules.

Rule mechanics live here; target-specific allowed values live in capability
manifests. Missing capability data is UNKNOWN, never an implicit rejection.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable
from typing import Any

from ..metax.capabilities import CapabilityProfile
from ..model.inspector import ModelInspection
from ..models import Finding, Stage, Status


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


def model_findings(
    model: ModelInspection,
    *,
    tensor_parallel_size: int = 1,
    vllm_version: str | None = None,
) -> list[Finding]:
    findings: list[Finding] = []
    if model.config_present:
        findings.append(
            _finding(
                "MXPF-WEIGHT-003",
                Status.PASS,
                Stage.MODEL,
                "config.json is present and readable",
                evidence={"architecture": model.architecture},
            )
        )
    else:
        findings.append(
            _finding(
                "MXPF-WEIGHT-003",
                Status.FAIL,
                Stage.MODEL,
                "config.json is missing",
                suggestion="Restore the model's Hugging Face config.json.",
            )
        )

    if model.weight_files_present:
        findings.append(
            _finding(
                "MXPF-WEIGHT-003",
                Status.PASS,
                Stage.MODEL,
                f"found {len(model.weight_files)} safetensors shard(s)",
                evidence={
                    "shard_count": len(model.weight_files),
                    "total_bytes": sum(
                        int(item.get("size", 0)) for item in model.weight_files
                    ),
                },
            )
        )
    else:
        findings.append(
            _finding(
                "MXPF-WEIGHT-003",
                Status.FAIL,
                Stage.MODEL,
                "no safetensors weights were found",
                details="The first release inspects safetensors checkpoints only.",
                suggestion="Check that all safetensors shards are present in the model directory.",
            )
        )

    if model.missing_shards:
        findings.append(
            _finding(
                "MXPF-WEIGHT-003",
                Status.FAIL,
                Stage.MODEL,
                "the safetensors index references missing shards",
                suggestion="Re-fetch the exact model revision and verify Git LFS completion.",
                evidence={"missing_shards": model.missing_shards},
            )
        )
    elif model.index_missing_tensors or model.index_unlisted_tensors:
        findings.append(
            _finding(
                "MXPF-WEIGHT-003",
                Status.FAIL,
                Stage.MODEL,
                "the safetensors index and shard headers disagree",
                suggestion="Restore a consistent index and shard set from one model revision.",
                evidence={
                    "missing_tensor_count": len(model.index_missing_tensors),
                    "unlisted_tensor_count": len(model.index_unlisted_tensors),
                    "missing_tensor_sample": model.index_missing_tensors[:20],
                    "unlisted_tensor_sample": model.index_unlisted_tensors[:20],
                },
            )
        )
    elif model.scan_errors:
        corrupt = [
            error
            for error in model.scan_errors
            if error.get("error_type") in {"SafetensorError", "InvalidHeader"}
        ]
        findings.append(
            _finding(
                "MXPF-WEIGHT-003",
                Status.FAIL if corrupt else Status.UNKNOWN,
                Stage.MODEL,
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
        )
    else:
        findings.append(
            _finding(
                "MXPF-WEIGHT-003",
                Status.PASS,
                Stage.MODEL,
                "safetensors shard metadata is internally consistent",
                evidence={
                    "indexed_tensor_count": model.index.get("tensor_count"),
                    "scanned_tensor_count": len(model.tensor_manifest),
                },
            )
        )

    family = model.quantization.get("family")
    if family in {"gptq", "awq"}:
        missing = [
            key
            for key in ("bits", "group_size")
            if model.quantization.get(key) is None
        ]
        findings.append(
            _finding(
                "MXPF-WEIGHT-003",
                Status.FAIL if missing else Status.PASS,
                Stage.MODEL,
                (
                    f"required quantization fields are missing: {', '.join(missing)}"
                    if missing
                    else "required bits and group_size fields are declared"
                ),
                suggestion=(
                    "Fix quantization_config so it describes the actual checkpoint."
                    if missing
                    else ""
                ),
                evidence={
                    "bits": model.quantization.get("bits"),
                    "group_size": model.quantization.get("group_size"),
                },
            )
        )

    findings.extend(
        _tensor_layout_findings(
            model,
            tensor_parallel_size=tensor_parallel_size,
            vllm_version=vllm_version,
        )
    )
    return findings


_QUANT_TENSOR_SUFFIXES = {
    "qweight": ("qweight", "weight_packed", "packed_weight"),
    "qzeros": ("qzeros", "qzero", "zeros"),
    "scales": ("scales", "scale", "weight_scale"),
    "g_idx": ("g_idx", "gidx"),
}
_INTEGER_DTYPE_BITS = {
    "I8": 8,
    "U8": 8,
    "INT8": 8,
    "UINT8": 8,
    "I16": 16,
    "U16": 16,
    "INT16": 16,
    "UINT16": 16,
    "I32": 32,
    "U32": 32,
    "INT32": 32,
    "UINT32": 32,
    "I64": 64,
    "U64": 64,
    "INT64": 64,
    "UINT64": 64,
}


def _quant_tensor_groups(
    model: ModelInspection,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], list[str]]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    ungrouped: list[str] = []
    for record in model.tensor_manifest:
        name = str(record.get("name", ""))
        lowered = name.lower()
        matched = False
        for kind, suffixes in _QUANT_TENSOR_SUFFIXES.items():
            for suffix in suffixes:
                marker = f".{suffix}"
                if lowered.endswith(marker):
                    base = name[: -len(marker)]
                    groups.setdefault(base, {}).setdefault(kind, []).append(record)
                    matched = True
                    break
            if matched:
                break
        if not matched and any(
            lowered.endswith(f".{suffix}") or f".{suffix}." in lowered
            for suffixes in _QUANT_TENSOR_SUFFIXES.values()
            for suffix in suffixes
        ):
            ungrouped.append(name)
    return groups, ungrouped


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
    width = _INTEGER_DTYPE_BITS.get(str(record.get("dtype", "")).upper())
    if width is None or bits <= 0 or width % bits:
        return None
    return width // bits


def _configured_projection_dimensions(
    base: str,
    config: dict[str, Any],
) -> tuple[int, int] | None:
    def positive_int(name: str) -> int | None:
        value = config.get(name)
        return value if isinstance(value, int) and value > 0 else None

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


_QWEN2_ARCHITECTURE = "Qwen2ForCausalLM"
_QWEN2_MODEL_TYPE = "qwen2"
_QWEN2_ROW_PARALLEL_PATTERN = re.compile(
    r"^model\.layers\.(\d+)\.(?:self_attn\.o_proj|mlp\.down_proj)$"
)
_VLLM_017_STABLE = re.compile(r"^0\.17\.\d+(?:\+[0-9A-Za-z._-]+)?$")


def _target_tp_partition_check(
    model: ModelInspection,
    *,
    family: str,
    group_size: int,
    validated_groups: list[dict[str, Any]],
    tensor_parallel_size: int,
    vllm_version: str | None,
) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "contract_id": "vllm-0.17-gptq-input-group-partition",
        "contract_source": (
            "vLLM 0.17 GPTQLinearMethod.create_weights: "
            "input_size_per_partition % group_size == 0"
        ),
        "applicable_vllm_versions": "stable 0.17.x",
        "observed_vllm_version": vllm_version,
        "tensor_parallel_size": tensor_parallel_size,
        "architecture": model.architecture,
        "model_type": model.config.get("model_type"),
        "row_parallel_layout": (
            "model.layers.N.self_attn.o_proj and model.layers.N.mlp.down_proj"
        ),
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
            "reason": "TP1 does not partition row-parallel input features",
        }
    if family != "gptq":
        return unknown("the verified target-TP partition contract covers GPTQ only")
    if not isinstance(vllm_version, str) or not _VLLM_017_STABLE.fullmatch(
        vllm_version
    ):
        return unknown(
            "the target vLLM version is outside the verified stable 0.17.x contract"
        )
    if (
        model.architecture != _QWEN2_ARCHITECTURE
        or model.config.get("model_type") != _QWEN2_MODEL_TYPE
    ):
        return unknown(
            "the verified row-parallel layout covers explicit Qwen2/Qwen2.5 metadata only"
        )
    layer_count = model.config.get("num_hidden_layers")
    if (
        not isinstance(layer_count, int)
        or isinstance(layer_count, bool)
        or layer_count < 1
    ):
        return unknown("num_hidden_layers is required to prove row-layer coverage")
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
        return unknown("a positive GPTQ group_size is required by this partition contract")

    expected = {
        name
        for layer in range(layer_count)
        for name in (
            f"model.layers.{layer}.self_attn.o_proj",
            f"model.layers.{layer}.mlp.down_proj",
        )
    }
    observed = {
        str(item["tensor_group"]): item
        for item in validated_groups
        if _QWEN2_ROW_PARALLEL_PATTERN.fullmatch(str(item["tensor_group"]))
    }
    missing = sorted(expected - observed.keys())
    unexpected = sorted(observed.keys() - expected)
    if missing or unexpected:
        return unknown(
            "row-parallel tensor coverage is incomplete or does not match config",
            expected_row_group_count=len(expected),
            observed_row_group_count=len(observed),
            missing_row_groups=missing[:20],
            unexpected_row_groups=unexpected[:20],
        )
    unverified_dimensions = sorted(
        base
        for base in expected
        if observed[base].get("configured_dimensions_verified") is not True
    )
    if unverified_dimensions:
        return unknown(
            "row-parallel dimensions cannot be verified against config",
            unverified_config_row_groups=unverified_dimensions[:20],
        )

    checks: list[dict[str, Any]] = []
    uncomputable: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    for base in sorted(expected):
        input_features = observed[base].get("input_features")
        if (
            not isinstance(input_features, int)
            or isinstance(input_features, bool)
            or input_features <= 0
            or input_features % tensor_parallel_size
        ):
            uncomputable.append(
                {
                    "tensor_group": base,
                    "input_features": input_features,
                    "reason": "input features are not exactly divisible by target TP",
                }
            )
            continue
        input_partition = input_features // tensor_parallel_size
        remainder = input_partition % group_size
        check = {
            "tensor_group": base,
            "input_features": input_features,
            "input_size_per_partition": input_partition,
            "group_size": group_size,
            "remainder": remainder,
        }
        checks.append(check)
        if remainder:
            violations.append(check)

    if uncomputable:
        return unknown(
            "one or more row-parallel input partitions cannot be computed exactly",
            checked_row_groups=checks,
            uncomputable_row_groups=uncomputable,
        )
    if violations:
        return {
            **evidence,
            "status": Status.FAIL.value,
            "reason": (
                "target TP produces an input partition not divisible by GPTQ group_size"
            ),
            "checked_row_groups": checks,
            "violations": violations,
        }
    return {
        **evidence,
        "status": Status.PASS.value,
        "reason": "all verified Qwen row-parallel input partitions satisfy the contract",
        "checked_row_groups": checks,
        "violations": [],
    }


def _shape_consistency_finding(
    model: ModelInspection,
    *,
    family: str,
    groups: dict[str, dict[str, list[dict[str, Any]]]],
    ungrouped: list[str],
    required: set[str],
    tensor_parallel_size: int,
    vllm_version: str | None,
) -> Finding:
    bits = model.quantization.get("bits")
    group_size = model.quantization.get("group_size")
    if (
        not isinstance(bits, int)
        or isinstance(bits, bool)
        or bits <= 0
        or (
            group_size != -1
            and (
                not isinstance(group_size, int)
                or isinstance(group_size, bool)
                or group_size <= 0
            )
        )
    ):
        return _finding(
            "MXPF-WEIGHT-002",
            Status.UNKNOWN,
            Stage.MODEL,
            "packed tensor dimensions cannot be checked without valid bits and group_size",
            evidence={"bits": bits, "group_size": group_size},
        )

    if family == "awq":
        raw = model.quantization.get("raw")
        version = raw.get("version") if isinstance(raw, dict) else None
        if version is not None and str(version).lower() != "gemm":
            return _finding(
                "MXPF-WEIGHT-002",
                Status.UNKNOWN,
                Stage.MODEL,
                "AWQ tensor shape rule currently covers the GEMM checkpoint layout",
                evidence={"awq_version": version},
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
                    "reason": "qweight dtype has no unambiguous integer packing factor",
                    "dtype": qweight.get("dtype"),
                    "bits": bits,
                }
            )
            continue

        if family == "gptq":
            input_features = qweight_shape[0] * qweight_pack
            output_features = qweight_shape[1]
        else:
            input_features = qweight_shape[0]
            output_features = qweight_shape[1] * qweight_pack
        group_count = (
            1
            if group_size == -1
            else (input_features + group_size - 1) // group_size
        )
        expected_scales = [group_count, output_features]
        group_errors: list[str] = []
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
                        "reason": "qzeros dtype has no unambiguous integer packing factor",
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
                }
            )
        else:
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
            "target tensor parallelism violates the verified GPTQ group partition contract",
            suggestion=(
                "Reduce tensor_parallel_size or use a checkpoint whose Qwen row-parallel "
                "input partitions are divisible by group_size."
            ),
            evidence=evidence,
            source="vLLM 0.17 GPTQLinearMethod.create_weights",
        )
    if target_tp["status"] == Status.UNKNOWN.value:
        return _finding(
            "MXPF-WEIGHT-002",
            Status.UNKNOWN,
            Stage.MODEL,
            "packed tensor shapes are consistent but target TP partition safety is unproven",
            details=(
                "A hard TP conclusion requires the verified vLLM version, exact Qwen "
                "row-parallel naming, and complete config/tensor coverage."
            ),
            evidence=evidence,
            source="vLLM 0.17 GPTQLinearMethod.create_weights",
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
    required = {"qweight", "scales"}
    if family == "awq" or model.quantization.get("zero_point") is True:
        required.add("qzeros")
    groups, ungrouped = _quant_tensor_groups(model)
    missing = sorted(name for name in required if not counts.get(name))
    missing_by_group = {
        base: sorted(required - tensors.keys())
        for base, tensors in groups.items()
        if (required - tensors.keys())
    }
    if missing:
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
            },
        )
    else:
        name_finding = _finding(
            "MXPF-WEIGHT-001",
            Status.PASS,
            Stage.MODEL,
            f"{family.upper()} tensor name and set checks passed",
            evidence={"quant_tensor_counts": counts},
        )

    shape_finding = _shape_consistency_finding(
        model,
        family=family,
        groups=groups,
        ungrouped=ungrouped,
        required=required,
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
