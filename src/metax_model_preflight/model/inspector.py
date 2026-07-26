"""Static model inspection using config JSON and safetensors metadata only."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..util import read_json, redact, relative_manifest, sha256_json
from .indexing import (
    QUANT_CONFIG_NAMES,
    checkpoint_state_manifest,
    load_safetensors_index,
    unsupported_weight_paths,
)
from .resolver import ResolvedModel


class TensorMetadataReader(Protocol):
    def scan(self, path: Path, root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
        """Return tensor records and safetensors file metadata."""


class SafetensorsMetadataReader:
    """Use safetensors.safe_open; tensor payloads are never materialized."""

    def scan(self, path: Path, root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise RuntimeError("the safetensors package is not installed") from exc

        records: list[dict[str, Any]] = []
        # ``safe_open`` requires a tensor framework even when only header
        # metadata is requested.  NumPy keeps the CPU/default path independent
        # from torch and accelerator initialization; get_slice never
        # materializes the tensor payload.
        with safe_open(str(path), framework="numpy", device="cpu") as handle:
            for name in sorted(handle.keys()):
                tensor_slice = handle.get_slice(name)
                records.append(
                    {
                        "name": name,
                        "shape": list(tensor_slice.get_shape()),
                        "dtype": str(tensor_slice.get_dtype()),
                        "file": path.relative_to(root).as_posix(),
                    }
                )
            metadata = dict(handle.metadata() or {})
        return records, metadata


@dataclass
class ModelInspection:
    resolved: ResolvedModel
    config: dict[str, Any] = field(default_factory=dict)
    quantization: dict[str, Any] = field(default_factory=dict)
    architecture: str | None = None
    tensor_manifest: list[dict[str, Any]] = field(default_factory=list)
    tensor_summary: dict[str, Any] = field(default_factory=dict)
    weight_files: list[dict[str, Any]] = field(default_factory=list)
    unsupported_weight_files: list[dict[str, Any]] = field(default_factory=list)
    index: dict[str, Any] = field(default_factory=dict)
    missing_shards: list[str] = field(default_factory=list)
    index_missing_tensors: list[str] = field(default_factory=list)
    index_unlisted_tensors: list[str] = field(default_factory=list)
    index_wrong_shard_tensors: list[dict[str, Any]] = field(default_factory=list)
    duplicate_tensor_locations: list[dict[str, Any]] = field(default_factory=list)
    scan_errors: list[dict[str, str]] = field(default_factory=list)
    fingerprints: dict[str, str] = field(default_factory=dict)
    config_present: bool = False
    weight_files_present: bool = False

    def to_dict(self, *, include_tensors: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {
            "source": self.resolved.to_dict(),
            "config_present": self.config_present,
            "config": redact(self.config),
            "architecture": self.architecture,
            "quantization": redact(self.quantization),
            "weight_files_present": self.weight_files_present,
            "weight_files": self.weight_files,
            "unsupported_weight_files": self.unsupported_weight_files,
            "tensor_summary": self.tensor_summary,
            "weight_index": self.index,
            "missing_shards": self.missing_shards,
            "index_missing_tensors": self.index_missing_tensors,
            "index_unlisted_tensors": self.index_unlisted_tensors,
            "index_wrong_shard_tensors": self.index_wrong_shard_tensors,
            "duplicate_tensor_locations": self.duplicate_tensor_locations,
            "scan_errors": self.scan_errors,
            "fingerprints": self.fingerprints,
        }
        if include_tensors:
            result["tensor_manifest"] = self.tensor_manifest
        return result


def _first(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


_QUANT_FIELD_ALIASES = {
    "method": ("quant_method", "quantization_method", "method"),
    "bits": ("bits", "w_bit", "weight_bits"),
    "group_size": ("group_size", "q_group_size", "groupsize"),
    "zero_point": ("zero_point", "use_zero_point"),
    "symmetric": ("sym", "symmetric"),
    "desc_act": ("desc_act", "act_order"),
    "packing": ("checkpoint_format", "format", "packing", "pack_dtype"),
    "scale_dtype": ("scale_dtype", "scales_dtype"),
    "compute_dtype": ("compute_dtype", "dtype"),
    "version": ("version",),
}
_DTYPE_ALIASES = {
    "f16": "float16",
    "fp16": "float16",
    "half": "float16",
    "torch.float16": "float16",
    "bf16": "bfloat16",
    "torch.bfloat16": "bfloat16",
    "f32": "float32",
    "fp32": "float32",
    "torch.float32": "float32",
}


def _canonical_quant_fields(value: dict[str, Any]) -> dict[str, Any]:
    return {
        field: selected
        for field, aliases in _QUANT_FIELD_ALIASES.items()
        if (selected := _first(value, *aliases)) is not None
    }


def _comparison_token(field: str, value: Any) -> tuple[str, Any] | None:
    if isinstance(value, bool):
        return "boolean", value
    if isinstance(value, int):
        return "integer", value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return "float", value
    if isinstance(value, str):
        normalized = value.strip().lower().replace("-", "_")
        if field == "method" and normalized == "auto_gptq":
            normalized = "gptq"
        if field in {"scale_dtype", "compute_dtype"}:
            normalized = _DTYPE_ALIASES.get(normalized, normalized)
        return "string", normalized
    return None


def _quant_source_comparison(
    sources: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    conflicts: list[dict[str, Any]] = []
    unknowns: list[dict[str, Any]] = []
    for quant_field in _QUANT_FIELD_ALIASES:
        declared = [
            (
                str(source["source"]),
                source["normalized_fields"][quant_field],
            )
            for source in sources
            if quant_field in source["normalized_fields"]
        ]
        for left_index, (left_source, left_value) in enumerate(declared):
            for right_source, right_value in declared[left_index + 1 :]:
                left_token = _comparison_token(quant_field, left_value)
                right_token = _comparison_token(quant_field, right_value)
                record = {
                    "field": quant_field,
                    "left_source": left_source,
                    "left_value": left_value,
                    "right_source": right_source,
                    "right_value": right_value,
                }
                if (
                    left_token is None
                    or right_token is None
                    or left_token[0] != right_token[0]
                ):
                    unknowns.append(
                        {
                            **record,
                            "reason": (
                                "the normalized values cannot be compared "
                                "without guessing a conversion"
                            ),
                        }
                    )
                elif left_token[1] != right_token[1]:
                    conflicts.append(record)
    return conflicts, unknowns


def _normalize_quantization(config: dict[str, Any], root: Path) -> dict[str, Any]:
    sources: list[dict[str, Any]] = []
    source_issues: list[dict[str, Any]] = []
    embedded = config.get("quantization_config")
    if isinstance(embedded, dict):
        sources.append(
            {
                "source": "config.json#quantization_config",
                "kind": "embedded",
                "raw": embedded,
                "normalized_fields": _canonical_quant_fields(embedded),
            }
        )
    elif embedded is not None:
        sources.append(
            {
                "source": "config.json#quantization_config",
                "kind": "embedded-invalid",
                "normalized_fields": {},
            }
        )
        source_issues.append(
            {
                "field": "quantization_config",
                "source": "config.json#quantization_config",
                "left_source": "config.json#quantization_config",
                "left_value": f"<{type(embedded).__name__}>",
                "right_source": None,
                "right_value": None,
                "reason": "embedded quantization metadata is not a JSON object",
            }
        )
    for filename in QUANT_CONFIG_NAMES:
        path = root / filename
        if path.is_file():
            if embedded is not None:
                sources.append(
                    {
                        "source": filename,
                        "kind": "sidecar-ignored",
                        "normalized_fields": {},
                    }
                )
                continue
            try:
                value = read_json(path)
            except OSError as exc:
                sources.append(
                    {
                        "source": filename,
                        "kind": "sidecar-unavailable",
                        "normalized_fields": {},
                    }
                )
                source_issues.append(
                    {
                        "field": "sidecar",
                        "source": filename,
                        "classification": "UNKNOWN",
                        "left_source": filename,
                        "left_value": f"<{type(exc).__name__}>",
                        "right_source": None,
                        "right_value": None,
                        "reason": (
                            "quantization sidecar could not be read: "
                            f"{exc}"
                        ),
                    }
                )
                continue
            except (UnicodeError, ValueError) as exc:
                sources.append(
                    {
                        "source": filename,
                        "kind": "sidecar-invalid",
                        "normalized_fields": {},
                    }
                )
                source_issues.append(
                    {
                        "field": "sidecar",
                        "source": filename,
                        "classification": "FAIL",
                        "left_source": filename,
                        "left_value": f"<{type(exc).__name__}>",
                        "right_source": None,
                        "right_value": None,
                        "reason": (
                            "quantization sidecar could not be parsed as a "
                            f"JSON object: {exc}"
                        ),
                    }
                )
                continue
            sources.append(
                {
                    "source": filename,
                    "kind": "sidecar",
                    "raw": value,
                    "normalized_fields": _canonical_quant_fields(value),
                }
            )

    if not any(source["normalized_fields"] for source in sources):
        declared = config.get("quantization")
        if declared:
            value = {"quant_method": declared}
            sources.append(
                {
                    "source": "config.json#quantization",
                    "kind": "declaration",
                    "raw": value,
                    "normalized_fields": _canonical_quant_fields(value),
                }
            )

    # Retain only the selected source as executable input. Cross-source facts
    # stay in metadata_sources; silently merging them would create a format that
    # no target loader actually reads.
    selected_source_record = next(
        (source for source in sources if source["normalized_fields"]),
        None,
    )
    raw: dict[str, Any] = (
        dict(selected_source_record["raw"])
        if selected_source_record is not None
        else {}
    )

    selected: dict[str, Any] = {}
    selected_field_sources: dict[str, str] = {}
    for quant_field in _QUANT_FIELD_ALIASES:
        for source in sources:
            fields = source["normalized_fields"]
            if quant_field in fields:
                selected[quant_field] = fields[quant_field]
                selected_field_sources[quant_field] = str(source["source"])
                break
    conflicts, comparison_unknowns = _quant_source_comparison(sources)
    comparison_unknowns = [*source_issues, *comparison_unknowns]
    method = raw.get("quant_method")
    normalized_method = (
        str(method).strip().lower().replace("-", "_")
        if method is not None
        else None
    )
    if normalized_method == "awq":
        bits = _first(raw, "w_bit", "bits")
        group_size = _first(raw, "q_group_size", "group_size")
    else:
        bits = raw.get("bits")
        group_size = raw.get("group_size")
    normalized: dict[str, Any] = {
        "method": normalized_method,
        "bits": bits,
        "group_size": group_size,
        "zero_point": raw.get("zero_point"),
        "symmetric": raw.get("sym"),
        "desc_act": raw.get("desc_act"),
        "packing": raw.get("checkpoint_format"),
        "scale_dtype": raw.get("scale_dtype"),
        "compute_dtype": raw.get("compute_dtype"),
        "raw": raw,
        "metadata_sources": [
            {
                "source": source["source"],
                "kind": source["kind"],
                "normalized_fields": source["normalized_fields"],
            }
            for source in sources
        ],
        "selected_source": (
            str(selected_source_record["source"])
            if selected_source_record is not None
            else None
        ),
        "selected_field_sources": selected_field_sources,
        "source_conflicts": conflicts,
        "source_comparison_unknowns": comparison_unknowns,
    }
    if normalized["method"] == "auto_gptq":
        normalized["family"] = "gptq"
    elif normalized["method"] in {"gptq", "awq"}:
        normalized["family"] = normalized["method"]
    else:
        normalized["family"] = None
    return normalized


def _architecture(config: dict[str, Any]) -> str | None:
    architectures = config.get("architectures")
    if isinstance(architectures, list) and architectures:
        return str(architectures[0])
    model_type = config.get("model_type")
    return str(model_type) if model_type else None


def _tensor_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    dtype_counts: Counter[str] = Counter()
    suffix_counts: Counter[str] = Counter()
    total_elements = 0
    canonical_suffixes = {"qweight", "qzeros", "scales", "g_idx"}
    for record in records:
        dtype_counts[str(record.get("dtype", "UNKNOWN"))] += 1
        shape = record.get("shape", [])
        if isinstance(shape, list) and all(
            isinstance(dim, int) and dim >= 0 for dim in shape
        ):
            total_elements += math.prod(shape)
        name = str(record.get("name", ""))
        suffix = name.rsplit(".", 1)[-1]
        if "." in name and suffix in canonical_suffixes:
            suffix_counts[suffix] += 1
    return {
        "tensor_count": len(records),
        "packed_element_count": total_elements,
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "quant_tensor_counts": dict(sorted(suffix_counts.items())),
    }


def inspect_model(
    resolved: ResolvedModel,
    *,
    tensor_reader: TensorMetadataReader | None = None,
) -> ModelInspection:
    root = resolved.root
    result = ModelInspection(resolved=resolved)
    config_path = root / "config.json"
    if config_path.is_file():
        result.config_present = True
        result.config = read_json(config_path)
        result.quantization = _normalize_quantization(result.config, root)
        result.architecture = _architecture(result.config)

    index, indexed_shards = load_safetensors_index(root)
    result.index = {key: value for key, value in index.items() if key != "_weight_map"}
    disk_shards = {
        path.relative_to(root).as_posix()
        for path in root.glob("*.safetensors")
    }
    shard_names = indexed_shards or disk_shards
    result.missing_shards = sorted(
        name for name in shard_names if not (root / name).is_file()
    )
    weight_paths = [
        root / name
        for name in sorted(shard_names)
        if (root / name).is_file()
    ]
    unsupported_paths = unsupported_weight_paths(root)
    result.weight_files_present = bool(weight_paths)

    reader = tensor_reader or SafetensorsMetadataReader()
    file_metadata: dict[str, dict[str, str]] = {}
    for path in weight_paths:
        try:
            records, metadata = reader.scan(path, root)
            result.tensor_manifest.extend(records)
            if metadata:
                file_metadata[path.relative_to(root).as_posix()] = metadata
        except Exception as exc:
            result.scan_errors.append(
                {
                    "file": path.relative_to(root).as_posix(),
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )

    result.tensor_manifest.sort(key=lambda item: str(item.get("name", "")))
    weight_map = index.get("_weight_map", {})
    if not result.scan_errors:
        tensor_locations: dict[str, set[str]] = {}
        for item in result.tensor_manifest:
            name = str(item.get("name"))
            file_name = str(item.get("file"))
            tensor_locations.setdefault(name, set()).add(file_name)
        result.duplicate_tensor_locations = [
            {
                "tensor": name,
                "files": sorted(files),
            }
            for name, files in sorted(tensor_locations.items())
            if len(files) != 1
        ]
    else:
        tensor_locations = {}
    if weight_map and not result.scan_errors:
        indexed_names = set(weight_map)
        scanned_names = set(tensor_locations)
        result.index_missing_tensors = sorted(indexed_names - scanned_names)
        result.index_unlisted_tensors = sorted(scanned_names - indexed_names)
        result.index_wrong_shard_tensors = [
            {
                "tensor": name,
                "declared_shard": str(weight_map[name]),
                "observed_shards": sorted(tensor_locations[name]),
            }
            for name in sorted(indexed_names & scanned_names)
            if str(weight_map[name]) not in tensor_locations[name]
        ]
    result.tensor_summary = _tensor_summary(result.tensor_manifest)
    if file_metadata:
        result.tensor_summary["file_metadata"] = file_metadata

    result.weight_files = relative_manifest(
        root,
        weight_paths,
        hash_small_files=False,
    )
    result.unsupported_weight_files = relative_manifest(
        root,
        unsupported_paths,
        hash_small_files=False,
    )
    state_manifest = checkpoint_state_manifest(
        root,
        index=result.index,
        weight_paths=weight_paths,
        unsupported_paths=unsupported_paths,
    )

    structure_input = {
        "architecture": result.architecture,
        "quantization": {
            key: value
            for key, value in result.quantization.items()
            if key != "raw"
        },
        "tensors": [
            {
                "name": record.get("name"),
                "shape": record.get("shape"),
                "dtype": record.get("dtype"),
                "file": record.get("file"),
            }
            for record in result.tensor_manifest
        ],
        "missing_shards": result.missing_shards,
    }
    result.fingerprints = {
        "model_state": sha256_json(state_manifest),
        "weight_structure": sha256_json(structure_input),
        "config": sha256_json(result.config) if result.config else "",
    }
    return result
