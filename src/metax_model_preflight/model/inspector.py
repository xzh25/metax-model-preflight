"""Static model inspection using config JSON and safetensors metadata only."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..util import read_json, redact, relative_manifest, sha256_json
from .resolver import ResolvedModel

QUANT_CONFIG_NAMES = (
    "quantize_config.json",
    "quant_config.json",
    "quantization_config.json",
)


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
    index: dict[str, Any] = field(default_factory=dict)
    missing_shards: list[str] = field(default_factory=list)
    index_missing_tensors: list[str] = field(default_factory=list)
    index_unlisted_tensors: list[str] = field(default_factory=list)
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
            "tensor_summary": self.tensor_summary,
            "weight_index": self.index,
            "missing_shards": self.missing_shards,
            "index_missing_tensors": self.index_missing_tensors,
            "index_unlisted_tensors": self.index_unlisted_tensors,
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


def _normalize_quantization(config: dict[str, Any], root: Path) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    embedded = config.get("quantization_config")
    if isinstance(embedded, dict):
        raw.update(embedded)
    for filename in QUANT_CONFIG_NAMES:
        path = root / filename
        if path.is_file():
            value = read_json(path)
            # Embedded config wins because it travels with the model's main config.
            raw = {**value, **raw}

    if not raw:
        declared = config.get("quantization")
        if declared:
            raw["quant_method"] = declared

    method = _first(raw, "quant_method", "quantization_method", "method")
    normalized: dict[str, Any] = {
        "method": str(method).lower().replace("-", "_") if method else None,
        "bits": _first(raw, "bits", "w_bit", "weight_bits"),
        "group_size": _first(raw, "group_size", "q_group_size", "groupsize"),
        "zero_point": _first(raw, "zero_point", "use_zero_point"),
        "symmetric": _first(raw, "sym", "symmetric"),
        "desc_act": _first(raw, "desc_act", "act_order"),
        "packing": _first(raw, "checkpoint_format", "format", "packing", "pack_dtype"),
        "scale_dtype": _first(raw, "scale_dtype", "scales_dtype"),
        "compute_dtype": _first(raw, "compute_dtype", "dtype"),
        "raw": raw,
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


def _load_index(root: Path) -> tuple[dict[str, Any], set[str]]:
    index_files = sorted(root.glob("*.safetensors.index.json"))
    if not index_files:
        return {}, set()
    index = read_json(index_files[0])
    weight_map = index.get("weight_map", {})
    if not isinstance(weight_map, dict):
        weight_map = {}
    return {
        "path": index_files[0].name,
        "metadata": index.get("metadata", {}),
        "tensor_count": len(weight_map),
        "shards": sorted(set(str(item) for item in weight_map.values())),
        "_weight_map": weight_map,
    }, set(str(item) for item in weight_map.values())


def _tensor_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    dtype_counts: Counter[str] = Counter()
    suffix_counts: Counter[str] = Counter()
    total_elements = 0
    patterns = {
        "qweight": ("qweight", "weight_packed", "packed_weight"),
        "qzeros": ("qzeros", "qzero", "zeros"),
        "scales": ("scales", "scale", "weight_scale"),
        "g_idx": ("g_idx", "gidx"),
    }
    for record in records:
        dtype_counts[str(record.get("dtype", "UNKNOWN"))] += 1
        shape = record.get("shape", [])
        if isinstance(shape, list) and all(isinstance(dim, int) and dim >= 0 for dim in shape):
            total_elements += math.prod(shape)
        lowered = str(record.get("name", "")).lower()
        for label, needles in patterns.items():
            if any(
                lowered.endswith(f".{needle}") or f".{needle}." in lowered
                for needle in needles
            ):
                suffix_counts[label] += 1
                break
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

    index, indexed_shards = _load_index(root)
    result.index = {key: value for key, value in index.items() if key != "_weight_map"}
    disk_shards = {path.relative_to(root).as_posix() for path in root.glob("*.safetensors")}
    shard_names = indexed_shards or disk_shards
    result.missing_shards = sorted(
        name for name in shard_names if not (root / name).is_file()
    )
    weight_paths = [
        root / name
        for name in sorted(shard_names)
        if (root / name).is_file() and (root / name).is_file()
    ]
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
    if weight_map and not result.scan_errors:
        indexed_names = set(str(name) for name in weight_map)
        scanned_names = set(str(item.get("name")) for item in result.tensor_manifest)
        result.index_missing_tensors = sorted(indexed_names - scanned_names)
        result.index_unlisted_tensors = sorted(scanned_names - indexed_names)
    result.tensor_summary = _tensor_summary(result.tensor_manifest)
    if file_metadata:
        result.tensor_summary["file_metadata"] = file_metadata

    tracked_paths: list[Path] = []
    for name in ("config.json", *QUANT_CONFIG_NAMES):
        path = root / name
        if path.is_file():
            tracked_paths.append(path)
    if result.index:
        tracked_paths.append(root / str(result.index["path"]))
    tracked_paths.extend(weight_paths)
    result.weight_files = relative_manifest(root, weight_paths)
    state_manifest = relative_manifest(root, tracked_paths)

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
