from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any


class FakeTensorReader:
    def __init__(self, records: dict[str, list[dict[str, Any]]]) -> None:
        self.records = records

    def scan(self, path: Path, root: Path):
        return self.records[path.name], {"format": "pt"}


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def write_safetensors_fixture(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]],
) -> None:
    """Write a tiny valid fixture without requiring torch or numpy."""

    byte_width = {"I32": 4, "F16": 2}
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        size = math.prod(shape) * byte_width[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))


def make_quant_model(
    root: Path,
    *,
    method: str = "gptq",
    bits: int = 4,
    group_size: int = 128,
) -> FakeTensorReader:
    write_json(
        root / "config.json",
        {
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "quantization_config": {
                "quant_method": method,
                "bits": bits,
                "group_size": group_size,
                "zero_point": True,
                "desc_act": False,
                "checkpoint_format": "gptq" if method == "gptq" else "awq",
                "scale_dtype": "float16",
                **({"version": "GEMM"} if method == "awq" else {}),
            },
        },
    )
    shard = root / "model.safetensors"
    prefix = "model.layers.0.self_attn.q_proj"
    shapes = {
        f"{prefix}.qweight": (
            "I32",
            [16, 64] if method == "gptq" else [128, 8],
        ),
        f"{prefix}.qzeros": ("I32", [1, 8]),
        f"{prefix}.scales": ("F16", [1, 64]),
    }
    write_safetensors_fixture(shard, shapes)
    records = [
        {"name": name, "shape": shape, "dtype": dtype, "file": shard.name}
        for name, (dtype, shape) in shapes.items()
    ]
    return FakeTensorReader({shard.name: records})


def capability(
    *,
    authority: str = "verified",
    bits: list[int] | None = None,
) -> dict[str, Any]:
    selected_bits = bits if bits is not None else [4]
    coverage = {
        name: "exhaustive"
        for name in (
            "model_architectures",
            "quantization_algorithms",
            "bits",
            "group_sizes",
            "packing_layouts",
            "scale_dtypes",
            "compute_dtypes",
            "zero_point_modes",
            "quantization_profiles",
            "software_components",
            "kernel_features",
            "known_incompatibilities",
        )
    }
    return {
        "$schema": "../../schemas/capability.schema.json",
        "schema_version": "1.0.0",
        "capability_id": "test-c500",
        "display_name": "Synthetic C500 test profile",
        "authority": authority,
        "authority_details": {
            "issuer": "test suite",
            "statement": "Synthetic data for deterministic unit tests.",
            "contact": None,
            "signature": None,
        },
        "target": {
            "vendor": "MetaX",
            "product_family": "C500",
            "gpu_models": ["C500"],
            "device_memory_gib": 64,
            "device_count": 2,
            "device_topologies": None,
        },
        "constraints": {
            "coverage": coverage,
            "model_architectures": ["Qwen2ForCausalLM"],
            "quantization_algorithms": ["gptq", "awq"],
            "bits": selected_bits,
            "group_sizes": [128],
            "packing_layouts": ["gptq", "awq"],
            "scale_dtypes": ["float16"],
            "compute_dtypes": None,
            "zero_point_modes": ["asymmetric"],
            "quantization_profiles": [
                {
                    "profile_id": "test-gptq",
                    "quantization_algorithm": "gptq",
                    "model_architectures": ["Qwen2ForCausalLM"],
                    "bits": selected_bits,
                    "group_sizes": [128],
                    "packing_layouts": ["gptq"],
                    "scale_dtypes": ["float16"],
                    "compute_dtypes": None,
                    "zero_point_modes": ["asymmetric"],
                    "parameters": {"desc_act": [False]},
                    "source_ids": [],
                },
                {
                    "profile_id": "test-awq",
                    "quantization_algorithm": "awq",
                    "model_architectures": ["Qwen2ForCausalLM"],
                    "bits": selected_bits,
                    "group_sizes": [128],
                    "packing_layouts": ["awq"],
                    "scale_dtypes": ["float16"],
                    "compute_dtypes": None,
                    "zero_point_modes": ["asymmetric"],
                    "parameters": {"desc_act": [False]},
                    "source_ids": [],
                },
            ],
            "software_components": None,
            "kernel_features": None,
            "known_incompatibilities": None,
            "resource_limits": None,
        },
        "sources": [
            {
                "source_id": "test-source",
                "kind": "verified_test",
                "title": "Synthetic deterministic test fixture",
                "uri": "urn:metax-model-preflight:test-fixture",
                "digest": None,
                "retrieved_at": "2026-07-25T00:00:00Z",
                "notes": "Not production capability evidence.",
            }
        ],
        "lifecycle": {
            "created_at": "2026-07-25T00:00:00Z",
            "updated_at": "2026-07-25T00:00:00Z",
            "valid_from": None,
            "expires_at": None,
            "supersedes": None,
        },
        "notes": [],
        "extensions": {},
    }
