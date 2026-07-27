#!/usr/bin/env python3
"""Create a tiny, dependency-free GPTQ-like model fixture."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path

FIXTURE_MTIME_NS = 1_700_000_000_000_000_000
MINIMAL_TENSORS = {
    "model.layers.0.self_attn.q_proj.qweight": ("I32", [16, 64]),
    "model.layers.0.self_attn.q_proj.qzeros": ("I32", [1, 8]),
    "model.layers.0.self_attn.q_proj.scales": ("F16", [1, 64]),
}


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]],
) -> None:
    widths = {"I16": 2, "I32": 4, "I64": 8, "F16": 2}
    header: dict[str, object] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        size = math.prod(shape) * widths[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))


def _route_b_fixture(
    *,
    profile: str,
    family: str,
    bits: int,
    packed_dtype: str,
    include_qzeros: bool,
    canonical_suffixes: bool,
) -> tuple[dict[str, object], dict[str, tuple[str, list[int]]]]:
    if profile not in {"clean", "group-incompatible", "tp2-incompatible"}:
        raise ValueError(f"unknown Route B fixture profile: {profile}")
    if family not in {"gptq", "awq"}:
        raise ValueError(f"unknown Route B fixture family: {family}")
    hidden_size = 384 if profile == "tp2-incompatible" else 512
    intermediate_size = 576 if profile == "group-incompatible" else 512
    pack_factor = 32 // bits
    group_size = 128
    config: dict[str, object] = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": hidden_size // 128,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "num_hidden_layers": 1,
        "quantization_config": {
            "quant_method": family,
            "bits": bits,
            "group_size": group_size,
            "zero_point": True,
            "desc_act": False,
            "checkpoint_format": family,
            "scale_dtype": "float16",
            **({"version": "GEMM"} if family == "awq" else {}),
        },
    }
    attention_width = int(config["num_attention_heads"]) * int(config["head_dim"])
    key_value_width = int(config["num_key_value_heads"]) * int(config["head_dim"])
    dimensions = {
        "model.layers.0.self_attn.q_proj": (hidden_size, attention_width),
        "model.layers.0.self_attn.k_proj": (hidden_size, key_value_width),
        "model.layers.0.self_attn.v_proj": (hidden_size, key_value_width),
        "model.layers.0.self_attn.o_proj": (attention_width, hidden_size),
        "model.layers.0.mlp.gate_proj": (hidden_size, intermediate_size),
        "model.layers.0.mlp.up_proj": (hidden_size, intermediate_size),
        "model.layers.0.mlp.down_proj": (intermediate_size, hidden_size),
    }
    tensors: dict[str, tuple[str, list[int]]] = {}
    for prefix, (input_features, output_features) in dimensions.items():
        groups = math.ceil(input_features / group_size)
        qweight_shape = (
            [input_features // pack_factor, output_features]
            if family == "gptq"
            else [input_features, output_features // pack_factor]
        )
        qweight_suffix = "qweight" if canonical_suffixes else "weight_packed"
        qzeros_suffix = "qzeros" if canonical_suffixes else "qzero"
        scales_suffix = "scales" if canonical_suffixes else "scale"
        tensors[f"{prefix}.{qweight_suffix}"] = (
            packed_dtype,
            qweight_shape,
        )
        if include_qzeros:
            tensors[f"{prefix}.{qzeros_suffix}"] = (
                packed_dtype,
                [groups, output_features // pack_factor],
            )
        tensors[f"{prefix}.{scales_suffix}"] = (
            "F16",
            [groups, output_features],
        )
    return config, tensors


def create_fixture(
    output: Path,
    *,
    profile: str = "minimal",
    family: str = "gptq",
    bits: int = 4,
    packed_dtype: str = "I32",
    include_qzeros: bool = True,
    canonical_suffixes: bool = True,
) -> Path:
    """Create a deterministic, synthetic checkpoint and return its directory."""

    output = output.expanduser().resolve()
    if output == Path("/") or output == Path.home():
        raise ValueError(f"refusing a broad output directory: {output}")
    if output.exists() and not output.is_dir():
        raise ValueError(f"output path is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")

    output.mkdir(parents=True, exist_ok=True)
    if profile == "minimal":
        if (
            family != "gptq"
            or bits != 4
            or packed_dtype != "I32"
            or not include_qzeros
            or not canonical_suffixes
        ):
            raise ValueError(
                "the legacy minimal profile only supports its default GPTQ layout"
            )
        config: dict[str, object] = {
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "quantization_config": {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "zero_point": True,
                "desc_act": False,
                "checkpoint_format": "gptq",
                "scale_dtype": "float16",
            },
        }
        tensors = MINIMAL_TENSORS
    else:
        config, tensors = _route_b_fixture(
            profile=profile,
            family=family,
            bits=bits,
            packed_dtype=packed_dtype,
            include_qzeros=include_qzeros,
            canonical_suffixes=canonical_suffixes,
        )
    config_path = output / "config.json"
    weights_path = output / "model.safetensors"
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_safetensors(weights_path, tensors)
    for path in (config_path, weights_path):
        os.utime(path, ns=(FIXTURE_MTIME_NS, FIXTURE_MTIME_NS))
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--profile",
        choices=("minimal", "clean", "group-incompatible", "tp2-incompatible"),
        default="minimal",
    )
    parser.add_argument("--family", choices=("gptq", "awq"), default="gptq")
    args = parser.parse_args()
    try:
        output = create_fixture(
            args.output,
            profile=args.profile,
            family=args.family,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
