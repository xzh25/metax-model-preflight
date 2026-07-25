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
TENSORS = {
    "model.layers.0.self_attn.q_proj.qweight": ("I32", [16, 64]),
    "model.layers.0.self_attn.q_proj.qzeros": ("I32", [1, 8]),
    "model.layers.0.self_attn.q_proj.scales": ("F16", [1, 64]),
}


def _write_safetensors(path: Path) -> None:
    widths = {"I32": 4, "F16": 2}
    header: dict[str, object] = {}
    offset = 0
    for name, (dtype, shape) in TENSORS.items():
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


def create_fixture(output: Path) -> Path:
    """Create a deterministic, synthetic checkpoint and return its directory."""

    output = output.expanduser().resolve()
    if output == Path("/") or output == Path.home():
        raise ValueError(f"refusing a broad output directory: {output}")
    if output.exists() and not output.is_dir():
        raise ValueError(f"output path is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")

    output.mkdir(parents=True, exist_ok=True)
    config = {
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
    config_path = output / "config.json"
    weights_path = output / "model.safetensors"
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_safetensors(weights_path)
    for path in (config_path, weights_path):
        os.utime(path, ns=(FIXTURE_MTIME_NS, FIXTURE_MTIME_NS))
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        output = create_fixture(args.output)
    except ValueError as exc:
        parser.error(str(exc))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
