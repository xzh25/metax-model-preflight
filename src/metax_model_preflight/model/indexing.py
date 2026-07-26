"""Safe checkpoint-index parsing and payload-free state manifests."""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from ..util import read_json, relative_manifest

QUANT_CONFIG_NAMES = (
    "quantize_config.json",
    "quant_config.json",
    "quantization_config.json",
)
UNSUPPORTED_WEIGHT_PATTERNS = ("*.bin", "*.pt", "*.pth")
SAFETENSORS_INDEX_NAME = "model.safetensors.index.json"


class UnsupportedIndexLayoutError(RuntimeError):
    """The checkpoint uses index metadata outside the target loader contract."""


def load_safetensors_index(root: Path) -> tuple[dict[str, Any], set[str]]:
    """Load one safetensors index and reject malformed or escaping shard paths."""

    discovered = sorted(root.glob("*.safetensors.index.json"))
    index_path = root / SAFETENSORS_INDEX_NAME
    if not index_path.is_file():
        if discovered:
            raise UnsupportedIndexLayoutError(
                "only model.safetensors.index.json is covered by the "
                "target loader contract"
            )
        return {}, set()
    index = read_json(index_path)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{index_path} weight_map must be a non-empty object")

    shard_names: set[str] = set()
    for tensor_name, shard_name in weight_map.items():
        if not isinstance(tensor_name, str) or not tensor_name:
            raise ValueError(
                f"{index_path} weight_map has an invalid tensor name"
            )
        if not isinstance(shard_name, str) or not shard_name:
            raise ValueError(
                f"{index_path} weight_map has an invalid shard path"
            )
        posix_path = PurePosixPath(shard_name)
        windows_path = PureWindowsPath(shard_name)
        if (
            "\x00" in shard_name
            or "\\" in shard_name
            or posix_path.is_absolute()
            or windows_path.is_absolute()
            or ".." in posix_path.parts
            or len(posix_path.parts) != 1
            or posix_path.suffix != ".safetensors"
        ):
            raise ValueError(
                f"{index_path} weight_map has an unsafe shard path: "
                f"{shard_name!r}"
            )
        shard_names.add(posix_path.as_posix())

    return {
        "path": index_path.name,
        "metadata": index.get("metadata", {}),
        "tensor_count": len(weight_map),
        "shards": sorted(shard_names),
        "_weight_map": weight_map,
    }, shard_names


def unsupported_weight_paths(root: Path) -> list[Path]:
    """Return unsupported local weight files without opening their payloads."""

    return sorted(
        {
            path
            for pattern in UNSUPPORTED_WEIGHT_PATTERNS
            for path in root.glob(pattern)
            if path.is_file()
        }
    )


def checkpoint_state_manifest(
    root: Path,
    *,
    index: dict[str, Any],
    weight_paths: list[Path],
    unsupported_paths: list[Path],
) -> list[dict[str, Any]]:
    """Build state records while hashing metadata only, never model weights."""

    metadata_paths: list[Path] = []
    for name in ("config.json", *QUANT_CONFIG_NAMES):
        path = root / name
        if path.is_file():
            metadata_paths.append(path)
    if index:
        metadata_paths.append(root / str(index["path"]))

    records = relative_manifest(root, metadata_paths)
    records.extend(
        relative_manifest(
            root,
            [*weight_paths, *unsupported_paths],
            hash_small_files=False,
        )
    )
    return sorted(records, key=lambda item: str(item["path"]))
