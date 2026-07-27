"""Locate versioned JSON Schemas in a checkout or installed distribution."""

from __future__ import annotations

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, files
from pathlib import Path

_DISTRIBUTION = "metax-model-preflight"
_SCHEMA_NAMES = frozenset(
    {
        "capability.schema.json",
        "lint-report.schema.json",
        "regression-case.schema.json",
        "report.schema.json",
    }
)


class SchemaResourceError(FileNotFoundError):
    """A required Schema was not shipped with the source or distribution."""


@lru_cache(maxsize=len(_SCHEMA_NAMES))
def schema_path(name: str) -> Path:
    """Return one trusted project Schema path without assuming an install scheme."""

    if name not in _SCHEMA_NAMES:
        raise ValueError(f"unknown project Schema name: {name!r}")

    source_tree = Path(__file__).resolve().parents[2] / "schemas" / name
    if source_tree.is_file():
        return source_tree

    try:
        installed_files = files(_DISTRIBUTION) or ()
    except PackageNotFoundError:
        installed_files = ()
    expected_suffix = f"share/metax-model-preflight/schemas/{name}"
    for item in installed_files:
        relative = str(item).replace("\\", "/")
        if relative != expected_suffix and not relative.endswith(
            f"/{expected_suffix}"
        ):
            continue
        candidate = Path(item.locate())
        if candidate.is_file():
            return candidate

    raise SchemaResourceError(
        f"the {_DISTRIBUTION} distribution is missing {name}"
    )


__all__ = ["SchemaResourceError", "schema_path"]
