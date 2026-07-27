#!/usr/bin/env python3
"""Validate resources from an installed metax-model-preflight distribution."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from importlib import metadata, resources
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

import metax_model_preflight
from metax_model_preflight import __version__
from metax_model_preflight.benchmark import _lint_report_validator
from metax_model_preflight.checks.tp_contracts import load_static_ruleset
from metax_model_preflight.evaluation import _case_schema_path
from metax_model_preflight.metax.capabilities import (
    _capability_schema_path,
    _capability_validator,
)
from metax_model_preflight.reporting.support import (
    _report_schema_path as _support_report_schema_path,
)
from metax_model_preflight.reporting.validity import (
    _report_schema_path as _validity_report_schema_path,
)
from metax_model_preflight.schema_paths import schema_path

_DISTRIBUTION = "metax-model-preflight"
_SCHEMAS = (
    "capability.schema.json",
    "lint-report.schema.json",
    "regression-case.schema.json",
    "report.schema.json",
)


def _load_schema(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path.name} must contain a JSON object")
    Draft202012Validator.check_schema(payload)
    return payload


def _assert_outside_source(path: Path, source_root: Path | None) -> None:
    if source_root is None:
        return
    try:
        path.resolve().relative_to(source_root)
    except ValueError:
        return
    raise RuntimeError(f"installed resource leaked from source tree: {path}")


def main(argv: list[str] | None = None) -> int:
    """Check version, Schema consumers, and packaged Route B ruleset."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-version")
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args(argv)
    source_root = (
        args.source_root.expanduser().resolve() if args.source_root else None
    )

    distribution = metadata.distribution(_DISTRIBUTION)
    installed_version = distribution.version
    if installed_version != __version__:
        raise RuntimeError(
            "distribution/import version mismatch: "
            f"{installed_version!r} != {__version__!r}"
        )
    if args.expected_version and installed_version != args.expected_version:
        raise RuntimeError(
            f"installed version {installed_version!r} does not match "
            f"{args.expected_version!r}"
        )

    package_file = Path(metax_model_preflight.__file__).resolve()
    _assert_outside_source(package_file, source_root)

    module_version = subprocess.run(
        [sys.executable, "-m", "metax_model_preflight", "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if module_version != installed_version:
        raise RuntimeError(
            f"module CLI version {module_version!r} does not match "
            f"{installed_version!r}"
        )

    console_entrypoints = {
        (item.name, item.value)
        for item in distribution.entry_points
        if item.group == "console_scripts"
    }
    if (
        "metax-model-preflight",
        "metax_model_preflight.cli:main",
    ) not in console_entrypoints:
        raise RuntimeError("console entry point is missing or has the wrong target")

    paths = {name: schema_path(name).resolve() for name in _SCHEMAS}
    schemas = {name: _load_schema(path) for name, path in paths.items()}
    for path in paths.values():
        _assert_outside_source(path, source_root)

    if _case_schema_path().resolve() != paths["regression-case.schema.json"]:
        raise RuntimeError("regression-case Schema consumer resolved another file")
    if _capability_schema_path().resolve() != paths["capability.schema.json"]:
        raise RuntimeError("capability Schema consumer resolved another file")
    if _support_report_schema_path().resolve() != paths["report.schema.json"]:
        raise RuntimeError("support report Schema consumer resolved another file")
    validity_path = _validity_report_schema_path()
    if validity_path is None or validity_path.resolve() != paths["report.schema.json"]:
        raise RuntimeError("validity report Schema consumer resolved another file")

    _lint_report_validator()
    _capability_validator()
    ruleset = load_static_ruleset()
    ruleset_resource = resources.files("metax_model_preflight.data").joinpath(
        "route_b_ruleset.v1.json"
    )
    if not ruleset_resource.is_file():
        raise RuntimeError("packaged Route B ruleset resource is missing")

    records = [
        str(item).replace("\\", "/") for item in distribution.files or ()
    ]
    if not any(item.endswith("/licenses/LICENSE") for item in records):
        raise RuntimeError("distribution license record is missing")
    for name in _SCHEMAS:
        suffix = f"share/metax-model-preflight/schemas/{name}"
        if not any(item.endswith(suffix) for item in records):
            raise RuntimeError(f"distribution record is missing {name}")

    print(
        json.dumps(
            {
                "distribution": _DISTRIBUTION,
                "module": str(package_file),
                "version": installed_version,
                "schemas": {
                    name: {
                        "id": schemas[name].get("$id"),
                        "path": str(path),
                    }
                    for name, path in paths.items()
                },
                "ruleset": {
                    "id": ruleset.ruleset_id,
                    "version": ruleset.version,
                    "sha256": ruleset.sha256,
                },
                "status": "PASS",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
