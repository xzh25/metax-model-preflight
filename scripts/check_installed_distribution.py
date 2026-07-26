#!/usr/bin/env python3
"""Validate resources from an installed metax-model-preflight distribution."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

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


def main() -> int:
    """Check version, Schema consumers, and packaged Route B ruleset."""

    installed_version = version(_DISTRIBUTION)
    if installed_version != __version__:
        raise RuntimeError(
            "distribution/import version mismatch: "
            f"{installed_version!r} != {__version__!r}"
        )

    paths = {name: schema_path(name).resolve() for name in _SCHEMAS}
    schemas = {name: _load_schema(path) for name, path in paths.items()}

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

    print(
        json.dumps(
            {
                "distribution": _DISTRIBUTION,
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
