#!/usr/bin/env python3
"""Generate a sanitized CPU evidence bundle from the synthetic fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from metax_model_preflight.pipeline import DoctorOptions, run_doctor
from metax_model_preflight.reporting.evidence import write_evidence_bundle
from metax_model_preflight.reporting.validity import check_report_validity

_ABSOLUTE_MACHINE_PATH = re.compile(
    r"(?<![A-Za-z0-9])/(?:data|etc|home|opt|root|tmp|usr|var|workspace)"
    r"(?:/[^\s\"'<>]+)+"
)
_CREDENTIAL_TOKEN = re.compile(
    r"\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9_]{20,}|"
    r"hf_[A-Za-z0-9]{16,})\b"
)
_SAMPLE_HOST_ID = "sha256:" + hashlib.sha256(
    b"metax-model-preflight-synthetic-example"
).hexdigest()


def _map_strings(value: Any, replacements: Mapping[str, str]) -> Any:
    if isinstance(value, dict):
        return {str(key): _map_strings(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_map_strings(item, replacements) for item in value]
    if not isinstance(value, str):
        return value
    result = value
    for original, replacement in sorted(
        replacements.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if original:
            result = result.replace(original, replacement)
    return _ABSOLUTE_MACHINE_PATH.sub("<machine-path>", result)


def _strings(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def _sanitize_report(
    report: Mapping[str, Any],
    *,
    model_dir: Path,
    raw_output: Path,
) -> dict[str, Any]:
    current_host = platform.node()
    replacements = {
        str(model_dir): "synthetic-model",
        str(raw_output): "sample-report",
        current_host: "synthetic-host",
    }
    public = _map_strings(deepcopy(dict(report)), replacements)
    public["request"]["model_input"] = "synthetic-model"
    public["model"]["source"] = "synthetic-model"
    public["environment"]["host_id"] = _SAMPLE_HOST_ID
    public["tool"]["build_revision"] = None
    aliases = public.get("extensions", {}).get("rule_id_aliases", {})
    public["extensions"] = {
        "rule_id_aliases": aliases,
        "sample": {
            "fixture": "synthetic-model (generated, not committed)",
            "kind": "cpu-static-synthetic",
            "model_weights_in_bundle": False,
            "runtime_executed": False,
        },
    }
    return public


def _assert_sanitized(report: Mapping[str, Any], *, forbidden: list[str]) -> None:
    for value in _strings(report):
        if any(item and item in value for item in forbidden):
            raise ValueError("sample report still contains a machine-specific value")
        if _ABSOLUTE_MACHINE_PATH.search(value):
            raise ValueError(f"sample report contains an absolute machine path: {value}")
        if _CREDENTIAL_TOKEN.search(value):
            raise ValueError("sample report contains a credential-shaped token")


def _read_tensor_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("tensor manifest entries must be JSON objects")
            records.append(value)
    return records


def generate_sample_bundle(model_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Run the real CPU pipeline, publish a sanitized bundle, and verify it."""

    model_dir = model_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not model_dir.is_dir():
        raise ValueError(f"synthetic model directory does not exist: {model_dir}")
    if output_dir == Path("/") or output_dir == Path.home():
        raise ValueError(f"refusing a broad output directory: {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"output path is not a directory: {output_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    original_cwd = Path.cwd()
    try:
        os.chdir(model_dir.parent)
        with tempfile.TemporaryDirectory(prefix="mxpf-sample-raw-") as temporary:
            raw_output = Path(temporary) / "evidence"
            result = run_doctor(
                DoctorOptions(
                    model=model_dir.name,
                    output_dir=raw_output,
                    probe_hardware=False,
                    run_runtime=False,
                )
            )
            report = _sanitize_report(
                result.report,
                model_dir=model_dir,
                raw_output=raw_output,
            )
            _assert_sanitized(
                report,
                forbidden=[
                    str(model_dir),
                    str(output_dir),
                    str(raw_output),
                    str(Path.home()),
                    platform.node(),
                ],
            )
            tensor_manifest = _read_tensor_manifest(
                raw_output / "tensor-manifest.jsonl"
            )
            bundle = write_evidence_bundle(
                output_dir,
                report,
                tensor_manifest=tensor_manifest,
            )
    finally:
        os.chdir(original_cwd)

    validation = check_report_validity(
        output_dir / "report.json",
        model_root=model_dir,
    )
    if validation["status"] != "VALID":
        raise RuntimeError(
            "generated sample bundle did not self-validate: "
            + json.dumps(validation, ensure_ascii=False, sort_keys=True)
        )
    return {"bundle": bundle, "validation": validation}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate and verify a sanitized synthetic evidence bundle."
    )
    parser.add_argument("model", type=Path, help="generated synthetic model directory")
    parser.add_argument("output", type=Path, help="new evidence bundle directory")
    args = parser.parse_args()
    try:
        result = generate_sample_bundle(args.model, args.output)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(result["bundle"]["directory"])
    print("check-report: VALID")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
