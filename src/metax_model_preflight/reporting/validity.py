"""Recompute evidence keys and explain exactly why an old report is stale."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from .. import __version__
from ..checks.tp_contracts import RulesetContractError, load_static_ruleset
from ..metax.capabilities import load_capabilities
from ..metax.environment import collect_environment
from ..model.indexing import (
    UnsupportedIndexLayoutError,
    checkpoint_state_manifest,
    load_safetensors_index,
    unsupported_weight_paths,
)
from ..schema_paths import SchemaResourceError, schema_path
from ..util import sha256_file, sha256_json
from .schema_adapter import environment_fingerprints

_LEGACY_RULE_CATALOG_VERSION = "2026.07.3"


def _bound_rule_catalog_version() -> str:
    try:
        ruleset = load_static_ruleset()
    except RulesetContractError:
        return f"{_LEGACY_RULE_CATALOG_VERSION}+route-b-unavailable"
    return (
        f"{_LEGACY_RULE_CATALOG_VERSION}+route-b-"
        f"{ruleset.version}.sha256.{ruleset.sha256}"
    )


RULE_CATALOG_VERSION = _bound_rule_catalog_version()
_SHA256 = re.compile(r"^[A-Fa-f0-9]{64}$")


def quick_model_state_fingerprint(root: Path) -> str | None:
    """Fingerprint metadata and file state without reading model payloads.

    An invalid or unsafe safetensors index makes the fingerprint untrustworthy,
    so callers receive ``None`` and preserve ``UNKNOWN`` validity semantics.
    """

    try:
        index, indexed_shards = load_safetensors_index(root)
        disk_shards = {
            path.relative_to(root).as_posix()
            for path in root.glob("*.safetensors")
        }
        shard_names = indexed_shards or disk_shards
        weight_paths = [
            root / name
            for name in sorted(shard_names)
            if (root / name).is_file()
        ]
        manifest = checkpoint_state_manifest(
            root,
            index={key: value for key, value in index.items() if key != "_weight_map"},
            weight_paths=weight_paths,
            unsupported_paths=unsupported_weight_paths(root),
        )
    except (
        OSError,
        UnicodeError,
        UnsupportedIndexLayoutError,
        ValueError,
    ):
        return None
    return sha256_json(manifest)


def validity_keys(
    *,
    model_root: Path | None,
    environment: dict[str, Any],
    capability_fingerprint: str | None,
) -> dict[str, Any]:
    return {
        "model_state": (
            quick_model_state_fingerprint(model_root)
            if model_root is not None and model_root.is_dir()
            else None
        ),
        "environment": environment.get("fingerprint"),
        "capability": capability_fingerprint,
        "tool_version": __version__,
        "rule_catalog_version": RULE_CATALOG_VERSION,
    }


def make_validity(keys: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": (
            "VALID"
            if all(value is not None for value in keys.values())
            else "UNKNOWN"
        ),
        "keys": keys,
        "fingerprint": sha256_json(keys),
        "invalidated_by": [
            "model files or revision",
            "GPU model or memory",
            "driver or MACA",
            "PyTorch, vLLM, vLLM-MetaX, or mcoplib",
            "capability manifest",
            "preflight tool or rule catalog",
        ],
    }


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _digest(value: str | None) -> dict[str, str] | None:
    if value is None:
        return None
    return {"algorithm": "sha256", "value": value}


def _normalize_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        algorithm = value.get("algorithm")
        digest_value = value.get("value")
        if algorithm is not None and digest_value is not None:
            return {
                "algorithm": str(algorithm).lower(),
                "value": str(digest_value).lower(),
            }
    return value


def _path_candidates(value: Any, *, report_path: Path) -> list[Path]:
    if not isinstance(value, str) or not value:
        return []
    path = Path(value).expanduser()
    if path.is_absolute():
        return [path]
    return [path, report_path.parent / path]


def _model_root_from_report(
    report: Mapping[str, Any],
    *,
    report_path: Path,
) -> Path | None:
    model = _mapping(report.get("model"))
    candidates: list[Path] = []
    source = model.get("source")
    if isinstance(source, Mapping):
        candidates.extend(_path_candidates(source.get("root"), report_path=report_path))
    elif model.get("source_kind") == "local":
        candidates.extend(_path_candidates(source, report_path=report_path))

    extensions = _mapping(report.get("extensions"))
    internal = _mapping(extensions.get("internal"))
    internal_model = _mapping(internal.get("model"))
    internal_source = _mapping(internal_model.get("source"))
    candidates.extend(
        _path_candidates(internal_source.get("root"), report_path=report_path)
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    return candidates[0] if candidates else None


def _report_requested_hardware_probe(report: Mapping[str, Any]) -> bool:
    request = _mapping(report.get("request"))
    options = _mapping(request.get("options"))
    extensions = _mapping(report.get("extensions"))
    internal = _mapping(extensions.get("internal"))
    internal_request = _mapping(internal.get("request"))
    return any(
        value is True
        for value in (
            options.get("probe_hardware"),
            request.get("probe_hardware"),
            internal_request.get("probe_hardware"),
        )
    )


def _capability_path_from_report(
    report: Mapping[str, Any],
    *,
    report_path: Path,
) -> tuple[Path | None, bool]:
    capability = _mapping(report.get("capability"))
    extensions = _mapping(report.get("extensions"))
    internal = _mapping(extensions.get("internal"))
    internal_capability = _mapping(internal.get("capability"))
    # Prefer the live source when it still exists so a changed capability
    # manifest invalidates the old report automatically.  The bundled snapshot
    # is the portable fallback after the evidence directory moves hosts.
    values = [
        capability.get("source_path"),
        internal_capability.get("source_path"),
        capability.get("snapshot_artifact"),
        internal_capability.get("snapshot_artifact"),
    ]

    candidates = [
        candidate
        for value in values
        for candidate in _path_candidates(value, report_path=report_path)
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve(), True
    return (candidates[0], True) if candidates else (None, False)


def _report_schema_path() -> Path | None:
    try:
        return schema_path("report.schema.json")
    except SchemaResourceError:
        return None


def _public_schema_errors(report: Mapping[str, Any]) -> list[str]:
    if not report.get("$schema"):
        return []
    schema_path = _report_schema_path()
    if schema_path is None:
        return ["bundled report.schema.json is unavailable"]
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        validator = Draft202012Validator(
            schema,
            format_checker=FormatChecker(),
        )
    except Exception as exc:
        return [f"cannot load bundled report schema: {type(exc).__name__}: {exc}"]
    errors = sorted(
        validator.iter_errors(report),
        key=lambda error: tuple(str(item) for item in error.absolute_path),
    )
    return [
        (
            f"{'/'.join(str(item) for item in error.absolute_path) or '<root>'}: "
            f"{error.message}"
        )
        for error in errors
    ]


def _bundle_integrity_errors(report_path: Path) -> list[str]:
    directory = report_path.parent.resolve()
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return ["sibling manifest.json is missing"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"manifest.json is unreadable: {type(exc).__name__}: {exc}"]
    if not isinstance(manifest, Mapping):
        return ["manifest.json must contain an object"]

    errors: list[str] = []
    if manifest.get("complete") is not True:
        errors.append("manifest.json does not mark the bundle complete")
    files = manifest.get("files")
    if not isinstance(files, list):
        return [*errors, "manifest.json files must be an array"]

    seen: set[str] = set()
    report_relative: str | None = None
    try:
        report_relative = report_path.resolve().relative_to(directory).as_posix()
    except ValueError:
        errors.append("report path escapes its evidence directory")

    for index, raw_item in enumerate(files):
        if not isinstance(raw_item, Mapping):
            errors.append(f"manifest files[{index}] must be an object")
            continue
        relative = raw_item.get("path")
        if not isinstance(relative, str) or not relative:
            errors.append(f"manifest files[{index}].path is invalid")
            continue
        if relative in seen:
            errors.append(f"manifest contains duplicate path: {relative}")
            continue
        seen.add(relative)
        candidate = (directory / relative).resolve()
        try:
            candidate.relative_to(directory)
        except ValueError:
            errors.append(f"manifest path escapes the evidence directory: {relative}")
            continue
        if not candidate.is_file():
            errors.append(f"manifest artifact is missing: {relative}")
            continue

        expected_size = raw_item.get("size")
        if not isinstance(expected_size, int) or isinstance(expected_size, bool):
            errors.append(f"manifest size is invalid: {relative}")
        elif candidate.stat().st_size != expected_size:
            errors.append(f"manifest size mismatch: {relative}")
        expected_digest = raw_item.get("sha256")
        if not isinstance(expected_digest, str) or not _SHA256.fullmatch(
            expected_digest
        ):
            errors.append(f"manifest sha256 is invalid: {relative}")
        elif sha256_file(candidate) != expected_digest.lower():
            errors.append(f"manifest sha256 mismatch: {relative}")

    if report_relative is not None and report_relative not in seen:
        errors.append(f"report is not listed in manifest.json: {report_relative}")
    return errors


def _compare_inputs(
    stored: Mapping[str, Any],
    current: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    changes: list[dict[str, Any]] = []
    unverifiable: list[str] = []
    for key in sorted(set(stored) | set(current)):
        stored_value = stored.get(key)
        current_value = current.get(key)
        if stored_value is None or current_value is None:
            unverifiable.append(key)
        elif _normalize_value(stored_value) != _normalize_value(current_value):
            changes.append(
                {
                    "key": key,
                    "stored": stored_value,
                    "current": current_value,
                }
            )
    return changes, unverifiable


def check_report_validity(
    report_path: Path,
    *,
    model_root: Path | None = None,
    capability_path: Path | None = None,
    probe_hardware: bool = False,
) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, Mapping):
        raise ValueError(f"{report_path} must contain a JSON object")
    schema_errors = _public_schema_errors(report)
    integrity_errors = _bundle_integrity_errors(report_path)
    validity = _mapping(report.get("validity"))
    public_inputs = _mapping(validity.get("staleness_inputs"))
    report_format = "public" if public_inputs else "legacy"

    if model_root is None:
        model_root = _model_root_from_report(report, report_path=report_path)
    elif model_root.is_dir():
        model_root = model_root.expanduser().resolve()

    if capability_path is not None:
        capability_fingerprint = load_capabilities(capability_path).fingerprint
    else:
        stored_capability_path, reference_declared = _capability_path_from_report(
            report,
            report_path=report_path,
        )
        if stored_capability_path is not None and stored_capability_path.is_file():
            capability_fingerprint = load_capabilities(
                stored_capability_path
            ).fingerprint
        elif reference_declared:
            capability_fingerprint = None
        else:
            capability_fingerprint = load_capabilities(None).fingerprint

    environment = collect_environment(probe_hardware=probe_hardware)
    stored_hardware_probe = _report_requested_hardware_probe(report)
    hardware_evidence_missing = stored_hardware_probe and not probe_hardware
    if report_format == "public":
        model_fingerprint = (
            quick_model_state_fingerprint(model_root)
            if model_root is not None and model_root.is_dir()
            else None
        )
        hardware_fingerprint, software_fingerprint = environment_fingerprints(
            environment
        )
        stored = public_inputs
        current: dict[str, Any] = {
            "model_fingerprint": _digest(model_fingerprint),
            "hardware_fingerprint": (
                None
                if hardware_evidence_missing
                else _digest(hardware_fingerprint)
            ),
            "software_fingerprint": _digest(software_fingerprint),
            "capability_digest": _digest(capability_fingerprint),
            "ruleset_version": RULE_CATALOG_VERSION,
            "tool_version": __version__,
        }
    else:
        stored = _mapping(validity.get("keys"))
        current = validity_keys(
            model_root=model_root,
            environment=environment,
            capability_fingerprint=capability_fingerprint,
        )
        if hardware_evidence_missing:
            # Legacy reports combine hardware and software into one environment
            # key, so a no-probe comparison cannot safely distinguish change.
            current["environment"] = None

    changes, unverifiable = _compare_inputs(stored, current)
    if schema_errors or integrity_errors:
        status = "UNKNOWN"
    elif changes:
        status = "STALE"
    elif unverifiable:
        status = "UNKNOWN"
    else:
        status = "VALID"

    stored_fingerprint = validity.get("fingerprint")
    if stored_fingerprint is None and stored:
        stored_fingerprint = sha256_json(stored)
    return {
        "status": status,
        "format": report_format,
        "report": str(report_path),
        "changes": changes,
        "unverifiable": unverifiable,
        "schema_errors": schema_errors,
        "integrity_errors": integrity_errors,
        "hardware_probe_required": hardware_evidence_missing,
        "stored_fingerprint": stored_fingerprint,
        "current_fingerprint": sha256_json(current),
        "current_keys": current,
    }
