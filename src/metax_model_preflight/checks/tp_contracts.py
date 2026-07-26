"""Load and select versioned Route B static-rule contracts.

This module deliberately uses only the standard library.  In particular, it
never imports vLLM: an installed target version is observed separately through
distribution metadata by the lint command.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

from ..util import sha256_json

_RULESET_RESOURCE = "route_b_ruleset.v1.json"
_STABLE_VERSION = re.compile(
    r"^v?(?P<base>[0-9]+\.[0-9]+\.[0-9]+)"
    r"(?:\+[0-9A-Za-z][0-9A-Za-z._-]*)?$"
)


class RulesetContractError(ValueError):
    """The packaged static ruleset is missing or internally inconsistent."""


@dataclass(frozen=True)
class StaticRuleset:
    ruleset_id: str
    version: str
    sha256: str
    stable_rule_ids: tuple[str, ...]
    preview_rule_ids: tuple[str, ...]
    layout_contracts: tuple[dict[str, Any], ...]
    contracts: tuple[dict[str, Any], ...]
    sources: tuple[dict[str, Any], ...]
    raw: dict[str, Any]

    def public_dict(self) -> dict[str, Any]:
        return {
            "id": self.ruleset_id,
            "version": self.version,
            "sha256": self.sha256,
            "stable_rule_ids": list(self.stable_rule_ids),
            "preview_rule_ids": list(self.preview_rule_ids),
            "layout_contract_ids": [
                str(contract["contract_id"])
                for contract in self.layout_contracts
            ],
            "contract_ids": [
                str(contract["contract_id"]) for contract in self.contracts
            ],
        }


@dataclass(frozen=True)
class LayoutContractSelection:
    ruleset: StaticRuleset
    family: str
    architecture: str | None
    model_type: str | None
    contract: dict[str, Any] | None

    @property
    def sources(self) -> list[dict[str, Any]]:
        if self.contract is None:
            return []
        return _selected_sources(self.ruleset, self.contract["source_ids"])


@dataclass(frozen=True)
class TPContractSelection:
    ruleset: StaticRuleset
    requested_version: str | None
    normalized_version: str | None
    family: str
    contract: dict[str, Any] | None

    @property
    def supported_versions(self) -> list[str]:
        return sorted(
            {
                str(version)
                for contract in self.ruleset.contracts
                if self.family in contract["families"]
                for version in contract["target_vllm_versions"]
            }
        )

    @property
    def sources(self) -> list[dict[str, Any]]:
        if self.contract is None:
            return []
        return _selected_sources(self.ruleset, self.contract["source_ids"])


def normalize_stable_version(value: str | None) -> str | None:
    """Return ``X.Y.Z`` for a stable version, accepting only a local suffix."""

    if not isinstance(value, str):
        return None
    match = _STABLE_VERSION.fullmatch(value.strip())
    return match.group("base") if match else None


def _string_list(value: Any, field: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item for item in value)
    ):
        raise RulesetContractError(f"{field} must be a non-empty string list")
    if len(value) != len(set(value)):
        raise RulesetContractError(f"{field} contains duplicate values")
    return tuple(value)


def _selected_sources(
    ruleset: StaticRuleset,
    source_ids: list[str],
) -> list[dict[str, Any]]:
    selected = set(source_ids)
    return [
        {
            "source_id": source["source_id"],
            "title": source["title"],
            "revision": source["revision"],
            "uri": source["uri"],
            "sha256": source["sha256"],
        }
        for source in ruleset.sources
        if source["source_id"] in selected
    ]


def _validate_architecture(
    value: Any,
    *,
    field: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RulesetContractError(f"{field} must be an object")
    _string_list(value.get("architectures"), f"{field}.architectures")
    _string_list(value.get("model_types"), f"{field}.model_types")
    layer_count_field = value.get("layer_count_field")
    if not isinstance(layer_count_field, str) or not layer_count_field:
        raise RulesetContractError(f"{field}.layer_count_field is required")
    max_layer_count = value.get("max_layer_count")
    if (
        not isinstance(max_layer_count, int)
        or isinstance(max_layer_count, bool)
        or not 1 <= max_layer_count <= 4096
    ):
        raise RulesetContractError(
            f"{field}.max_layer_count must be an integer from 1 to 4096"
        )
    return value


def _validate_layout_contract(
    contract: Any,
    *,
    source_ids: set[str],
) -> dict[str, Any]:
    if not isinstance(contract, dict):
        raise RulesetContractError(
            "each checkpoint_layouts entry must be an object"
        )
    contract_id = contract.get("contract_id")
    if not isinstance(contract_id, str) or not contract_id:
        raise RulesetContractError(
            "checkpoint layout contract_id must be a non-empty string"
        )
    families = _string_list(
        contract.get("families"),
        f"{contract_id}.families",
    )
    if not set(families).issubset({"gptq", "awq"}):
        raise RulesetContractError(
            f"{contract_id}.families contains an unknown family"
        )
    _validate_architecture(
        contract.get("architecture"),
        field=f"{contract_id}.architecture",
    )
    templates = _string_list(
        contract.get("required_group_templates"),
        f"{contract_id}.required_group_templates",
    )
    if any(template.count("{layer}") != 1 for template in templates):
        raise RulesetContractError(
            f"{contract_id} group templates need exactly one {{layer}} field"
        )
    format_constraints = contract.get("format_constraints")
    if not isinstance(format_constraints, dict):
        raise RulesetContractError(
            f"{contract_id}.format_constraints must be an object"
        )
    if set(format_constraints) != set(families):
        raise RulesetContractError(
            f"{contract_id}.format_constraints must exactly cover its families"
        )
    supported_tensor_kinds = {"qweight", "qzeros", "scales", "g_idx"}
    for family in families:
        constraint = format_constraints.get(family)
        field = f"{contract_id}.format_constraints.{family}"
        if not isinstance(constraint, dict):
            raise RulesetContractError(f"{field} must be an object")
        allowed_bits = constraint.get("allowed_bits")
        if (
            not isinstance(allowed_bits, list)
            or not allowed_bits
            or any(
                not isinstance(bits, int)
                or isinstance(bits, bool)
                or not 1 <= bits <= 16
                for bits in allowed_bits
            )
            or len(allowed_bits) != len(set(allowed_bits))
        ):
            raise RulesetContractError(
                f"{field}.allowed_bits must be unique integers from 1 to 16"
            )
        required_fields = _string_list(
            constraint.get("required_config_fields"),
            f"{field}.required_config_fields",
        )
        if not {"bits", "group_size"}.issubset(required_fields):
            raise RulesetContractError(
                f"{field} must require bits and group_size"
            )
        field_types = constraint.get("required_config_types")
        if (
            not isinstance(field_types, dict)
            or set(field_types) != set(required_fields)
            or any(
                value not in {"boolean", "integer", "string"}
                for value in field_types.values()
            )
        ):
            raise RulesetContractError(
                f"{field}.required_config_types must type every required field"
            )
        accepted_keys = constraint.get("accepted_config_keys")
        if (
            not isinstance(accepted_keys, dict)
            or set(accepted_keys) != set(required_fields)
        ):
            raise RulesetContractError(
                f"{field}.accepted_config_keys must cover every required field"
            )
        for config_field, keys in accepted_keys.items():
            _string_list(
                keys,
                f"{field}.accepted_config_keys.{config_field}",
            )
        allowed_values = constraint.get("allowed_config_values", {})
        if not isinstance(allowed_values, dict):
            raise RulesetContractError(
                f"{field}.allowed_config_values must be an object"
            )
        if not set(allowed_values).issubset(required_fields):
            raise RulesetContractError(
                f"{field}.allowed_config_values references an unknown field"
            )
        for config_field, values in allowed_values.items():
            if not isinstance(values, list) or not values:
                raise RulesetContractError(
                    f"{field}.allowed_config_values.{config_field} "
                    "must be a non-empty list"
                )
        identity_fields = _string_list(
            constraint.get("family_identity_config_fields"),
            f"{field}.family_identity_config_fields",
        )
        identity_types = constraint.get("family_identity_config_types")
        if (
            not isinstance(identity_types, dict)
            or set(identity_types) != set(identity_fields)
            or any(
                value not in {"boolean", "integer", "string"}
                for value in identity_types.values()
            )
        ):
            raise RulesetContractError(
                f"{field}.family_identity_config_types must type every field"
            )
        identity_keys = constraint.get("family_identity_config_keys")
        if (
            not isinstance(identity_keys, dict)
            or set(identity_keys) != set(identity_fields)
        ):
            raise RulesetContractError(
                f"{field}.family_identity_config_keys must cover every field"
            )
        for config_field, keys in identity_keys.items():
            _string_list(
                keys,
                f"{field}.family_identity_config_keys.{config_field}",
            )
        identity_values = constraint.get(
            "family_identity_allowed_values",
            {},
        )
        if (
            not isinstance(identity_values, dict)
            or not set(identity_values).issubset(identity_fields)
            or any(
                not isinstance(values, list) or not values
                for values in identity_values.values()
            )
        ):
            raise RulesetContractError(
                f"{field}.family_identity_allowed_values is invalid"
            )
        if constraint.get("group_size_modes") != ["positive"]:
            raise RulesetContractError(
                f"{field}.group_size_modes must be ['positive']"
            )
        if constraint.get("embedded_config_source") != (
            "config.json#quantization_config"
        ):
            raise RulesetContractError(
                f"{field}.embedded_config_source is unsupported"
            )
        _string_list(
            constraint.get("fallback_sidecar_filenames"),
            f"{field}.fallback_sidecar_filenames",
        )
        if constraint.get("fallback_requires_exactly_one") is not True:
            raise RulesetContractError(
                f"{field}.fallback_requires_exactly_one must be true"
            )
        required_kinds = _string_list(
            constraint.get("required_tensor_kinds"),
            f"{field}.required_tensor_kinds",
        )
        if (
            not {"qweight", "scales"}.issubset(required_kinds)
            or not set(required_kinds).issubset(supported_tensor_kinds)
        ):
            raise RulesetContractError(
                f"{field}.required_tensor_kinds is unsupported"
            )
        packed_dtype = constraint.get("packed_integer_dtype")
        if packed_dtype != "I32":
            raise RulesetContractError(
                f"{field}.packed_integer_dtype must be I32"
            )
        _string_list(
            constraint.get("allowed_scale_dtypes"),
            f"{field}.allowed_scale_dtypes",
        )
        _string_list(
            constraint.get("allowed_explicit_checkpoint_formats"),
            f"{field}.allowed_explicit_checkpoint_formats",
        )
        unsupported_fields = constraint.get(
            "unsupported_nonempty_config_fields",
            [],
        )
        if unsupported_fields:
            _string_list(
                unsupported_fields,
                f"{field}.unsupported_nonempty_config_fields",
            )
        elif not isinstance(unsupported_fields, list):
            raise RulesetContractError(
                f"{field}.unsupported_nonempty_config_fields must be a list"
            )
    used_sources = _string_list(
        contract.get("source_ids"),
        f"{contract_id}.source_ids",
    )
    missing_sources = sorted(set(used_sources) - source_ids)
    if missing_sources:
        raise RulesetContractError(
            f"{contract_id} references missing source_ids: "
            f"{', '.join(missing_sources)}"
        )
    return contract


def _validate_metax_release_branches(
    value: Any,
    *,
    contract_id: str,
    target_versions: tuple[str, ...],
) -> dict[str, str]:
    field = f"{contract_id}.metax_release_branches"
    if not isinstance(value, list) or not value:
        raise RulesetContractError(f"{field} must be a non-empty list")

    revisions: dict[str, str] = {}
    for branch in value:
        if not isinstance(branch, dict) or set(branch) != {
            "version",
            "revision",
        }:
            raise RulesetContractError(
                f"each {field} entry must contain only version and revision"
            )
        version = branch.get("version")
        revision = branch.get("revision")
        if (
            not isinstance(version, str)
            or normalize_stable_version(version) != version
            or version not in target_versions
        ):
            raise RulesetContractError(
                f"{field} contains an unrecognized target version"
            )
        if version in revisions:
            raise RulesetContractError(
                f"{field} contains duplicate version {version}"
            )
        if (
            not isinstance(revision, str)
            or re.fullmatch(r"[0-9a-f]{40}", revision) is None
        ):
            raise RulesetContractError(
                f"{field}.{version}.revision must be a full Git commit"
            )
        revisions[version] = revision

    if set(revisions) != set(target_versions):
        raise RulesetContractError(
            f"{field} must exactly cover target_vllm_versions"
        )
    return revisions


def _validate_contract(
    contract: Any,
    *,
    sources_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not isinstance(contract, dict):
        raise RulesetContractError("each tp_contracts entry must be an object")
    contract_id = contract.get("contract_id")
    if not isinstance(contract_id, str) or not contract_id:
        raise RulesetContractError("tp contract_id must be a non-empty string")
    families = _string_list(contract.get("families"), f"{contract_id}.families")
    if not set(families).issubset({"gptq", "awq"}):
        raise RulesetContractError(f"{contract_id}.families contains an unknown family")
    versions = _string_list(
        contract.get("target_vllm_versions"),
        f"{contract_id}.target_vllm_versions",
    )
    if any(normalize_stable_version(version) != version for version in versions):
        raise RulesetContractError(
            f"{contract_id}.target_vllm_versions must contain normalized stable versions"
        )
    metax_revisions = _validate_metax_release_branches(
        contract.get("metax_release_branches"),
        contract_id=contract_id,
        target_versions=versions,
    )
    _validate_architecture(
        contract.get("architecture"),
        field=f"{contract_id}.architecture",
    )
    row_parallel = contract.get("row_parallel")
    if not isinstance(row_parallel, dict):
        raise RulesetContractError(f"{contract_id}.row_parallel must be an object")
    if row_parallel.get("input_partition") != "tensor_parallel_size":
        raise RulesetContractError(
            f"{contract_id}.row_parallel.input_partition is unsupported"
        )
    if row_parallel.get("output_partition") != "full":
        raise RulesetContractError(
            f"{contract_id}.row_parallel.output_partition is unsupported"
        )
    row_templates = _string_list(
        row_parallel.get("group_templates"),
        f"{contract_id}.row_parallel.group_templates",
    )
    if any(template.count("{layer}") != 1 for template in row_templates):
        raise RulesetContractError(
            f"{contract_id} row-parallel templates need exactly one {{layer}} field"
        )
    column_parallel = contract.get("column_parallel")
    if not isinstance(column_parallel, dict):
        raise RulesetContractError(
            f"{contract_id}.column_parallel must be an object"
        )
    if column_parallel.get("input_partition") != "full":
        raise RulesetContractError(
            f"{contract_id}.column_parallel.input_partition is unsupported"
        )
    column_templates = _string_list(
        column_parallel.get("group_templates"),
        f"{contract_id}.column_parallel.group_templates",
    )
    if any(template.count("{layer}") != 1 for template in column_templates):
        raise RulesetContractError(
            f"{contract_id} column-parallel templates need exactly one "
            "{layer} field"
        )
    if set(row_templates) & set(column_templates):
        raise RulesetContractError(
            f"{contract_id} row/column parallel templates overlap"
        )
    output_rules = column_parallel.get("output_partition_rules")
    if not isinstance(output_rules, list) or not output_rules:
        raise RulesetContractError(
            f"{contract_id}.column_parallel.output_partition_rules "
            "must be a non-empty list"
        )
    output_templates: list[str] = []
    output_kinds: set[str] = set()
    for rule in output_rules:
        if not isinstance(rule, dict):
            raise RulesetContractError(
                f"{contract_id} column output rule must be an object"
            )
        kind = rule.get("kind")
        if kind not in {"tensor_parallel_size", "qwen_kv_heads"}:
            raise RulesetContractError(
                f"{contract_id} column output partition kind is unsupported"
            )
        if kind in output_kinds:
            raise RulesetContractError(
                f"{contract_id} duplicates a column output partition kind"
            )
        output_kinds.add(kind)
        templates = _string_list(
            rule.get("group_templates"),
            f"{contract_id}.column_parallel.output_partition_rules.{kind}",
        )
        if any(template.count("{layer}") != 1 for template in templates):
            raise RulesetContractError(
                f"{contract_id} column output templates need exactly one "
                "{layer} field"
            )
        output_templates.extend(templates)
    if (
        len(output_templates) != len(set(output_templates))
        or set(output_templates) != set(column_templates)
    ):
        raise RulesetContractError(
            f"{contract_id} column output rules must cover each column "
            "template exactly once"
        )
    topology = contract.get("topology")
    if (
        not isinstance(topology, dict)
        or topology.get("attention_head_expression")
        != "num_attention_heads % tensor_parallel_size == 0"
        or topology.get("kv_partition")
        != (
            "partition KV heads when kv_heads >= TP; otherwise replicate "
            "each KV head across TP / kv_heads ranks"
        )
    ):
        raise RulesetContractError(
            f"{contract_id}.topology is unsupported"
        )
    constraint = contract.get("constraint")
    if not isinstance(constraint, dict):
        raise RulesetContractError(f"{contract_id}.constraint must be an object")
    if constraint.get("kind") != "input_partition_divisible_by_group_size":
        raise RulesetContractError(f"{contract_id} has an unsupported constraint kind")
    if constraint.get("group_size_modes") != ["positive"]:
        raise RulesetContractError(
            f"{contract_id} must explicitly limit this implementation to positive group sizes"
        )
    if constraint.get("packed_storage_bits") != 32:
        raise RulesetContractError(
            f"{contract_id}.constraint.packed_storage_bits must be 32"
        )
    if constraint.get("input_expression") != (
        "input_size_per_partition % group_size == 0"
    ):
        raise RulesetContractError(
            f"{contract_id}.constraint.input_expression is unsupported"
        )
    if constraint.get("output_expression") != (
        "output_size_per_partition % (32 / bits) == 0"
    ):
        raise RulesetContractError(
            f"{contract_id}.constraint.output_expression is unsupported"
        )
    used_sources = _string_list(contract.get("source_ids"), f"{contract_id}.source_ids")
    missing_sources = sorted(set(used_sources) - set(sources_by_id))
    if missing_sources:
        raise RulesetContractError(
            f"{contract_id} references missing source_ids: {', '.join(missing_sources)}"
        )
    used_source_ids = set(used_sources)
    for version, revision in metax_revisions.items():
        for family in families:
            adapter_source_id = (
                f"vllm-metax-{version}-{family}-adapter"
            )
            if adapter_source_id not in used_source_ids:
                raise RulesetContractError(
                    f"{contract_id} must reference {adapter_source_id}"
                )
            if sources_by_id[adapter_source_id]["revision"] != revision:
                raise RulesetContractError(
                    f"{contract_id} MetaX revision does not match "
                    f"{adapter_source_id}"
                )
    return contract


@lru_cache(maxsize=1)
def load_static_ruleset() -> StaticRuleset:
    """Load, validate, and fingerprint the packaged Route B ruleset."""

    try:
        text = (
            resources.files("metax_model_preflight.data")
            .joinpath(_RULESET_RESOURCE)
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ModuleNotFoundError, OSError) as exc:
        raise RulesetContractError(
            f"packaged static ruleset {_RULESET_RESOURCE} is unavailable: {exc}"
        ) from exc
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RulesetContractError(
            f"packaged static ruleset {_RULESET_RESOURCE} is invalid JSON: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise RulesetContractError("packaged static ruleset must be a JSON object")
    if raw.get("schema_version") != "1.0.0":
        raise RulesetContractError("unsupported static ruleset schema_version")
    ruleset_id = raw.get("ruleset_id")
    version = raw.get("ruleset_version")
    if not isinstance(ruleset_id, str) or not ruleset_id:
        raise RulesetContractError("ruleset_id must be a non-empty string")
    if not isinstance(version, str) or not version:
        raise RulesetContractError("ruleset_version must be a non-empty string")
    lifecycle = raw.get("lifecycle")
    if not isinstance(lifecycle, dict):
        raise RulesetContractError("lifecycle must be an object")
    stable = _string_list(
        lifecycle.get("stable_static_rules"),
        "lifecycle.stable_static_rules",
    )
    preview = _string_list(
        lifecycle.get("preview_rules"),
        "lifecycle.preview_rules",
    )
    if set(stable) != {
        "MXPF-WEIGHT-001",
        "MXPF-WEIGHT-002",
        "MXPF-WEIGHT-003",
    }:
        raise RulesetContractError(
            "Route B stable_static_rules must be WEIGHT-001/002/003"
        )
    if set(stable) & set(preview):
        raise RulesetContractError("stable and preview rule IDs overlap")

    source_values = raw.get("sources")
    if not isinstance(source_values, list) or not source_values:
        raise RulesetContractError("sources must be a non-empty list")
    sources: list[dict[str, Any]] = []
    source_ids: set[str] = set()
    for source in source_values:
        if not isinstance(source, dict):
            raise RulesetContractError("each source must be an object")
        required = ("source_id", "title", "revision", "uri")
        if any(not isinstance(source.get(key), str) or not source[key] for key in required):
            raise RulesetContractError(
                "each source needs non-empty source_id/title/revision/uri"
            )
        source_id = source["source_id"]
        if source_id in source_ids:
            raise RulesetContractError(f"duplicate source_id: {source_id}")
        digest = source.get("sha256")
        if digest is not None and (
            not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            raise RulesetContractError(f"{source_id}.sha256 is not a SHA-256 digest")
        source_ids.add(source_id)
        sources.append(source)
    sources_by_id = {
        str(source["source_id"]): source for source in sources
    }

    contract_values = raw.get("tp_contracts")
    if not isinstance(contract_values, list) or not contract_values:
        raise RulesetContractError("tp_contracts must be a non-empty list")
    contracts = [
        _validate_contract(contract, sources_by_id=sources_by_id)
        for contract in contract_values
    ]
    layout_values = raw.get("checkpoint_layouts")
    if not isinstance(layout_values, list) or not layout_values:
        raise RulesetContractError(
            "checkpoint_layouts must be a non-empty list"
        )
    layout_contracts = [
        _validate_layout_contract(contract, source_ids=source_ids)
        for contract in layout_values
    ]
    layout_ids = [contract["contract_id"] for contract in layout_contracts]
    if len(layout_ids) != len(set(layout_ids)):
        raise RulesetContractError("duplicate checkpoint layout contract_id")
    contract_ids = [contract["contract_id"] for contract in contracts]
    if len(contract_ids) != len(set(contract_ids)):
        raise RulesetContractError("duplicate tp contract_id")
    combinations: set[tuple[str, str]] = set()
    for contract in contracts:
        for family in contract["families"]:
            for target in contract["target_vllm_versions"]:
                key = (family, target)
                if key in combinations:
                    raise RulesetContractError(
                        f"multiple TP contracts match {family} / vLLM {target}"
                    )
                combinations.add(key)
    return StaticRuleset(
        ruleset_id=ruleset_id,
        version=version,
        sha256=sha256_json(raw),
        stable_rule_ids=stable,
        preview_rule_ids=preview,
        layout_contracts=tuple(layout_contracts),
        contracts=tuple(contracts),
        sources=tuple(sources),
        raw=raw,
    )


def select_layout_contract(
    *,
    family: str,
    architecture: str | None,
    model_type: str | None,
) -> LayoutContractSelection:
    ruleset = load_static_ruleset()
    matching = [
        contract
        for contract in ruleset.layout_contracts
        if family in contract["families"]
        and architecture in contract["architecture"]["architectures"]
        and model_type in contract["architecture"]["model_types"]
    ]
    if len(matching) > 1:
        raise RulesetContractError(
            "multiple checkpoint layout contracts match the model"
        )
    return LayoutContractSelection(
        ruleset=ruleset,
        family=family,
        architecture=architecture,
        model_type=model_type,
        contract=matching[0] if matching else None,
    )


def select_tp_contract(
    *,
    target_vllm_version: str | None,
    family: str,
) -> TPContractSelection:
    ruleset = load_static_ruleset()
    normalized = normalize_stable_version(target_vllm_version)
    matching = [
        contract
        for contract in ruleset.contracts
        if family in contract["families"]
        and normalized in contract["target_vllm_versions"]
    ]
    return TPContractSelection(
        ruleset=ruleset,
        requested_version=target_vllm_version,
        normalized_version=normalized,
        family=family,
        contract=matching[0] if matching else None,
    )


__all__ = [
    "LayoutContractSelection",
    "RulesetContractError",
    "StaticRuleset",
    "TPContractSelection",
    "load_static_ruleset",
    "normalize_stable_version",
    "select_layout_contract",
    "select_tp_contract",
]
