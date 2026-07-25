"""Capability manifest loading with conservative trust semantics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, files
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from ..errors import CapabilityError
from ..util import read_json, sha256_json

_AUTHORITATIVE = {"official", "verified"}
_OFFICIAL_SOURCE_KINDS = {"vendor_manifest", "vendor_document"}
_VERIFIED_SOURCE_KINDS = {
    *_OFFICIAL_SOURCE_KINDS,
    "verified_test",
    "runtime_observation",
    "historical_case",
}
_CAPABILITY_SCHEMA_NAME = "capability.schema.json"
_SUPPORTED_SCHEMA_VERSION = "1.0.0"


def _capability_schema_path() -> Path:
    source_tree = Path(__file__).resolve().parents[3] / "schemas" / _CAPABILITY_SCHEMA_NAME
    if source_tree.is_file():
        return source_tree

    try:
        installed_files = files("metax-model-preflight") or ()
    except PackageNotFoundError:
        installed_files = ()
    for item in installed_files:
        if item.name != _CAPABILITY_SCHEMA_NAME:
            continue
        candidate = Path(item.locate())
        if candidate.is_file():
            return candidate
    raise CapabilityError(
        "the installed package is missing capability.schema.json",
        suggestion="Reinstall metax-model-preflight from a complete wheel or source tree.",
    )


@lru_cache(maxsize=1)
def _capability_validator() -> Draft202012Validator:
    schema_path = _capability_schema_path()
    try:
        schema = read_json(schema_path)
        Draft202012Validator.check_schema(schema)
    except (OSError, ValueError) as exc:
        raise CapabilityError(
            f"cannot load capability schema {schema_path}: {exc}",
            suggestion="Reinstall metax-model-preflight from a complete package.",
        ) from exc
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _validate_capability(raw: dict[str, Any]) -> None:
    schema_version = raw.get("schema_version")
    if schema_version is None:
        raise CapabilityError("capability manifest is missing schema_version")
    if schema_version != _SUPPORTED_SCHEMA_VERSION:
        raise CapabilityError(
            f"unsupported capability schema_version: {schema_version!r}",
            suggestion=f"Use capability schema_version {_SUPPORTED_SCHEMA_VERSION}.",
        )

    errors = sorted(
        _capability_validator().iter_errors(raw),
        key=lambda error: tuple(str(item) for item in error.absolute_path),
    )
    if not errors:
        return
    error = errors[0]
    location = "/".join(str(item) for item in error.absolute_path) or "<root>"
    raise CapabilityError(
        f"capability manifest violates {_CAPABILITY_SCHEMA_NAME} at {location}: "
        f"{error.message}",
        suggestion="Validate the manifest against the shipped schema before using it.",
    )


@dataclass(frozen=True)
class CapabilityProfile:
    raw: dict[str, Any]
    source_path: Path | None
    profile_id: str
    schema_version: str
    authority_level: str
    fingerprint: str

    @property
    def is_authoritative(self) -> bool:
        return bool(self.authority_assessment["authoritative"])

    @property
    def authority_assessment(self) -> dict[str, Any]:
        """Return the effective trust decision, separate from the declared label.

        ``authority`` in a manifest is a producer assertion, not a trust root.
        An official/verified label is eligible for decisions only while its
        lifecycle is current and it carries minimally auditable provenance.
        Detached signatures remain optional; this loader does not pretend to
        perform cryptographic identity verification.
        """

        declared = self.authority_level.lower()
        details = self.raw.get("authority_details")
        details = details if isinstance(details, Mapping) else {}
        reasons: list[str] = []

        if declared not in _AUTHORITATIVE:
            reasons.append(f"declared authority {declared!r} is not authoritative")

        issuer = details.get("issuer")
        if not isinstance(issuer, str) or not issuer.strip():
            reasons.append("authority_details.issuer is missing")
        statement = details.get("statement")
        if not isinstance(statement, str) or not statement.strip():
            reasons.append("authority_details.statement is missing")

        auditable_source_ids = _auditable_source_ids(self.raw, declared)
        if declared in _AUTHORITATIVE and not auditable_source_ids:
            reasons.append(
                f"no auditable source is eligible for declared authority {declared!r}"
            )

        lifecycle = _lifecycle_assessment(self.raw)
        if lifecycle["status"] != "current":
            reasons.append(str(lifecycle["reason"]))

        return {
            "declared_authority": declared,
            "authoritative": not reasons,
            "issuer": issuer if isinstance(issuer, str) else None,
            "statement": statement if isinstance(statement, str) else None,
            "signature_present": bool(details.get("signature")),
            "auditable_source_ids": auditable_source_ids,
            "lifecycle": lifecycle,
            "reasons": reasons,
        }

    @property
    def is_missing(self) -> bool:
        return not bool(self.raw)

    def quantization(
        self,
        family: str,
        *,
        facts: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        constraints = self.constraints()
        profiles = constraints.get("quantization_profiles")
        if isinstance(profiles, list):
            selected = [
                item
                for item in profiles
                if isinstance(item, dict)
                and _normalize(item.get("quantization_algorithm")) == _normalize(family)
            ]
            compatible = (
                [
                    item
                    for item in selected
                    if _profile_matches_facts(item, facts)
                ]
                if facts is not None
                else selected
            )
            matched = (
                [
                    item
                    for item in compatible
                    if _profile_proves_facts(item, facts)
                ]
                if facts is not None
                else selected
            )
            result: dict[str, Any] = {
                "enabled": bool(selected),
                "_uses_quantization_profiles": True,
                "_combination_compatible": bool(compatible),
                "_combination_matched": bool(matched),
                "_profiles": matched,
                "_profile_ids": [
                    str(item.get("profile_id")) for item in matched
                ],
                "_candidate_profile_ids": [
                    str(item.get("profile_id")) for item in selected
                ],
                "_compatible_profile_ids": [
                    str(item.get("profile_id")) for item in compatible
                ],
                "_context_profile_ids": {},
                "_coverage": self.coverage("quantization_profiles"),
                "_coverage_by_field": {
                    field: self.coverage("quantization_profiles")
                    for field in (
                        "bits",
                        "group_sizes",
                        "packing_layouts",
                        "scale_dtypes",
                        "compute_dtypes",
                        "zero_point_modes",
                        "desc_act",
                    )
                },
            }
            for field in (
                "model_architectures",
                "bits",
                "group_sizes",
                "packing_layouts",
                "scale_dtypes",
                "compute_dtypes",
                "zero_point_modes",
            ):
                contextual = [
                    item
                    for item in selected
                    if _profile_matches_facts(
                        item,
                        facts or {},
                        ignored_field=field,
                    )
                ]
                result[field] = _merge_profile_values(contextual, field)
                result["_context_profile_ids"][field] = [
                    str(item.get("profile_id")) for item in contextual
                ]
            desc_act_context = [
                item
                for item in selected
                if _profile_matches_facts(
                    item,
                    facts or {},
                    ignored_field="desc_act",
                )
            ]
            result["desc_act"] = _merge_profile_parameter(
                desc_act_context,
                "desc_act",
            )
            result["_context_profile_ids"]["desc_act"] = [
                str(item.get("profile_id")) for item in desc_act_context
            ]
            return result

        algorithms = constraints.get("quantization_algorithms")
        if algorithms is not None:
            enabled = any(_normalize(item) == _normalize(family) for item in algorithms)
            return {
                "enabled": enabled,
                "bits": constraints.get("bits"),
                "group_sizes": constraints.get("group_sizes"),
                "packing_layouts": constraints.get("packing_layouts"),
                "scale_dtypes": constraints.get("scale_dtypes"),
                "compute_dtypes": constraints.get("compute_dtypes"),
                "zero_point_modes": constraints.get("zero_point_modes"),
                "desc_act": None,
                "_profiles": [],
                "_profile_ids": [],
                "_coverage": self.coverage("quantization_algorithms"),
                "_coverage_by_field": {
                    "bits": self.coverage("bits"),
                    "group_sizes": self.coverage("group_sizes"),
                    "packing_layouts": self.coverage("packing_layouts"),
                    "scale_dtypes": self.coverage("scale_dtypes"),
                    "compute_dtypes": self.coverage("compute_dtypes"),
                    "zero_point_modes": self.coverage("zero_point_modes"),
                    "desc_act": "unknown",
                },
            }

        # Backwards-compatible support for early development manifests.
        section = self.raw.get("quantization")
        if not isinstance(section, dict):
            return None
        value = section.get(family)
        if value is None:
            # Allow a future schema to call the map "algorithms".
            algorithms = section.get("algorithms")
            if isinstance(algorithms, dict):
                value = algorithms.get(family)
        return value if isinstance(value, dict) else None

    def architectures(self) -> list[str] | None:
        value = self.constraints().get("model_architectures")
        if value is None:
            value = self.raw.get("architectures")
        if value is None:
            model = self.raw.get("model")
            if isinstance(model, dict):
                value = model.get("architectures")
        if value is None:
            return None
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise CapabilityError("capability architectures must be null or a string array")
        return value

    def constraints(self) -> dict[str, Any]:
        value = self.raw.get("constraints")
        return value if isinstance(value, dict) else {}

    def coverage(self, name: str) -> str:
        coverage = self.constraints().get("coverage")
        if isinstance(coverage, dict):
            return str(coverage.get(name, "unknown"))
        return "unknown"

    def target(self) -> dict[str, Any]:
        value = self.raw.get("target")
        return value if isinstance(value, dict) else {}

    def software(self) -> dict[str, Any]:
        value = self.raw.get("software")
        if isinstance(value, dict):
            return value
        constraints = self.constraints()
        return {
            "components": constraints.get("software_components"),
            "known_incompatible": constraints.get("known_incompatibilities"),
            "coverage": self.coverage("software_components"),
        }

    def public_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "capability_id": self.profile_id,
            "schema_version": self.schema_version,
            "authority_level": self.authority_level,
            "authoritative": self.is_authoritative,
            "authority_assessment": self.authority_assessment,
            "source_path": str(self.source_path) if self.source_path else None,
            "fingerprint": self.fingerprint,
            "capabilities": self.raw,
        }


def _authority_level(raw: dict[str, Any]) -> str:
    authority = raw.get("authority", "unknown")
    if isinstance(authority, str):
        return authority
    if isinstance(authority, dict):
        value = authority.get("level") or authority.get("status")
        return str(value) if value else "unknown"
    raise CapabilityError("capability authority must be a string or object")


def _parse_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _lifecycle_assessment(
    raw: Mapping[str, Any],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    lifecycle = raw.get("lifecycle")
    if not isinstance(lifecycle, Mapping):
        return {
            "status": "invalid",
            "reason": "capability lifecycle is missing",
            "valid_from": None,
            "expires_at": None,
        }

    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    try:
        created_at = _parse_datetime(lifecycle.get("created_at"))
        updated_at = _parse_datetime(lifecycle.get("updated_at"))
        valid_from = _parse_datetime(lifecycle.get("valid_from"))
        expires_at = _parse_datetime(lifecycle.get("expires_at"))
    except ValueError:
        # Schema validation normally catches this. Keep the trust boundary safe
        # if a CapabilityProfile is ever constructed by another caller.
        return {
            "status": "invalid",
            "reason": "capability lifecycle contains an invalid timestamp",
            "valid_from": lifecycle.get("valid_from"),
            "expires_at": lifecycle.get("expires_at"),
        }

    base = {
        "valid_from": lifecycle.get("valid_from"),
        "expires_at": lifecycle.get("expires_at"),
        "evaluated_at": current.isoformat().replace("+00:00", "Z"),
    }
    if created_at is None or updated_at is None:
        return {
            **base,
            "status": "invalid",
            "reason": "capability lifecycle is missing created_at or updated_at",
        }
    if updated_at < created_at:
        return {
            **base,
            "status": "invalid",
            "reason": "capability lifecycle updated_at precedes created_at",
        }
    if valid_from is not None and expires_at is not None and valid_from >= expires_at:
        return {
            **base,
            "status": "invalid",
            "reason": "capability lifecycle valid_from is not before expires_at",
        }
    if valid_from is not None and current < valid_from:
        return {
            **base,
            "status": "not_yet_valid",
            "reason": "capability lifecycle is not yet valid",
        }
    if expires_at is not None and current >= expires_at:
        return {
            **base,
            "status": "expired",
            "reason": "capability lifecycle has expired",
        }
    return {
        **base,
        "status": "current",
        "reason": None,
    }


def _auditable_source_ids(raw: Mapping[str, Any], authority: str) -> list[str]:
    if authority == "official":
        accepted_kinds = _OFFICIAL_SOURCE_KINDS
    elif authority == "verified":
        accepted_kinds = _VERIFIED_SOURCE_KINDS
    else:
        return []

    sources = raw.get("sources")
    if not isinstance(sources, list):
        return []

    result: list[str] = []
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        if source.get("kind") not in accepted_kinds:
            continue
        uri = source.get("uri")
        digest = source.get("digest")
        has_locator = (
            isinstance(uri, str) and bool(uri.strip())
        ) or isinstance(digest, Mapping)
        retrieved_at = source.get("retrieved_at")
        if not has_locator or not isinstance(retrieved_at, str) or not retrieved_at:
            continue
        source_id = source.get("source_id")
        if isinstance(source_id, str) and source_id:
            result.append(source_id)
    return result


def _normalize(value: Any) -> Any:
    return value.lower().replace("-", "_") if isinstance(value, str) else value


def _profile_field(profile: Mapping[str, Any], field: str) -> Any:
    if field != "desc_act":
        return profile.get(field)
    parameters = profile.get("parameters")
    return parameters.get(field) if isinstance(parameters, Mapping) else None


def _profile_matches_facts(
    profile: Mapping[str, Any],
    facts: Mapping[str, Any],
    *,
    ignored_field: str | None = None,
) -> bool:
    """Match all known model facts against one profile without cross-profile unions."""

    for field, actual in facts.items():
        if field == ignored_field:
            continue
        if actual is None:
            continue
        supported = _profile_field(profile, field)
        if supported is None:
            continue
        values = supported if isinstance(supported, list) else [supported]
        if _normalize(actual) not in {_normalize(item) for item in values}:
            return False
    return True


def _profile_proves_facts(
    profile: Mapping[str, Any],
    facts: Mapping[str, Any],
) -> bool:
    """Require one profile to explicitly account for every available fact."""

    for field, actual in facts.items():
        supported = _profile_field(profile, field)
        if actual is None or supported is None:
            if actual is None and supported is None:
                continue
            return False
        values = supported if isinstance(supported, list) else [supported]
        if _normalize(actual) not in {_normalize(item) for item in values}:
            return False
    return True


def _merge_profile_values(
    profiles: list[dict[str, Any]], field: str
) -> list[Any] | None:
    values: list[Any] = []
    saw_known = False
    for profile in profiles:
        current = profile.get(field)
        if current is None:
            continue
        if not isinstance(current, list):
            continue
        saw_known = True
        for item in current:
            if item not in values:
                values.append(item)
    return values if saw_known else None


def _merge_profile_parameter(
    profiles: list[dict[str, Any]], field: str
) -> list[Any] | None:
    values: list[Any] = []
    saw_known = False
    for profile in profiles:
        parameters = profile.get("parameters")
        if not isinstance(parameters, dict) or field not in parameters:
            continue
        current = parameters[field]
        current_values = current if isinstance(current, list) else [current]
        saw_known = True
        for item in current_values:
            if item not in values:
                values.append(item)
    return values if saw_known else None


def load_capabilities(path: Path | None) -> CapabilityProfile:
    if path is None:
        return CapabilityProfile(
            raw={},
            source_path=None,
            profile_id="none",
            schema_version="",
            authority_level="unknown",
            fingerprint=sha256_json({}),
        )
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise CapabilityError(
            f"capability manifest does not exist: {resolved}",
            suggestion="Pass a reviewed JSON capability manifest or omit the option.",
        )
    try:
        raw = read_json(resolved)
    except (OSError, ValueError) as exc:
        raise CapabilityError(f"cannot read capability manifest {resolved}: {exc}") from exc

    _validate_capability(raw)
    schema_version = str(raw["schema_version"])
    profile_id = str(raw.get("capability_id") or raw.get("profile_id", ""))
    if not profile_id:
        raise CapabilityError("capability manifest is missing capability_id")
    quantization = raw.get("quantization")
    if quantization is not None and not isinstance(quantization, dict):
        raise CapabilityError("capability quantization must be an object")

    return CapabilityProfile(
        raw=raw,
        source_path=resolved,
        profile_id=profile_id,
        schema_version=schema_version,
        authority_level=_authority_level(raw),
        fingerprint=sha256_json(raw),
    )
