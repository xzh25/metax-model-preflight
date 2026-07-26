"""Create a small, shareable support bundle from existing evidence.

The source evidence remains the audit record.  A support bundle is a derived
view that keeps decisions and stable technical facts while removing data that
should not be pasted into a public issue or support ticket.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path, PureWindowsPath
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError

from ..schema_paths import SchemaResourceError, schema_path
from ..util import redact, sha256_bytes, sha256_file
from .text import render_text_report

SUPPORT_BUNDLE_FORMAT = "metax-preflight-support/1"
SUPPORT_POLICY_VERSION = "1.1"
PROJECT_REPORT_SCHEMA_ID = "urn:metax:model-preflight:schema:report:1.0.0"

_PROJECT_SCHEMA_NAMESPACE = "urn:metax:model-preflight:schema:"
_REPORT_SCHEMA_NAME = "report.schema.json"
_AT_FDCWD = -100
_RENAME_NOREPLACE = 1


class AtomicNoClobberUnavailableError(OSError):
    """The platform cannot safely publish a bundle without replacement."""


class PublishedBundleDurabilityError(OSError):
    """Publication succeeded but parent-directory durability was not confirmed."""


_SENSITIVE_IDENTITY_KEYS = frozenset(
    {
        "home",
        "host",
        "host_name",
        "hostname",
        "login",
        "python_executable",
        "sys_executable",
        "uid",
        "user",
        "user_name",
        "username",
    }
)
_SENSITIVE_VALUE_KEYS = frozenset(
    {
        "api_key",
        "authorization",
        "client_secret",
        "cookie",
        "credential",
        "credentials",
        "password",
        "passwd",
        "private_key",
        "secret",
        "token",
    }
)
_SAFE_LOG_METADATA_PARTS = frozenset(
    {
        "algorithm",
        "byte",
        "bytes",
        "count",
        "digest",
        "hash",
        "length",
        "sha1",
        "sha256",
        "sha512",
        "size",
    }
)
_TRACEBACK_MARKER = re.compile(
    r"(?im)^\s*traceback\s+\(most recent call last\)\s*:"
)
_WINDOWS_PATH_IN_TEXT = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z]:[\\/]|\\\\)[^\s\"'<>|]+"
)
_UNIX_PATH_IN_TEXT = re.compile(
    r"(?<![A-Za-z0-9_:/.-])/(?:[^\s\"'<>|]+)"
)
_TILDE_PATH_IN_TEXT = re.compile(
    r"(?<![A-Za-z0-9_])~(?:/[^\s\"'<>|]+)?"
)
_URI_USER_INFO = re.compile(
    r"(?i)(\b[a-z][a-z0-9+.-]*://)[^/\s:@]+(?::[^/\s@]*)?@"
)
_INLINE_IDENTITY = re.compile(
    r"(?i)\b(host(?:name)?|login|user(?:name)?)\s*[:=]\s*[^\s,;]+"
)
_INLINE_AUTHORIZATION = re.compile(
    r"(?i)\b(authorization)(?:\s*[:=]\s*|\s+)"
    r"(?:(?:bearer|basic)\s+)?[^\s,;]+"
)
_INLINE_BEARER = re.compile(
    r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]+"
)
_INLINE_CREDENTIAL = re.compile(
    r"(?i)(\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|"
    r"bearer[_-]?token|client[_-]?secret|private[_-]?key|"
    r"password|passwd|secret|authorization|cookie|token)\b"
    r"\s*[:=]\s*)[^\s&,;]+"
)
_COLON_UNIX_PATH = re.compile(
    r"(?<!https)(?<!http)(?<!file):(/[^\s\"'<>|]+)",
    re.IGNORECASE,
)
_ACRONYM_KEY_BOUNDARY = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_KEY_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")


def _normalized_key(value: Any) -> str:
    text = _ACRONYM_KEY_BOUNDARY.sub(r"\1_\2", str(value))
    text = _CAMEL_KEY_BOUNDARY.sub(r"\1_\2", text)
    return re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")


def _is_digest_or_size_key(normalized: str) -> bool:
    return bool(set(normalized.split("_")) & _SAFE_LOG_METADATA_PARTS)


def _is_raw_runtime_output_key(normalized: str) -> bool:
    parts = set(normalized.split("_"))
    if not parts.intersection({"stdout", "stderr", "traceback"}):
        return False
    return not _is_digest_or_size_key(normalized)


def _is_sensitive_value_key(normalized: str) -> bool:
    if normalized in _SENSITIVE_VALUE_KEYS:
        return True
    parts = normalized.split("_")
    if any(
        part in {"password", "passwd", "secret", "authorization", "cookie"}
        for part in parts
    ):
        return True
    pairs = {
        tuple(parts[index : index + 2])
        for index in range(max(0, len(parts) - 1))
    }
    return bool(
        pairs.intersection(
            {
                ("access", "token"),
                ("api", "key"),
                ("auth", "token"),
                ("bearer", "token"),
                ("client", "secret"),
                ("private", "key"),
            }
        )
    ) or normalized.endswith(("_token", "_api_key", "_private_key"))


def _looks_like_path(value: str) -> bool:
    if not value or "\n" in value or "\r" in value:
        return False
    if value.startswith("~/"):
        return True
    if Path(value).is_absolute():
        return True
    return PureWindowsPath(value).is_absolute()


def _sanitize_text(value: str) -> str:
    redacted = str(redact(value))
    if _TRACEBACK_MARKER.search(redacted):
        return "<redacted-runtime-traceback>"
    if _looks_like_path(redacted):
        return "<redacted-path>"
    redacted = _INLINE_AUTHORIZATION.sub(r"\1=<redacted>", redacted)
    redacted = _INLINE_BEARER.sub(r"\1 <redacted>", redacted)
    redacted = _INLINE_CREDENTIAL.sub(r"\1<redacted>", redacted)
    redacted = _URI_USER_INFO.sub(r"\1<redacted-user>@", redacted)
    redacted = _INLINE_IDENTITY.sub(r"\1=<redacted>", redacted)
    redacted = _COLON_UNIX_PATH.sub(":<redacted-path>", redacted)
    redacted = _WINDOWS_PATH_IN_TEXT.sub("<redacted-path>", redacted)
    redacted = _UNIX_PATH_IN_TEXT.sub("<redacted-path>", redacted)
    return _TILDE_PATH_IN_TEXT.sub("<redacted-path>", redacted)


def _sanitized_key(key: Any) -> str:
    original = str(key)
    sanitized = _sanitize_text(original)
    return sanitized if sanitized else "<redacted-key>"


def _sanitize(
    value: Any,
    *,
    parents: tuple[str, ...] = (),
) -> Any:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            normalized = _normalized_key(key)
            parent = _normalized_key(parents[-1]) if parents else ""
            if normalized == "internal" and parent == "extensions":
                continue
            if normalized in _SENSITIVE_IDENTITY_KEYS:
                continue
            if _is_raw_runtime_output_key(normalized):
                continue

            safe_key = _sanitized_key(key)
            if _is_sensitive_value_key(normalized):
                safe_item: Any = "<redacted>"
            else:
                safe_item = _sanitize(item, parents=(*parents, key))

            # Redacted arbitrary keys can collide.  Never silently discard the
            # second value, and never reintroduce the sensitive source key.
            candidate = safe_key
            suffix = 2
            while candidate in result:
                candidate = f"{safe_key}-{suffix}"
                suffix += 1
            result[candidate] = safe_item
        return result
    if isinstance(value, list):
        return [_sanitize(item, parents=parents) for item in value]
    if isinstance(value, tuple):
        return [_sanitize(item, parents=parents) for item in value]
    if isinstance(value, str):
        return _sanitize_text(value)
    return value


def _source_report_path(source: Path) -> Path:
    candidate = source.expanduser()
    if candidate.is_dir():
        candidate = candidate / "report.json"
    if not candidate.is_file():
        raise FileNotFoundError(f"source report does not exist: {candidate}")
    return candidate.resolve()


def _report_schema_path() -> Path:
    try:
        return schema_path(_REPORT_SCHEMA_NAME)
    except SchemaResourceError as exc:
        raise RuntimeError(
            "canonical project report cannot be exported because the packaged "
            f"{_REPORT_SCHEMA_NAME} is unavailable"
        ) from exc


def _project_report_validator(
    schema_id: Any,
) -> Draft202012Validator | None:
    if schema_id is None:
        return None
    if schema_id == PROJECT_REPORT_SCHEMA_ID:
        schema_path = _report_schema_path()
        try:
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            if not isinstance(schema, dict):
                raise ValueError("schema root is not an object")
            if schema.get("$id") != PROJECT_REPORT_SCHEMA_ID:
                raise ValueError("schema $id does not match the canonical report ID")
            Draft202012Validator.check_schema(schema)
        except (OSError, UnicodeError, ValueError, SchemaError) as exc:
            raise RuntimeError(
                f"cannot load packaged {_REPORT_SCHEMA_NAME}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        return Draft202012Validator(
            schema,
            format_checker=FormatChecker(),
        )
    if not isinstance(schema_id, str) or not schema_id.strip():
        raise ValueError("source report $schema must be a non-empty string")
    if schema_id.strip().casefold().startswith(_PROJECT_SCHEMA_NAMESPACE):
        raise ValueError(
            "export-support accepts only the canonical project doctor report "
            f"Schema {PROJECT_REPORT_SCHEMA_ID!r}; got {schema_id!r}"
        )
    return None


def _validate_project_report(
    report: Mapping[str, Any],
    *,
    validator: Draft202012Validator,
    phase: str,
) -> None:
    errors = sorted(
        validator.iter_errors(report),
        key=lambda error: (
            tuple(str(item) for item in error.absolute_path),
            str(error.validator),
        ),
    )
    if not errors:
        return
    first = errors[0]
    location = "/".join(str(item) for item in first.absolute_path) or "<root>"
    raise ValueError(
        f"{phase} does not match the canonical project report Schema: "
        f"{len(errors)} validation error(s); first at {location} "
        f"(validator={first.validator})"
    )


def _source_report_id(report: Mapping[str, Any]) -> str | None:
    report_id = report.get("report_id")
    if report_id is None or isinstance(report_id, (dict, list)):
        return None
    single_line = " ".join(str(report_id).splitlines()).strip()
    if not single_line:
        return None
    return _sanitize_text(single_line)[:128]


def _support_artifacts() -> list[dict[str, Any]]:
    return [
        {
            "artifact_id": "artifact:report-json",
            "path": "report.json",
            "media_type": "application/json",
            "redacted": True,
            "digest": None,
            "size_bytes": None,
        },
        {
            "artifact_id": "artifact:report-text",
            "path": "report.txt",
            "media_type": "text/plain",
            "redacted": True,
            "digest": None,
            "size_bytes": None,
        },
        {
            "artifact_id": "artifact:bundle-manifest",
            "path": "manifest.json",
            "media_type": "application/json",
            "redacted": True,
            "digest": None,
            "size_bytes": None,
        },
    ]


def _prepare_report(
    report: Mapping[str, Any],
    *,
    project_schema_validation: str,
    source_report_id: str | None,
    source_report_sha256: str,
) -> dict[str, Any]:
    sanitized = _sanitize(report)
    if not isinstance(sanitized, dict):
        raise ValueError("source report must contain a JSON object")

    extensions = sanitized.get("extensions")
    if not isinstance(extensions, dict):
        extensions = {}
        sanitized["extensions"] = extensions
    extensions["support_export"] = {
        "bundle_format": SUPPORT_BUNDLE_FORMAT,
        "policy_version": SUPPORT_POLICY_VERSION,
        "project_schema_validation": project_schema_validation,
        "source_report_id": source_report_id,
        "source_report_sha256": {
            "algorithm": "sha256",
            "value": source_report_sha256,
        },
    }

    evidence = sanitized.get("evidence")
    if isinstance(evidence, dict):
        evidence["artifacts"] = _support_artifacts()
        existing = evidence.get("redactions")
        redactions = (
            [str(item) for item in existing if isinstance(item, str)]
            if isinstance(existing, list)
            else []
        )
        policy_notes = [
            "extensions.internal is omitted from support exports",
            "raw host/user identity and executable paths are omitted",
            "absolute paths and credential-like values are redacted",
            "raw runtime stdout, stderr, and tracebacks are omitted",
        ]
        evidence["redactions"] = list(dict.fromkeys([*redactions, *policy_notes]))
    return sanitized


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _reject_non_finite_json(constant: str) -> Any:
    raise ValueError(f"non-finite JSON number: {constant}")


def _write_file(path: Path, content: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _output_path(path: Path) -> Path:
    expanded = path.expanduser()
    if expanded.name in {"", ".", ".."}:
        raise ValueError("support output must name a dedicated child directory")
    absolute = expanded if expanded.is_absolute() else Path.cwd() / expanded
    resolved = absolute.parent.resolve() / absolute.name
    if resolved in {Path("/"), Path.home()}:
        raise ValueError("refusing to use a broad system directory as support output")
    if os.path.lexists(resolved):
        raise FileExistsError(f"support output already exists: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _rename_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish ``source`` without ever replacing ``destination``.

    There is deliberately no check-then-rename fallback.  A platform, libc,
    kernel, or filesystem without ``renameat2(RENAME_NOREPLACE)`` fails closed
    and leaves the completed temporary directory unpublished.
    """

    if sys.platform != "linux":
        raise AtomicNoClobberUnavailableError(
            "atomic no-clobber support publication requires Linux "
            "renameat2(RENAME_NOREPLACE)"
        )
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = libc.renameat2
    except (AttributeError, OSError) as exc:
        raise AtomicNoClobberUnavailableError(
            "atomic no-clobber support publication is unavailable: "
            "libc does not expose renameat2"
        ) from exc

    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    ctypes.set_errno(0)
    result = renameat2(
        _AT_FDCWD,
        os.fsencode(source),
        _AT_FDCWD,
        os.fsencode(destination),
        _RENAME_NOREPLACE,
    )
    if result == 0:
        return

    error_number = ctypes.get_errno() or errno.EIO
    if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise FileExistsError(
            error_number,
            os.strerror(error_number),
            str(destination),
        )
    unsupported_errors = {
        errno.ENOSYS,
        errno.EINVAL,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
        errno.EOPNOTSUPP,
    }
    if error_number in unsupported_errors:
        cause = OSError(
            error_number,
            os.strerror(error_number),
            str(destination),
        )
        raise AtomicNoClobberUnavailableError(
            "atomic no-clobber support publication is unavailable: "
            "renameat2(RENAME_NOREPLACE) was rejected"
        ) from cause
    raise OSError(
        error_number,
        os.strerror(error_number),
        str(destination),
    )


def export_support_bundle(source_report: Path, output_dir: Path) -> dict[str, Any]:
    """Export a sanitized report, text summary, and provenance manifest.

    ``source_report`` may point to a report JSON file or to an evidence bundle
    containing ``report.json``.  The destination is published by a same-filesystem
    directory rename, so callers never observe a partially written bundle.
    Existing destinations are rejected.
    """

    source_path = _source_report_path(Path(source_report))
    source_bytes = source_path.read_bytes()
    source_sha256 = sha256_bytes(source_bytes)
    try:
        raw_report = json.loads(
            source_bytes,
            parse_constant=_reject_non_finite_json,
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"source report is not valid UTF-8 JSON: {source_path}") from exc
    if not isinstance(raw_report, dict):
        raise ValueError("source report must contain a JSON object")

    validator = _project_report_validator(raw_report.get("$schema"))
    if validator is not None:
        _validate_project_report(
            raw_report,
            validator=validator,
            phase="source report",
        )
    project_schema_validation = (
        "VALID" if validator is not None else "NOT_APPLICABLE"
    )

    source_id = _source_report_id(raw_report)
    report = _prepare_report(
        raw_report,
        project_schema_validation=project_schema_validation,
        source_report_id=source_id,
        source_report_sha256=source_sha256,
    )
    if validator is not None:
        _validate_project_report(
            report,
            validator=validator,
            phase="sanitized support report",
        )
    report_bytes = _json_bytes(report)
    text = _sanitize_text(render_text_report(report))
    text_bytes = (text if text.endswith("\n") else f"{text}\n").encode("utf-8")

    destination = _output_path(Path(output_dir))
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    )
    try:
        report_path = temporary / "report.json"
        text_path = temporary / "report.txt"
        _write_file(report_path, report_bytes)
        _write_file(text_path, text_bytes)
        files = [
            {
                "path": path.name,
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in (report_path, text_path)
        ]
        manifest = {
            "schema_version": "1.0",
            "bundle_format": SUPPORT_BUNDLE_FORMAT,
            "complete": True,
            "source_report_id": source_id,
            "source_report_sha256": source_sha256,
            "project_schema_validation": project_schema_validation,
            "sanitization_policy_version": SUPPORT_POLICY_VERSION,
            "files": files,
        }
        _write_file(temporary / "manifest.json", _json_bytes(manifest))
        os.chmod(temporary, 0o750)
        _fsync_directory(temporary)

        _rename_noreplace(temporary, destination)
        try:
            _fsync_directory(destination.parent)
        except OSError as exc:
            raise PublishedBundleDurabilityError(
                "support bundle was atomically published at "
                f"{destination}, but parent-directory durability could not be "
                "confirmed; inspect that directory and do not retry with the "
                "same output path"
            ) from exc
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    return {
        "directory": str(destination),
        "report": str(destination / "report.json"),
        "text_report": str(destination / "report.txt"),
        "manifest": str(destination / "manifest.json"),
        "file_count": 3,
        "project_schema_validation": project_schema_validation,
        "source_report_id": source_id,
        "source_report_sha256": source_sha256,
    }
