"""Small deterministic helpers; this module must stay GPU-library free."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_AUTHORIZATION_CREDENTIAL = re.compile(
    r"(?i)\b(authorization)(?:\s*[:=]\s*|\s+)"
    r"(?:(?:bearer|basic)\s+)?[^\s,;]+"
)
_BEARER_CREDENTIAL = re.compile(
    r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]+"
)
_NAMED_INLINE_CREDENTIAL = re.compile(
    r"(?i)\b("
    r"api[_-]?key|access[_-]?token|auth[_-]?token|bearer[_-]?token|"
    r"client[_-]?secret|private[_-]?key|password|passwd|secret|"
    r"cookie|credentials?|token"
    r")\b\s*[:=]\s*[^\s&,;]+"
)
_INLINE_CREDENTIALS = (
    (_AUTHORIZATION_CREDENTIAL, r"\1=<redacted>"),
    (_BEARER_CREDENTIAL, r"\1 <redacted>"),
    (_NAMED_INLINE_CREDENTIAL, r"\1=<redacted>"),
    (re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "<redacted-hf-token>"),
    (
        re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
        "<redacted-github-token>",
    ),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "<redacted-aws-access-key>"),
)
_BUILD_REVISION = re.compile(r"^[A-Fa-f0-9]{7,64}$")
_ACRONYM_KEY_BOUNDARY = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_KEY_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")
_SECRET_KEY_PARTS = frozenset(
    {
        "authorization",
        "cookie",
        "credential",
        "credentials",
        "password",
        "passwd",
        "secret",
    }
)
_SECRET_KEY_SEQUENCES = frozenset(
    {
        ("access", "token"),
        ("api", "key"),
        ("auth", "token"),
        ("bearer", "token"),
        ("client", "secret"),
        ("private", "key"),
    }
)


def _normalized_key_parts(value: Any) -> tuple[str, ...]:
    text = _ACRONYM_KEY_BOUNDARY.sub(r"\1_\2", str(value))
    text = _CAMEL_KEY_BOUNDARY.sub(r"\1_\2", text)
    normalized = re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")
    return tuple(part for part in normalized.split("_") if part)


def _is_secret_key(value: Any) -> bool:
    """Identify credential fields without hiding harmless token metrics.

    A token credential normally uses ``token`` as the complete key or suffix
    (for example ``hf_token`` or ``access-token``).  Fields such as
    ``generated_token_count``, ``max_tokens`` and ``tokenizer`` are evidence,
    configuration, or measurements and must remain auditable.
    """

    parts = _normalized_key_parts(value)
    normalized = "_".join(parts)
    if any(part in _SECRET_KEY_PARTS for part in parts):
        return True
    if any(
        tuple(parts[index : index + 2]) in _SECRET_KEY_SEQUENCES
        for index in range(max(0, len(parts) - 1))
    ):
        return True
    return normalized == "token" or normalized.endswith("_token")


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    def reject_duplicate_keys(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(
                    f"{path} contains a duplicate JSON object key: {key!r}"
                )
            result[key] = value
        return result

    def reject_non_finite(constant: str) -> Any:
        raise ValueError(
            f"{path} contains a non-finite JSON number: {constant}"
        )

    def parse_finite_float(number: str) -> float:
        value = float(number)
        if not math.isfinite(value):
            reject_non_finite(number)
        return value

    with path.open("r", encoding="utf-8") as stream:
        value = json.load(
            stream,
            parse_constant=reject_non_finite,
            parse_float=parse_finite_float,
            object_pairs_hook=reject_duplicate_keys,
        )
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def detect_build_revision() -> str | None:
    """Return an explicit or source-checkout Git revision when available."""

    explicit = os.environ.get("METAX_PREFLIGHT_BUILD_REVISION")
    if explicit:
        return explicit if _BUILD_REVISION.fullmatch(explicit) else None
    project_root = Path(__file__).resolve().parents[2]
    try:
        completed = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    revision = completed.stdout.strip()
    if completed.returncode != 0 or not _BUILD_REVISION.fullmatch(revision):
        return None
    return revision.lower()


def redact(value: Any) -> Any:
    """Redact common credentials before data reaches a report."""

    if isinstance(value, dict):
        return {
            str(key): "<redacted>" if _is_secret_key(key) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, tuple):
        return [redact(item) for item in value]
    if isinstance(value, str):
        for pattern, replacement in _INLINE_CREDENTIALS:
            value = pattern.sub(replacement, value)
        return value
    return value


def relative_manifest(
    root: Path,
    paths: Iterable[Path],
    *,
    hash_small_files: bool = True,
    small_file_limit: int = 16 * 1024 * 1024,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(set(paths)):
        stat = path.stat()
        record: dict[str, Any] = {
            "path": path.relative_to(root).as_posix(),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if hash_small_files and stat.st_size <= small_file_limit:
            record["sha256"] = sha256_file(path)
        records.append(record)
    return records


def safe_output_dir(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == Path("/") or resolved == Path.home():
        raise ValueError("refusing to use a broad system directory as evidence output")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def env_subset(names: Iterable[str]) -> dict[str, str]:
    return {name: os.environ[name] for name in names if name in os.environ}
