"""Resolve local directories and Hugging Face references without custom caching."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from ..errors import ModelResolutionError

_REPO_ID = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class ResolvedModel:
    requested: str
    root: Path
    source_kind: str
    repository: str | None = None
    requested_revision: str | None = None
    resolved_revision: str | None = None
    used_local_cache: bool = False

    def to_dict(self) -> dict[str, str | bool | None]:
        return {
            "requested": self.requested,
            "root": str(self.root),
            "source_kind": self.source_kind,
            "repository": self.repository,
            "requested_revision": self.requested_revision,
            "resolved_revision": self.resolved_revision,
            "used_local_cache": self.used_local_cache,
        }


def _parse_huggingface(value: str) -> tuple[str, str | None] | None:
    if _REPO_ID.fullmatch(value):
        return value, None
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or parsed.netloc not in {
        "huggingface.co",
        "www.huggingface.co",
    }:
        return None
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        return None
    repo_id = "/".join(parts[:2])
    revision = None
    if len(parts) >= 4 and parts[2] in {"tree", "resolve", "blob"}:
        revision = parts[3]
    return repo_id, revision


def _snapshot_revision(path: Path, fallback: str | None) -> str | None:
    if path.parent.name == "snapshots" and _COMMIT.fullmatch(path.name):
        return path.name
    return fallback


def resolve_model(
    reference: str,
    *,
    revision: str | None = None,
    allow_download: bool = False,
) -> ResolvedModel:
    """Resolve a model.

    Remote repositories use huggingface_hub's cache implementation. By default
    only an already-complete local snapshot is accepted; downloading potentially
    large weights requires the explicit ``allow_download`` flag.
    """

    candidate = Path(reference).expanduser()
    if candidate.exists():
        if not candidate.is_dir():
            raise ModelResolutionError(
                f"model path is not a directory: {candidate}",
                suggestion="Pass the model directory rather than config.json or a shard.",
            )
        return ResolvedModel(
            requested=reference,
            root=candidate.resolve(),
            source_kind="local",
            resolved_revision=revision,
        )

    parsed = _parse_huggingface(reference)
    if parsed is None:
        raise ModelResolutionError(
            f"model does not exist locally and is not a recognized Hugging Face repo: {reference}",
            suggestion="Use /path/to/model, org/repo, or a huggingface.co/org/repo URL.",
        )
    repository, url_revision = parsed
    requested_revision = revision or url_revision
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ModelResolutionError(
            "huggingface_hub is required for a Hugging Face model reference",
            suggestion="Install the project runtime dependencies first.",
        ) from exc

    try:
        snapshot = Path(
            snapshot_download(
                repo_id=repository,
                revision=requested_revision,
                local_files_only=not allow_download,
            )
        ).resolve()
    except Exception as exc:
        if not allow_download:
            raise ModelResolutionError(
                f"no complete cached snapshot found for {repository}: {exc}",
                suggestion=(
                    "Pre-download the model with huggingface_hub, or explicitly add "
                    "--allow-download after checking disk space."
                ),
            ) from exc
        raise ModelResolutionError(
            f"failed to resolve Hugging Face repository {repository}: {exc}",
            suggestion="Check the repo ID, revision, network access, credentials, and disk space.",
        ) from exc

    return ResolvedModel(
        requested=reference,
        root=snapshot,
        source_kind="huggingface",
        repository=repository,
        requested_revision=requested_revision,
        resolved_revision=_snapshot_revision(snapshot, requested_revision),
        used_local_cache=not allow_download,
    )

