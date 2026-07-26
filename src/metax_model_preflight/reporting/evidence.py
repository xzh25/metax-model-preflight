"""Write one self-describing, no-clobber evidence directory."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from ..util import safe_output_dir, sha256_file
from .text import render_text_report


def _write_text(path: Path, content: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise FileExistsError(
                f"refusing to replace existing evidence artifact: {path}"
            ) from None
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink()


def _write_json(path: Path, value: Any) -> None:
    _write_text(
        path,
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
    )


def write_evidence_bundle(
    output_dir: Path,
    report: dict[str, Any],
    *,
    tensor_manifest: list[dict[str, Any]] | None = None,
    capability_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    directory = safe_output_dir(output_dir)
    report_path = directory / "report.json"
    text_path = directory / "report.txt"
    tensor_path = directory / "tensor-manifest.jsonl"

    _write_json(report_path, report)
    _write_text(text_path, render_text_report(report))
    if tensor_manifest is not None:
        lines = [
            json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
            for item in tensor_manifest
        ]
        _write_text(tensor_path, "\n".join(lines) + ("\n" if lines else ""))
    if capability_snapshot is not None:
        _write_json(directory / "capability-snapshot.json", capability_snapshot)

    evidence_files = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.name not in {"manifest.json", "manifest.json.tmp"}
    ]
    manifest = {
        "schema_version": "1.0",
        "report_id": report.get("report_id"),
        "files": [
            {
                "path": path.relative_to(directory).as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(evidence_files)
        ],
    }
    manifest["complete"] = True
    _write_json(directory / "manifest.json", manifest)
    return {
        "directory": str(directory),
        "report": str(report_path),
        "text_report": str(text_path),
        "manifest": str(directory / "manifest.json"),
        "file_count": len(manifest["files"]) + 1,
    }
