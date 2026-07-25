"""Isolated adapter for the official vLLM-MetaX environment collector.

This module deliberately does not import ``torch``, ``vllm``, or
``vllm_metax``.  The official collector performs those imports in a child
process after the caller has crossed the explicit hardware gate.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import signal
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

COLLECTOR_COMMAND = "vllm_collect_env"
DEFAULT_TIMEOUT_SECONDS = 60.0

_MISSING_VALUES = {
    "",
    "could not collect",
    "n/a",
    "none",
    "no cuda",
    "not set",
}
_LABELS = {
    "os": "OS",
    "driver_version": "Maca driver version",
    "maca_version": "MACA SDK version",
    "torch_version": "PyTorch version",
    "python_version": "Python version",
    "vllm_version": "vLLM Version",
    "vllm_metax_version": "vLLM-metax Version",
    "cuda_available": "Is CUDA available",
}


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def _sha256_file(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _label_value(text: str, label: str) -> str | None:
    match = re.search(
        rf"^\s*{re.escape(label)}\s*:\s*(.*?)\s*$",
        text,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    if match is None:
        return None
    value = match.group(1).strip()
    return None if value.casefold() in _MISSING_VALUES else value


def parse_official_collector_output(text: str) -> dict[str, Any]:
    """Extract the stable subset of the collector's human-readable output."""

    facts: dict[str, Any] = {
        name: _label_value(text, label)
        for name, label in _LABELS.items()
    }
    facts["gpu_models"] = sorted(
        set(re.findall(r"\bMetaX\s+[A-Z]*C\d+\b", text, flags=re.IGNORECASE))
    )
    return facts


def run_official_collector(
    *,
    executable: str | os.PathLike[str] | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run ``vllm_collect_env`` without importing its accelerator stack.

    Raw stdout and stderr are intentionally not returned.  The report-facing
    result contains only selected facts, byte counts, and SHA-256 digests.
    """

    resolved = str(executable) if executable is not None else shutil.which(
        COLLECTOR_COMMAND
    )
    if not resolved:
        return {
            "collector": COLLECTOR_COMMAND,
            "status": "UNAVAILABLE",
            "executed": False,
            "executable": None,
            "executable_sha256": None,
            "returncode": None,
            "duration_ms": 0,
            "stdout_bytes": 0,
            "stdout_sha256": _sha256_text(""),
            "stderr_bytes": 0,
            "stderr_sha256": _sha256_text(""),
            "facts": {},
        }

    started = time.monotonic()
    try:
        process = subprocess.Popen(
            [resolved],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
            env={**os.environ, "LC_ALL": "C"},
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                stdout, stderr = process.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                stdout, stderr = process.communicate()
            stdout = stdout or ""
            stderr = stderr or ""
            returncode = 124
            status = "TIMED_OUT"
            error_type = "TimeoutExpired"
        else:
            stdout = stdout or ""
            stderr = stderr or ""
            returncode = process.returncode
            status = "COMPLETED" if process.returncode == 0 else "FAILED"
            error_type = None
    except OSError as exc:
        stdout = ""
        stderr = ""
        returncode = None
        status = "FAILED"
        error_type = type(exc).__name__

    duration_ms = int((time.monotonic() - started) * 1000)
    result: dict[str, Any] = {
        "collector": COLLECTOR_COMMAND,
        "status": status,
        "executed": True,
        "executable": resolved,
        "executable_sha256": _sha256_file(Path(resolved)),
        "returncode": returncode,
        "duration_ms": duration_ms,
        "stdout_bytes": len(stdout.encode("utf-8", errors="replace")),
        "stdout_sha256": _sha256_text(stdout),
        "stderr_bytes": len(stderr.encode("utf-8", errors="replace")),
        "stderr_sha256": _sha256_text(stderr),
        "facts": parse_official_collector_output(stdout),
    }
    if error_type is not None:
        result["error_type"] = error_type
    return result
