"""Parent-side runtime runner. Heavy imports happen only in the worker process."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from ..models import Finding, Stage, StageResult, Status
from ..util import redact
from .classifier import classify_runtime_error
from .protocol import runtime_evidence_gaps, runtime_evidence_passes

GPU_GATE = "METAX_PREFLIGHT_ENABLE_GPU"


def _write_result(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _not_executed(summary: str, suggestion: str) -> StageResult:
    finding = Finding(
        rule_id="MXPF-016-RUNTIME",
        status=Status.UNKNOWN,
        stage=Stage.RUNTIME,
        summary=summary,
        suggestion=suggestion,
    )
    return StageResult(
        name=Stage.RUNTIME,
        status=Status.UNKNOWN,
        required=True,
        executed=False,
        summary=summary,
        findings=[finding],
    )


def run_minimal_runtime(
    *,
    model_path: Path,
    work_dir: Path,
    enabled: bool,
    tensor_parallel_size: int = 1,
    max_model_len: int = 256,
    timeout_seconds: int = 1800,
) -> StageResult:
    """Run init/load/prefill/decode in an isolated process when doubly enabled."""

    if not enabled:
        return _not_executed(
            "C500 minimal runtime validation was not requested",
            "After the GPU node is ready, use --probe-hardware --run-runtime.",
        )
    if os.environ.get(GPU_GATE) != "1":
        return _not_executed(
            f"runtime request is locked because {GPU_GATE}=1 is not set",
            f"Confirm the GPU maintenance window, then export {GPU_GATE}=1.",
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    result_path = work_dir / "runtime-result.json"
    stdout_path = work_dir / "runtime-stdout.log"
    stderr_path = work_dir / "runtime-stderr.log"
    command = [
        sys.executable,
        "-m",
        "metax_model_preflight.runtime.worker",
        "--model",
        str(model_path),
        "--result",
        str(result_path),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--max-model-len",
        str(max_model_len),
    ]
    started = time.monotonic()
    timed_out = False
    process_exit_observed = False
    launch_error = ""
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        try:
            completed = subprocess.run(
                command,
                check=False,
                stdout=stdout,
                stderr=stderr,
                timeout=timeout_seconds,
                env=os.environ.copy(),
            )
            returncode = completed.returncode
            process_exit_observed = True
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = 124
            # subprocess.run kills and waits for the child before re-raising.
            process_exit_observed = True
        except OSError as exc:
            returncode = 125
            launch_error = f"{type(exc).__name__}: {exc}"
    duration_ms = int((time.monotonic() - started) * 1000)

    payload: dict[str, Any] = {}
    try:
        value = json.loads(result_path.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            payload = value
    except (OSError, ValueError):
        payload = {}
    stderr_tail = ""
    with suppress(OSError):
        stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-32_000:]

    runner_lifecycle = {
        "returncode": returncode,
        "timed_out": timed_out,
        "process_exit_observed": process_exit_observed,
        "clean_exit_observed": (
            process_exit_observed and not timed_out and returncode == 0
        ),
    }
    candidate_payload = {**payload, "runner": runner_lifecycle}
    evidence_gaps = runtime_evidence_gaps(
        candidate_payload,
        require_runner=True,
    )

    if runtime_evidence_passes(candidate_payload, require_runner=True):
        status = Status.PASS
        summary = "C500 init/load/prefill/decode completed"
        classification = {"category": "NONE", "status": Status.PASS.value}
        suggestion = ""
    elif timed_out:
        status = Status.UNKNOWN
        summary = f"C500 runtime validation timed out after {timeout_seconds}s"
        classification = {
            "category": "TIMEOUT",
            "status": Status.UNKNOWN.value,
            "suggestion": "Inspect logs and retry with a model-appropriate timeout.",
        }
        suggestion = str(classification["suggestion"])
    elif payload.get("status") == Status.PASS.value:
        status = Status.UNKNOWN
        summary = "C500 runtime returned incomplete success evidence"
        classification = {
            "category": "INCOMPLETE_RUNTIME_EVIDENCE",
            "status": Status.UNKNOWN.value,
            "suggestion": (
                "Inspect runtime-result.json; all four phases, worker cleanup, "
                "and a clean subprocess exit are required."
            ),
            "evidence_gaps": evidence_gaps,
        }
        suggestion = str(classification["suggestion"])
    elif launch_error:
        status = Status.UNKNOWN
        summary = "C500 runtime worker could not be launched"
        classification = {
            "category": "WORKER_LAUNCH",
            "status": Status.UNKNOWN.value,
            "suggestion": "Verify the Python environment and retry the isolated worker.",
        }
        suggestion = str(classification["suggestion"])
    else:
        error_text = "\n".join(
            (
                str(payload.get("error", "")),
                str(payload.get("traceback", "")),
                launch_error,
                stderr_tail,
            )
        )
        classification = classify_runtime_error(error_text)
        status = Status(str(classification["status"]))
        summary = f"C500 runtime validation failed: {classification['category']}"
        suggestion = str(classification["suggestion"])

    payload = redact(
        {
            **payload,
            "runner": {
                **runner_lifecycle,
                "classification": classification,
                "classified_status": status.value,
                "evidence_gaps": evidence_gaps,
                "launch_error": launch_error or None,
            },
        }
    )
    _write_result(result_path, payload)

    finding = Finding(
        rule_id="MXPF-016-RUNTIME",
        status=status,
        stage=Stage.RUNTIME,
        summary=summary,
        details=str(payload.get("error", "")),
        suggestion=suggestion,
        evidence={
            "returncode": returncode,
            "classification": classification,
            "last_completed_phase": payload.get("last_completed_phase"),
            "worker_completion": payload.get("worker"),
            "process_exit_observed": process_exit_observed,
        },
    )
    return StageResult(
        name=Stage.RUNTIME,
        status=status,
        required=True,
        executed=True,
        summary=summary,
        findings=[finding],
        evidence=redact(
            {
                "result": payload,
                "command": command,
                "stdout_log": str(stdout_path),
                "stderr_log": str(stderr_path),
                "classification": classification,
            }
        ),
        duration_ms=duration_ms,
    )
