"""Dependency-free validation of the isolated runtime worker result."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

REQUIRED_RUNTIME_PHASES = (
    "initialization",
    "weight_load",
    "prefill",
    "decode",
)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def runtime_evidence_gaps(
    payload: Mapping[str, Any],
    *,
    require_runner: bool,
) -> list[str]:
    """Return every missing success invariant in a persisted runtime result."""

    gaps: list[str] = []
    if payload.get("status") != "PASS":
        gaps.append("worker status is not PASS")

    phases = _mapping(payload.get("phases"))
    for phase_name in REQUIRED_RUNTIME_PHASES:
        phase = _mapping(phases.get(phase_name))
        if phase.get("status") != "PASS":
            gaps.append(f"runtime phase {phase_name} is not PASS")
    generated_token_count = payload.get("generated_token_count")
    if (
        not isinstance(generated_token_count, int)
        or isinstance(generated_token_count, bool)
        or generated_token_count < 2
    ):
        gaps.append("generated token count does not prove a decode iteration")

    worker = _mapping(payload.get("worker"))
    if worker.get("workload_completed") is not True:
        gaps.append("worker workload completion is not recorded")
    if worker.get("completion_recorded") is not True:
        gaps.append("worker completion record is missing")
    cleanup = _mapping(worker.get("cleanup"))
    if cleanup.get("attempted") is not True:
        gaps.append("worker cleanup was not attempted")
    if cleanup.get("completed") is not True:
        gaps.append("worker cleanup did not complete")

    if require_runner:
        runner = _mapping(payload.get("runner"))
        if runner.get("process_exit_observed") is not True:
            gaps.append("worker process exit was not observed")
        if runner.get("clean_exit_observed") is not True:
            gaps.append("worker process did not exit cleanly")
        if runner.get("timed_out") is not False:
            gaps.append("worker timeout state is not false")
        if runner.get("returncode") != 0:
            gaps.append("worker return code is not zero")
    return gaps


def runtime_evidence_passes(
    payload: Mapping[str, Any],
    *,
    require_runner: bool,
) -> bool:
    """Whether the result proves every phase plus worker cleanup/completion."""

    return not runtime_evidence_gaps(payload, require_runner=require_runner)
