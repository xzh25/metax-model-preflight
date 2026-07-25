"""CPU-safe A/B benchmark harness for preflight versus direct vLLM startup.

The harness launches commands only when both its ``execute`` argument and the
existing GPU environment gate are enabled.  It does not import vLLM, torch, or
accelerator libraries in the parent process.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from .runtime.classifier import classify_runtime_error
from .util import redact

GPU_GATE = "METAX_PREFLIGHT_ENABLE_GPU"
BENCHMARK_FORMAT = "metax-preflight-ab-benchmark/0.1"
_OUTPUT_TAIL_LIMIT = 32_000


class ArmKind(str, Enum):
    """How persisted output from one benchmark arm should be interpreted."""

    PREFLIGHT_STATIC = "preflight_static"
    DIRECT_VLLM = "direct_vllm"
    GENERIC = "generic"


@dataclass(frozen=True)
class ArmSpec:
    """One command and its optional machine-readable result artifact."""

    name: str
    kind: ArmKind
    command: tuple[str, ...]
    result_path: Path | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("benchmark arm name must not be empty")
        if not self.command or not all(
            isinstance(item, str) and item for item in self.command
        ):
            raise ValueError(f"benchmark arm {self.name!r} has an invalid command")


@dataclass(frozen=True)
class _Sample:
    observed_at: float
    memory_used_mib: tuple[float, ...] | None
    utilization_fraction: tuple[float, ...] | None


def _unknown(reason: str) -> dict[str, Any]:
    return {"status": "UNKNOWN", "value": None, "reason": reason}


def _observed(value: Any, method: str) -> dict[str, Any]:
    return {"status": "OBSERVED", "value": value, "method": method}


def _estimated(value: Any, method: str) -> dict[str, Any]:
    return {"status": "ESTIMATED", "value": value, "method": method}


def _load_object(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _numbers(value: Any, *, maximum: float | None = None) -> tuple[float, ...] | None:
    values = value if isinstance(value, list) else [value]
    if not values:
        return None
    result: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        number = float(item)
        if number < 0 or (maximum is not None and number > maximum):
            return None
        result.append(number)
    return tuple(result)


def _parse_sample(text: str, observed_at: float) -> _Sample | None:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        payload = json.loads(lines[-1])
    except ValueError:
        return None
    if not isinstance(payload, Mapping):
        return None

    memory = _numbers(payload.get("memory_used_mib"))
    utilization = _numbers(
        payload.get("gpu_utilization_fraction"),
        maximum=1.0,
    )
    if utilization is None:
        percentages = _numbers(
            payload.get("gpu_utilization_percent"),
            maximum=100.0,
        )
        if percentages is not None:
            utilization = tuple(value / 100.0 for value in percentages)
    if memory is None and utilization is None:
        return None
    return _Sample(
        observed_at=observed_at,
        memory_used_mib=memory,
        utilization_fraction=utilization,
    )


class _Sampler:
    """Run an explicit JSON-producing sampler command in a background thread."""

    def __init__(
        self,
        command: tuple[str, ...] | None,
        *,
        interval_seconds: float,
        environment: Mapping[str, str],
    ) -> None:
        self.command = command
        self.interval_seconds = interval_seconds
        self.environment = dict(environment)
        self.samples: list[_Sample] = []
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.command is None:
            return
        self._thread = threading.Thread(
            target=self._loop,
            name="metax-benchmark-sampler",
            daemon=True,
        )
        self._thread.start()

    def _loop(self) -> None:
        assert self.command is not None
        while not self._stop.is_set():
            try:
                completed = subprocess.run(
                    self.command,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=max(0.5, min(5.0, self.interval_seconds * 2)),
                    env=self.environment,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                if len(self.errors) < 10:
                    self.errors.append(f"{type(exc).__name__}: {exc}")
            else:
                sample = (
                    _parse_sample(completed.stdout, time.monotonic())
                    if completed.returncode == 0
                    else None
                )
                if sample is not None:
                    self.samples.append(sample)
                elif len(self.errors) < 10:
                    detail = completed.stderr.strip() or "invalid sampler JSON"
                    self.errors.append(detail[-500:])
            self._stop.wait(self.interval_seconds)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 3))

    def metrics(self, *, started: float, finished: float) -> dict[str, Any]:
        if self.command is None:
            reason = "no sampler command was configured"
            return {
                "peak_memory_mib": _unknown(reason),
                "gpu_seconds": _unknown(reason),
                "sample_count": 0,
                "errors": [],
            }

        memory_samples = [
            sample.memory_used_mib
            for sample in self.samples
            if sample.memory_used_mib is not None
        ]
        if memory_samples:
            width = max(len(values) for values in memory_samples)
            per_device = [
                max(
                    values[index]
                    for values in memory_samples
                    if index < len(values)
                )
                for index in range(width)
            ]
            peak_memory = _observed(
                {
                    "per_device": per_device,
                    "peak_total": max(sum(values) for values in memory_samples),
                    "unit": "MiB",
                },
                "periodic external sampler",
            )
        else:
            peak_memory = _unknown("sampler produced no valid memory samples")

        utilization_samples = [
            sample
            for sample in self.samples
            if sample.utilization_fraction is not None
        ]
        if utilization_samples and finished >= started:
            total = 0.0
            current = utilization_samples[0]
            previous_time = started
            for sample in utilization_samples[1:]:
                boundary = min(max(sample.observed_at, previous_time), finished)
                assert current.utilization_fraction is not None
                total += sum(current.utilization_fraction) * (
                    boundary - previous_time
                )
                current = sample
                previous_time = boundary
            assert current.utilization_fraction is not None
            total += sum(current.utilization_fraction) * (
                finished - previous_time
            )
            gpu_seconds = _estimated(
                round(max(total, 0.0), 6),
                "left-hold integration of sampled per-device utilization",
            )
        else:
            gpu_seconds = _unknown(
                "sampler produced no valid utilization samples"
            )
        return {
            "peak_memory_mib": peak_memory,
            "gpu_seconds": gpu_seconds,
            "sample_count": len(self.samples),
            "errors": self.errors,
        }


def _terminate_process_group(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
        process.wait(timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        with suppress(OSError):
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=2)


def _reader(
    stream: Any,
    messages: queue.Queue[tuple[float, str] | None],
) -> None:
    try:
        for line in iter(stream.readline, ""):
            messages.put((time.monotonic(), line))
    finally:
        messages.put(None)


def _stream_classification(text: str) -> dict[str, Any]:
    return classify_runtime_error(text[-_OUTPUT_TAIL_LIMIT:])


def _run_command(
    spec: ArmSpec,
    *,
    timeout_seconds: float,
    sampler_command: tuple[str, ...] | None,
    sampler_interval_seconds: float,
    environment: Mapping[str, str],
) -> dict[str, Any]:
    started = time.monotonic()
    sampler = _Sampler(
        sampler_command,
        interval_seconds=sampler_interval_seconds,
        environment=environment,
    )
    sampler.start()
    output_parts: list[str] = []
    first_diagnostic_at: float | None = None
    first_diagnostic_basis: str | None = None
    timed_out = False
    launch_error: str | None = None
    returncode: int | None = None

    try:
        process = subprocess.Popen(
            spec.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            env=dict(environment),
            start_new_session=(os.name == "posix"),
        )
    except OSError as exc:
        launch_error = f"{type(exc).__name__}: {exc}"
        process = None

    if process is not None:
        assert process.stdout is not None
        messages: queue.Queue[tuple[float, str] | None] = queue.Queue()
        reader = threading.Thread(
            target=_reader,
            args=(process.stdout, messages),
            name=f"metax-benchmark-{spec.name}-reader",
            daemon=True,
        )
        reader.start()
        deadline = started + timeout_seconds
        reader_finished = False
        process_finished_at: float | None = None
        while True:
            now = time.monotonic()
            if process.poll() is None and now >= deadline:
                timed_out = True
                _terminate_process_group(process)
            try:
                message = messages.get(timeout=0.05)
            except queue.Empty:
                message = ()
            if message is None:
                reader_finished = True
            elif message:
                observed_at, line = message
                output_parts.append(line)
                tail = "".join(output_parts)[-_OUTPUT_TAIL_LIMIT:]
                marker = "METAX_BENCHMARK_DIAGNOSTIC:"
                classified = _stream_classification(tail)
                actionable = (
                    marker in line
                    or classified["category"] != "UNCLASSIFIED_RUNTIME"
                )
                if actionable and first_diagnostic_at is None:
                    first_diagnostic_at = observed_at
                    first_diagnostic_basis = (
                        "explicit marker"
                        if marker in line
                        else f"stream classifier:{classified['category']}"
                    )
            if process.poll() is not None:
                process_finished_at = process_finished_at or time.monotonic()
                if reader_finished or (
                    messages.empty()
                    and time.monotonic() - process_finished_at >= 0.1
                ):
                    break
        returncode = 124 if timed_out else process.returncode
        reader.join(timeout=1)
        while True:
            try:
                message = messages.get_nowait()
            except queue.Empty:
                break
            if message:
                _, line = message
                output_parts.append(line)
        process.stdout.close()

    finished = time.monotonic()
    sampler.stop()
    output_tail = "".join(output_parts)[-_OUTPUT_TAIL_LIMIT:]
    return {
        "command": list(spec.command),
        "started_monotonic": started,
        "finished_monotonic": finished,
        "wall_time_seconds": round(finished - started, 6),
        "returncode": returncode,
        "timed_out": timed_out,
        "launch_error": launch_error,
        "output_tail": output_tail,
        "stream_classification": _stream_classification(output_tail),
        "first_diagnostic_at": first_diagnostic_at,
        "first_diagnostic_basis": first_diagnostic_basis,
        "metrics": sampler.metrics(started=started, finished=finished),
    }


def _preflight_classification(
    report: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    decision = report.get("decision")
    decision = decision if isinstance(decision, Mapping) else {}
    value = decision.get("final_decision") or decision.get("status")
    status = str(value or "UNKNOWN").upper()
    if status in {"BLOCKED", "FAIL"}:
        findings = report.get("findings")
        findings = findings if isinstance(findings, list) else []
        decisive = next(
            (
                item
                for item in findings
                if isinstance(item, Mapping) and item.get("status") == "FAIL"
            ),
            {},
        )
        return "FAIL", {
            "category": "PREFLIGHT_BLOCKER",
            "status": "FAIL",
            "rule_id": decisive.get("rule_id"),
            "suggestion": decisive.get("remediation"),
        }
    if status == "NO_KNOWN_BLOCKER":
        return "NO_KNOWN_BLOCKER", {
            "category": "NO_KNOWN_BLOCKER",
            "status": "UNKNOWN",
            "rule_id": None,
            "suggestion": None,
        }
    if status in {"OBSERVED_RUNTIME_PASS", "PASS"}:
        return "PASS", {
            "category": "NONE",
            "status": "PASS",
            "rule_id": None,
            "suggestion": None,
        }
    return "UNKNOWN", {
        "category": "PREFLIGHT_INCONCLUSIVE",
        "status": "UNKNOWN",
        "rule_id": None,
        "suggestion": None,
    }


def _direct_classification(
    result: Mapping[str, Any],
    output_tail: str,
) -> tuple[str, dict[str, Any]]:
    if result.get("status") == "PASS":
        return "PASS", {
            "category": "NONE",
            "status": "PASS",
            "matched_pattern": None,
            "suggestion": None,
        }
    error_text = "\n".join(
        (
            str(result.get("error") or ""),
            str(result.get("traceback") or ""),
            output_tail,
        )
    )
    classified = classify_runtime_error(error_text)
    return str(classified["status"]), classified


def _phase_boundaries(
    spec: ArmSpec,
    *,
    outcome: str,
    artifact: Mapping[str, Any],
    timed_out: bool,
    launch_error: str | None,
) -> tuple[str, str]:
    if timed_out or launch_error:
        return "UNKNOWN", "UNKNOWN"
    if spec.kind is ArmKind.PREFLIGHT_STATIC:
        if outcome == "FAIL":
            # The default arm intentionally omits --run-runtime, so a report
            # blocker was emitted before an engine or weight payload load.
            return "YES", "YES"
        # This arm never attempts an engine.  Without an observed failure, the
        # two "failure before" questions are not answered by the run.
        return "UNKNOWN", "UNKNOWN"
    if spec.kind is ArmKind.DIRECT_VLLM:
        if outcome == "PASS":
            return "NO", "NO"
        phases = artifact.get("phases")
        phases = phases if isinstance(phases, Mapping) else {}
        initialization = phases.get("initialization")
        initialization = (
            initialization if isinstance(initialization, Mapping) else {}
        )
        weight_load = phases.get("weight_load")
        weight_load = weight_load if isinstance(weight_load, Mapping) else {}
        before_engine = (
            "NO"
            if initialization.get("status") == "PASS"
            else "UNKNOWN"
        )
        before_weights = (
            "NO"
            if weight_load.get("status") == "PASS"
            else "UNKNOWN"
        )
        return before_engine, before_weights
    if outcome == "PASS":
        return "NO", "NO"
    return "UNKNOWN", "UNKNOWN"


def _interpret_arm(spec: ArmSpec, raw: dict[str, Any]) -> dict[str, Any]:
    artifact = _load_object(spec.result_path)
    if raw["timed_out"]:
        outcome = "UNKNOWN"
        classification = {
            "category": "TIMEOUT",
            "status": "UNKNOWN",
            "matched_pattern": None,
            "suggestion": "Inspect the retained output and retry with a reviewed timeout.",
        }
    elif raw["launch_error"]:
        outcome = "UNKNOWN"
        classification = {
            "category": "LAUNCH_ERROR",
            "status": "UNKNOWN",
            "matched_pattern": None,
            "suggestion": "Verify the command and Python environment.",
        }
    elif spec.kind is ArmKind.PREFLIGHT_STATIC and artifact:
        outcome, classification = _preflight_classification(artifact)
    elif spec.kind is ArmKind.DIRECT_VLLM and artifact:
        outcome, classification = _direct_classification(
            artifact,
            str(raw["output_tail"]),
        )
    else:
        classification = raw["stream_classification"]
        if raw["returncode"] == 0:
            outcome = "PASS"
            if classification["category"] == "UNCLASSIFIED_RUNTIME":
                classification = {
                    **classification,
                    "category": "NONE",
                    "status": "PASS",
                }
        else:
            outcome = str(classification["status"])

    first_at = raw["first_diagnostic_at"]
    first_basis = raw["first_diagnostic_basis"]
    if (
        first_at is None
        and classification["category"] not in {"NONE", "UNCLASSIFIED_RUNTIME"}
    ):
        first_at = raw["finished_monotonic"]
        first_basis = "persisted result classification"
    first_diagnostic = (
        _observed(
            round(max(float(first_at) - raw["started_monotonic"], 0.0), 6),
            str(first_basis),
        )
        if first_at is not None
        else _unknown("no actionable diagnostic was identified")
    )
    before_engine, before_weights = _phase_boundaries(
        spec,
        outcome=outcome,
        artifact=artifact,
        timed_out=bool(raw["timed_out"]),
        launch_error=raw["launch_error"],
    )
    exit_category = (
        "TIMEOUT"
        if raw["timed_out"]
        else "LAUNCH_ERROR"
        if raw["launch_error"]
        else "ZERO"
        if raw["returncode"] == 0
        else "NONZERO"
    )
    return {
        "kind": spec.kind.value,
        "command": raw["command"],
        "outcome": outcome,
        "wall_time_seconds": raw["wall_time_seconds"],
        "first_actionable_diagnostic_seconds": first_diagnostic,
        "failure_before_engine_creation": before_engine,
        "failure_before_full_weight_load": before_weights,
        "peak_memory_mib": raw["metrics"]["peak_memory_mib"],
        "gpu_seconds": raw["metrics"]["gpu_seconds"],
        "sampler": {
            "sample_count": raw["metrics"]["sample_count"],
            "errors": raw["metrics"]["errors"],
        },
        "exit": {
            "category": exit_category,
            "returncode": raw["returncode"],
            "timed_out": raw["timed_out"],
            "launch_error": raw["launch_error"],
        },
        "error_classification": classification,
        "result_artifact": str(spec.result_path) if spec.result_path else None,
        "output_tail": raw["output_tail"],
    }


def _metric_value(metric: Any) -> float | None:
    if not isinstance(metric, Mapping) or metric.get("status") == "UNKNOWN":
        return None
    value = metric.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _difference(
    first: float | None,
    second: float | None,
    *,
    meaning: str,
) -> dict[str, Any]:
    if first is None or second is None:
        return _unknown("both A and B metrics are required")
    return _observed(round(second - first, 6), meaning)


def _comparison(arms: Mapping[str, Any]) -> dict[str, Any]:
    preflight = arms.get("preflight")
    baseline = arms.get("direct_vllm")
    if not isinstance(preflight, Mapping) or not isinstance(baseline, Mapping):
        return {"status": "UNKNOWN", "reason": "required arms are missing"}
    return {
        "status": "OBSERVED",
        "wall_time_saved_seconds": _difference(
            float(preflight["wall_time_seconds"]),
            float(baseline["wall_time_seconds"]),
            meaning="direct_vllm minus preflight",
        ),
        "actionable_diagnostic_time_saved_seconds": _difference(
            _metric_value(preflight.get("first_actionable_diagnostic_seconds")),
            _metric_value(baseline.get("first_actionable_diagnostic_seconds")),
            meaning="direct_vllm minus preflight",
        ),
        "gpu_seconds_saved": _difference(
            _metric_value(preflight.get("gpu_seconds")),
            _metric_value(baseline.get("gpu_seconds")),
            meaning="direct_vllm minus preflight",
        ),
    }


def build_default_arms(
    *,
    python_executable: str,
    model: str,
    artifact_root: Path,
    tensor_parallel_size: int,
    max_model_len: int,
    capabilities: Path | None = None,
    preflight_first: bool = True,
) -> tuple[ArmSpec, ArmSpec]:
    """Build same-model/config arms without loading any model or GPU package."""

    preflight_dir = artifact_root / "preflight"
    preflight_report = preflight_dir / "report.json"
    preflight_command = [
        python_executable,
        "-m",
        "metax_model_preflight",
        "doctor",
        model,
        "--output-dir",
        str(preflight_dir),
        "--probe-hardware",
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--max-model-len",
        str(max_model_len),
    ]
    if capabilities is not None:
        preflight_command.extend(("--capabilities", str(capabilities)))

    direct_dir = artifact_root / "direct-vllm"
    direct_result = direct_dir / "runtime-result.json"
    direct_command = (
        python_executable,
        "-m",
        "metax_model_preflight.runtime.worker",
        "--model",
        model,
        "--result",
        str(direct_result),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--max-model-len",
        str(max_model_len),
    )
    preflight = ArmSpec(
        name="preflight",
        kind=ArmKind.PREFLIGHT_STATIC,
        command=tuple(preflight_command),
        result_path=preflight_report,
    )
    direct = ArmSpec(
        name="direct_vllm",
        kind=ArmKind.DIRECT_VLLM,
        command=direct_command,
        result_path=direct_result,
    )
    return (preflight, direct) if preflight_first else (direct, preflight)


def run_ab_benchmark(
    *,
    case_id: str,
    arms: Sequence[ArmSpec],
    output_path: Path,
    timeout_seconds: float,
    sampler_command: Sequence[str] | None = None,
    sampler_interval_seconds: float = 1.0,
    execute: bool = False,
    configuration: Mapping[str, Any] | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return a dry-run plan or explicitly execute both benchmark arms.

    Dry-run is the default and performs no filesystem writes or subprocess
    launches.  Execution refuses to start unless ``METAX_PREFLIGHT_ENABLE_GPU``
    is exactly ``1``.
    """

    if not case_id:
        raise ValueError("case_id must not be empty")
    if len(arms) != 2 or {arm.name for arm in arms} != {
        "preflight",
        "direct_vllm",
    }:
        raise ValueError("exactly preflight and direct_vllm arms are required")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if sampler_interval_seconds <= 0:
        raise ValueError("sampler_interval_seconds must be positive")
    sampler = tuple(sampler_command) if sampler_command is not None else None
    if sampler is not None and (
        not sampler or not all(isinstance(item, str) and item for item in sampler)
    ):
        raise ValueError("sampler_command must be a non-empty argv sequence")

    plan: dict[str, Any] = {
        "format": BENCHMARK_FORMAT,
        "case_id": case_id,
        "dry_run": not execute,
        "configuration": dict(configuration or {}),
        "order": [arm.name for arm in arms],
        "timeout_seconds_per_arm": timeout_seconds,
        "sampler": {
            "command": list(sampler) if sampler else None,
            "interval_seconds": sampler_interval_seconds,
        },
        "arms": {
            arm.name: {
                "kind": arm.kind.value,
                "command": list(arm.command),
                "result_artifact": (
                    str(arm.result_path) if arm.result_path else None
                ),
                "outcome": "NOT_RUN",
            }
            for arm in arms
        },
        "output_path": str(output_path),
    }
    if not execute:
        return redact(plan)

    selected_environment = dict(environment or os.environ)
    if selected_environment.get(GPU_GATE) != "1":
        raise PermissionError(
            f"benchmark execution is locked because {GPU_GATE}=1 is not set"
        )

    resolved_output = output_path.expanduser().resolve()
    if resolved_output in {Path("/"), Path.home()}:
        raise ValueError("refusing broad benchmark output path")
    if resolved_output.exists():
        raise FileExistsError(f"benchmark output already exists: {resolved_output}")
    for arm in arms:
        if arm.result_path is not None and arm.result_path.exists():
            raise FileExistsError(
                f"benchmark result artifact already exists: {arm.result_path}"
            )

    started_at = datetime.now(timezone.utc).isoformat()
    observations: dict[str, Any] = {}
    for arm in arms:
        if arm.result_path is not None:
            arm.result_path.parent.mkdir(parents=True, exist_ok=True)
        raw = _run_command(
            arm,
            timeout_seconds=timeout_seconds,
            sampler_command=sampler,
            sampler_interval_seconds=sampler_interval_seconds,
            environment=selected_environment,
        )
        observations[arm.name] = _interpret_arm(arm, raw)

    report = redact(
        {
            **plan,
            "dry_run": False,
            "started_at": started_at,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "arms": observations,
            "comparison": _comparison(observations),
            "limitations": [
                "GPU-seconds is a sampled estimate, not a hardware counter.",
                (
                    "Engine and full-weight boundaries remain UNKNOWN unless the "
                    "arm produced explicit phase evidence."
                ),
                "A bounded runtime pass is not a production deployment guarantee.",
            ],
        }
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved_output.with_suffix(resolved_output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(resolved_output)
    return report
