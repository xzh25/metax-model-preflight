"""CPU-safe A/B benchmark harness for preflight versus direct vLLM startup.

The harness launches commands only when both its ``execute`` argument and the
existing GPU environment gate are enabled.  It does not import vLLM, torch, or
accelerator libraries in the parent process.
"""

from __future__ import annotations

import json
import math
import os
import queue
import signal
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

from jsonschema import Draft202012Validator

from .checks.tp_contracts import normalize_stable_version
from .runtime.classifier import classify_runtime_error
from .runtime.protocol import (
    REQUIRED_RUNTIME_PHASES,
    runtime_evidence_gaps,
    runtime_evidence_passes,
)
from .schema_paths import SchemaResourceError, schema_path
from .util import redact

GPU_GATE = "METAX_PREFLIGHT_ENABLE_GPU"
BENCHMARK_FORMAT = "metax-preflight-ab-benchmark/0.1"
_OUTPUT_TAIL_LIMIT = 32_000
_READ_CHUNK_SIZE = 8_192
_STREAM_QUEUE_CHUNKS = 4
_LINT_SCHEMA_NAME = "lint-report.schema.json"
_LINT_SCHEMA_ID = "urn:metax:model-preflight:schema:lint-report:1.0.0"
_LINT_EXIT_CODES = {"PASS": 0, "FAIL": 1, "UNKNOWN": 3}


class ArmKind(str, Enum):
    """How persisted output from one benchmark arm should be interpreted."""

    PREFLIGHT_LINT = "preflight_lint"
    # Retained for historical doctor reports supplied by callers/tests.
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
    target_vllm_version: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("benchmark arm name must not be empty")
        if not self.command or not all(
            isinstance(item, str) and item for item in self.command
        ):
            raise ValueError(f"benchmark arm {self.name!r} has an invalid command")
        if self.target_vllm_version is not None and (
            not isinstance(self.target_vllm_version, str)
            or not self.target_vllm_version.strip()
        ):
            raise ValueError("target_vllm_version must be a non-empty string")


@dataclass(frozen=True)
class _Sample:
    observed_at: float
    memory_used_mib: tuple[float, ...] | None
    utilization_fraction: tuple[float, ...] | None


class _LintProtocolError(ValueError):
    """The lint subprocess did not honor its public JSON/exit-code contract."""


class _BoundedTail:
    """Retain the last bytes from both streams without repeated full joins."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._parts: deque[bytes] = deque()
        self._size = 0

    def append(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._parts.append(chunk)
        self._size += len(chunk)
        while self._size > self.limit and self._parts:
            excess = self._size - self.limit
            first = self._parts[0]
            if len(first) <= excess:
                self._parts.popleft()
                self._size -= len(first)
            else:
                self._parts[0] = first[excess:]
                self._size -= excess

    def text(self) -> str:
        return b"".join(self._parts).decode("utf-8", errors="replace")


def _unknown(reason: str) -> dict[str, Any]:
    return {"status": "UNKNOWN", "value": None, "reason": reason}


def _observed(value: Any, method: str) -> dict[str, Any]:
    return {"status": "OBSERVED", "value": value, "method": method}


def _estimated(value: Any, method: str) -> dict[str, Any]:
    return {"status": "ESTIMATED", "value": value, "method": method}


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _reject_duplicate_json_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key is forbidden: {key!r}")
        result[key] = value
    return result


def _parse_finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number is forbidden: {value}")
    return number


def _strict_json_loads(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_json_float,
        object_pairs_hook=_reject_duplicate_json_keys,
    )


def _load_object(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        value = _strict_json_loads(path.read_text(encoding="utf-8"))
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
        if (
            not math.isfinite(number)
            or number < 0
            or (maximum is not None and number > maximum)
        ):
            return None
        result.append(number)
    if not math.isfinite(sum(result)):
        return None
    return tuple(result)


def _positive_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0
    )


def _parse_sample(text: str, observed_at: float) -> _Sample | None:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        payload = _strict_json_loads(lines[-1])
    except ValueError:
        return None
    if not isinstance(payload, Mapping):
        return None

    memory = None
    if "memory_used_mib" in payload:
        memory = _numbers(payload["memory_used_mib"])
        if memory is None:
            return None

    utilization = None
    if "gpu_utilization_fraction" in payload:
        utilization = _numbers(
            payload["gpu_utilization_fraction"],
            maximum=1.0,
        )
        if utilization is None:
            return None
        if "gpu_utilization_percent" in payload and _numbers(
            payload["gpu_utilization_percent"],
            maximum=100.0,
        ) is None:
            return None
    elif "gpu_utilization_percent" in payload:
        percentages = _numbers(
            payload["gpu_utilization_percent"],
            maximum=100.0,
        )
        if percentages is None:
            return None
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

    def sample_once(self) -> None:
        """Collect one timestamped sample without starting the background loop."""

        assert self.command is not None
        try:
            completed = subprocess.run(
                self.command,
                check=False,
                capture_output=True,
                text=True,
                errors="replace",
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

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval_seconds)

    def stop(self) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(
                timeout=min(
                    5.0,
                    max(1.0, self.interval_seconds * 3),
                )
            )
        stopped = self._thread is None or not self._thread.is_alive()
        if not stopped and len(self.errors) < 10:
            self.errors.append(
                "sampler thread did not stop within the bounded join window"
            )
        return stopped

    def metrics(self, *, started: float, finished: float) -> dict[str, Any]:
        window_seconds = max(finished - started, 0.0)
        if self.command is None:
            reason = "no sampler command was configured"
            return {
                "peak_memory_mib": _unknown(reason),
                "gpu_seconds": _unknown(reason),
                "sample_count": 0,
                "errors": [],
                "coverage": {
                    "status": "UNKNOWN",
                    "reason": reason,
                    "window_seconds": round(window_seconds, 6),
                    "in_window_sample_count": 0,
                    "utilization_sample_count": 0,
                    "interval_count": 0,
                    "covered_seconds": 0.0,
                    "fraction": 0.0,
                    "left_boundary_observed": False,
                    "right_boundary_observed": False,
                    "complete": False,
                },
            }

        in_window = sorted(
            (
                sample
                for sample in self.samples
                if started <= sample.observed_at <= finished
            ),
            key=lambda sample: sample.observed_at,
        )
        memory_samples = [
            sample.memory_used_mib
            for sample in in_window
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

        all_utilization_samples = [
            sample
            for sample in sorted(
                self.samples,
                key=lambda candidate: candidate.observed_at,
            )
            if sample.utilization_fraction is not None
        ]
        in_window_utilization = [
            sample
            for sample in all_utilization_samples
            if started <= sample.observed_at <= finished
        ]
        left_sample = next(
            (
                sample
                for sample in reversed(all_utilization_samples)
                if sample.observed_at <= started
            ),
            None,
        )
        right_sample = next(
            (
                sample
                for sample in all_utilization_samples
                if sample.observed_at >= finished
            ),
            None,
        )
        integration_samples = sorted(
            {
                sample.observed_at: sample
                for sample in (
                    *([left_sample] if left_sample is not None else []),
                    *in_window_utilization,
                    *([right_sample] if right_sample is not None else []),
                )
            }.values(),
            key=lambda sample: sample.observed_at,
        )
        intervals: list[tuple[_Sample, float]] = []
        for current, following in zip(
            integration_samples,
            integration_samples[1:],
            strict=False,
        ):
            interval_started = max(current.observed_at, started)
            interval_finished = min(following.observed_at, finished)
            duration = max(interval_finished - interval_started, 0.0)
            if duration > 0:
                intervals.append((current, duration))
        interval_count = len(intervals)
        covered_seconds = sum(duration for _, duration in intervals)
        left_boundary_observed = left_sample is not None
        right_boundary_observed = right_sample is not None
        coverage_fraction = (
            min(max(covered_seconds / window_seconds, 0.0), 1.0)
            if window_seconds > 0
            else 0.0
        )
        coverage = {
            "status": "OBSERVED",
            "window_seconds": round(window_seconds, 6),
            "in_window_sample_count": len(in_window),
            "utilization_sample_count": len(integration_samples),
            "in_window_utilization_sample_count": len(
                in_window_utilization
            ),
            "interval_count": interval_count,
            "covered_seconds": round(covered_seconds, 6),
            "fraction": round(coverage_fraction, 6),
            "left_boundary_observed": left_boundary_observed,
            "right_boundary_observed": right_boundary_observed,
            "complete": (
                interval_count > 0
                and left_boundary_observed
                and right_boundary_observed
                and bool(in_window_utilization)
                and coverage_fraction >= 1.0 - 1e-9
            ),
            "method": (
                "left-hold integration over adjacent samples bracketed around "
                "the measured window and clipped to its boundaries"
            ),
        }
        if interval_count:
            total = 0.0
            for current, duration in intervals:
                assert current.utilization_fraction is not None
                total += sum(current.utilization_fraction) * duration
            gpu_seconds = _estimated(
                round(max(total, 0.0), 6),
                (
                    "left-hold integration over observed adjacent samples "
                    "clipped to the measured arm window"
                ),
            )
        else:
            gpu_seconds = _unknown(
                "at least two in-window utilization samples are required"
            )
        return {
            "peak_memory_mib": peak_memory,
            "gpu_seconds": gpu_seconds,
            "sample_count": len(self.samples),
            "errors": self.errors,
            "coverage": coverage,
        }


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    """Terminate the leader and any children still holding inherited pipes."""

    if os.name == "posix":
        with suppress(OSError):
            os.killpg(process.pid, signal.SIGTERM)
        if process.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=2)
        # The group leader can exit while a child still owns stdout/stderr.
        # Kill the remaining group before waiting for both reader EOF markers.
        with suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
        if process.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=2)
    else:
        if process.poll() is None:
            with suppress(OSError):
                process.terminate()
        try:
            if process.poll() is None:
                process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            with suppress(OSError):
                process.kill()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=2)


def _reader(
    stream: BinaryIO,
    messages: queue.Queue[tuple[float, str, bytes | None]],
    stream_name: str,
    *,
    copy_to: BinaryIO | None,
    errors: list[str],
) -> None:
    try:
        while True:
            chunk = stream.read(_READ_CHUNK_SIZE)
            if not chunk:
                break
            if copy_to is not None:
                copy_to.write(chunk)
            messages.put((time.monotonic(), stream_name, chunk))
        if copy_to is not None:
            copy_to.flush()
            os.fsync(copy_to.fileno())
    except (OSError, ValueError) as exc:
        errors.append(f"{stream_name} reader: {type(exc).__name__}: {exc}")
    finally:
        messages.put((time.monotonic(), stream_name, None))


def _stream_classification(text: str) -> dict[str, Any]:
    return classify_runtime_error(text[-_OUTPUT_TAIL_LIMIT:])


@lru_cache(maxsize=1)
def _lint_report_validator() -> Draft202012Validator:
    try:
        path = schema_path(_LINT_SCHEMA_NAME)
        schema = _strict_json_loads(path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        return Draft202012Validator(schema)
    except (OSError, ValueError, SchemaResourceError) as exc:
        raise _LintProtocolError(
            f"cannot load official lint schema: {type(exc).__name__}: {exc}"
        ) from exc
    except Exception as exc:
        raise _LintProtocolError(
            f"official lint schema is invalid: {type(exc).__name__}: {exc}"
        ) from exc


def _validate_lint_stdout(
    path: Path,
    *,
    returncode: int | None,
) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(
                stream,
                parse_constant=_reject_json_constant,
                parse_float=_parse_finite_json_float,
                object_pairs_hook=_reject_duplicate_json_keys,
            )
    except (OSError, ValueError) as exc:
        raise _LintProtocolError(
            f"lint stdout is not one UTF-8 JSON document: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise _LintProtocolError("lint stdout JSON root must be an object")
    first_error = next(_lint_report_validator().iter_errors(payload), None)
    if first_error is not None:
        location = (
            "/".join(str(item) for item in first_error.absolute_path)
            or "<root>"
        )
        raise _LintProtocolError(
            f"lint stdout violates {_LINT_SCHEMA_NAME} at {location}: "
            f"{first_error.message}"
        )
    if payload.get("$schema") != _LINT_SCHEMA_ID or payload.get("command") != "lint":
        # The official schema currently enforces both constants. Keep this
        # explicit guard so protocol intent remains visible if the schema evolves.
        raise _LintProtocolError("lint stdout has an unexpected schema or command")
    status = payload.get("status")
    expected_returncode = _LINT_EXIT_CODES.get(str(status))
    if expected_returncode is None or returncode != expected_returncode:
        raise _LintProtocolError(
            f"lint status {status!r} requires exit {expected_returncode}, "
            f"observed {returncode}"
        )
    counts = {
        candidate: sum(
            finding.get("status") == candidate
            for finding in payload["findings"]
        )
        for candidate in _LINT_EXIT_CODES
    }
    reported_counts = payload["statistics"]["finding_counts"]
    if reported_counts != counts:
        raise _LintProtocolError(
            f"lint finding counts are inconsistent: reported "
            f"{reported_counts!r}, recomputed {counts!r}"
        )
    aggregate = (
        "FAIL"
        if counts["FAIL"]
        else "UNKNOWN"
        if counts["UNKNOWN"]
        else "PASS"
    )
    if status != aggregate:
        raise _LintProtocolError(
            f"lint status {status!r} disagrees with recomputed aggregate "
            f"{aggregate!r}"
        )
    return payload


def _load_direct_artifact(path: Path | None) -> tuple[dict[str, Any], str | None]:
    if path is None:
        return {}, "direct_vllm arm has no result artifact path"
    try:
        payload = _strict_json_loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, f"direct runtime artifact is missing: {path}"
    except (OSError, ValueError) as exc:
        return (
            {},
            (
                "direct runtime artifact is not one UTF-8 JSON document: "
                f"{type(exc).__name__}: {exc}"
            ),
        )
    if not isinstance(payload, dict):
        return {}, "direct runtime artifact JSON root must be an object"
    return payload, None


def _runtime_structure_error(payload: Mapping[str, Any]) -> str | None:
    runtime_versions = payload.get("runtime_versions")
    if not isinstance(runtime_versions, Mapping):
        return "direct runtime artifact runtime_versions must be an object"
    if runtime_versions.get("source") != "importlib.metadata":
        return "direct runtime artifact has an invalid runtime version source"
    distributions = runtime_versions.get("distributions")
    if not isinstance(distributions, Mapping):
        return "direct runtime distribution versions must be an object"
    for distribution_name in ("vllm", "vllm-metax"):
        record = distributions.get(distribution_name)
        if not isinstance(record, Mapping):
            return (
                "direct runtime artifact is missing distribution metadata for "
                f"{distribution_name}"
            )
        version = record.get("version")
        if version is not None and not isinstance(version, str):
            return (
                f"direct runtime version for {distribution_name} must be "
                "a string or null"
            )
        available = record.get("available")
        if not isinstance(available, bool):
            return (
                f"direct runtime availability for {distribution_name} "
                "must be boolean"
            )
        if available != (version is not None):
            return (
                f"direct runtime availability for {distribution_name} "
                "disagrees with its version"
            )
        error = record.get("error")
        if error is not None and not isinstance(error, str):
            return (
                f"direct runtime metadata error for {distribution_name} "
                "must be a string or null"
            )

    phases = payload.get("phases")
    if not isinstance(phases, Mapping):
        return "direct runtime artifact phases must be an object"
    for phase_name in REQUIRED_RUNTIME_PHASES:
        phase = phases.get(phase_name)
        if not isinstance(phase, Mapping):
            return f"direct runtime artifact is missing phase {phase_name}"
        if phase.get("status") not in {"PASS", "UNKNOWN"}:
            return (
                f"direct runtime phase {phase_name} has invalid status "
                f"{phase.get('status')!r}"
            )

    worker = payload.get("worker")
    if not isinstance(worker, Mapping):
        return "direct runtime artifact worker lifecycle must be an object"
    for field in ("workload_completed", "completion_recorded"):
        if not isinstance(worker.get(field), bool):
            return f"direct runtime worker lifecycle field {field} must be boolean"
    cleanup = worker.get("cleanup")
    if not isinstance(cleanup, Mapping):
        return "direct runtime worker cleanup lifecycle must be an object"
    for field in ("attempted", "completed"):
        if not isinstance(cleanup.get(field), bool):
            return f"direct runtime cleanup field {field} must be boolean"
    return None


def _runtime_version_binding(
    spec: ArmSpec,
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    expected_raw = spec.target_vllm_version
    expected_normalized = (
        normalize_stable_version(expected_raw)
        if expected_raw is not None
        else None
    )
    runtime_versions = artifact.get("runtime_versions")
    runtime_versions = (
        runtime_versions if isinstance(runtime_versions, Mapping) else {}
    )
    distributions = runtime_versions.get("distributions")
    distributions = (
        distributions if isinstance(distributions, Mapping) else {}
    )

    actual_records: list[dict[str, str | None]] = []
    for distribution_name in ("vllm", "vllm-metax"):
        record = distributions.get(distribution_name)
        record = record if isinstance(record, Mapping) else {}
        version = record.get("version")
        if isinstance(version, str) and version:
            actual_records.append(
                {
                    "distribution": distribution_name,
                    "raw": version,
                    "normalized": normalize_stable_version(version),
                }
            )
    normalized_versions = {
        str(record["normalized"])
        for record in actual_records
        if record["normalized"] is not None
    }
    unnormalized_distributions = [
        str(record["distribution"])
        for record in actual_records
        if record["normalized"] is None
    ]
    primary = actual_records[0] if actual_records else {}
    actual_normalized = (
        next(iter(normalized_versions))
        if len(normalized_versions) == 1
        and not unnormalized_distributions
        else None
    )

    if expected_raw is None:
        status = "UNKNOWN"
        reason = "an explicit target vLLM version is required for A/B comparison"
    elif expected_normalized is None:
        status = "UNKNOWN"
        reason = "target vLLM version is not a stable X.Y.Z version"
    elif len(normalized_versions) > 1:
        status = "MISMATCH"
        reason = "reported vllm and vllm-metax distribution versions disagree"
    elif unnormalized_distributions:
        status = "UNKNOWN"
        reason = (
            "one or more direct runtime distribution versions are not stable "
            "X.Y.Z versions"
        )
    elif not actual_records or actual_normalized is None:
        status = "UNKNOWN"
        reason = "direct worker did not report a stable vLLM distribution version"
    elif expected_normalized != actual_normalized:
        status = "MISMATCH"
        reason = (
            f"target vLLM {expected_normalized} differs from direct runtime "
            f"{actual_normalized}"
        )
    else:
        status = "MATCH"
        reason = "target and direct runtime vLLM versions match"
    return {
        "status": status,
        "reason": reason,
        "target": {
            "raw": expected_raw,
            "normalized": expected_normalized,
        },
        "actual": {
            "distribution": primary.get("distribution"),
            "raw": primary.get("raw"),
            "normalized": actual_normalized,
            "source": runtime_versions.get("source"),
            "distributions": actual_records,
        },
    }


def _validate_direct_artifact(
    spec: ArmSpec,
    raw: Mapping[str, Any],
) -> tuple[dict[str, Any], str | None, dict[str, Any]]:
    artifact, load_error = _load_direct_artifact(spec.result_path)
    version_binding = _runtime_version_binding(spec, artifact)
    if raw["timed_out"]:
        return artifact, "direct runtime command timed out", version_binding
    if raw["launch_error"]:
        return (
            artifact,
            f"direct runtime command could not launch: {raw['launch_error']}",
            version_binding,
        )
    if load_error is not None:
        return artifact, load_error, version_binding

    status = artifact.get("status")
    if status not in {"PASS", "UNKNOWN"}:
        return (
            artifact,
            f"direct runtime artifact has invalid status {status!r}",
            version_binding,
        )
    structure_error = _runtime_structure_error(artifact)
    if structure_error is not None:
        return artifact, structure_error, version_binding

    returncode = raw["returncode"]
    if status == "PASS":
        if any(artifact.get(field) for field in ("error", "error_type", "traceback")):
            return (
                artifact,
                "direct runtime PASS artifact contains recorded error evidence",
                version_binding,
            )
        if returncode != 0:
            return (
                artifact,
                f"direct runtime PASS requires exit 0, observed {returncode}",
                version_binding,
            )
        if not runtime_evidence_passes(artifact, require_runner=False):
            gaps = runtime_evidence_gaps(artifact, require_runner=False)
            return (
                artifact,
                "direct runtime PASS has incomplete evidence: "
                + "; ".join(gaps),
                version_binding,
            )
    elif returncode in {None, 0}:
        return (
            artifact,
            f"direct runtime UNKNOWN requires a nonzero exit, observed {returncode}",
            version_binding,
        )
    return artifact, None, version_binding


def _publish_temp_no_clobber(temporary_path: Path, destination: Path) -> None:
    """Atomically publish a complete same-directory file without replacement."""

    try:
        os.link(temporary_path, destination)
    except FileExistsError:
        raise FileExistsError(
            f"refusing to replace existing artifact: {destination}"
        ) from None
    temporary_path.unlink()
    with suppress(OSError):
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)


def _write_json_no_clobber(path: Path, payload: Mapping[str, Any]) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _publish_temp_no_clobber(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink()


def _run_command(
    spec: ArmSpec,
    *,
    timeout_seconds: float,
    sampler_command: tuple[str, ...] | None,
    sampler_interval_seconds: float,
    environment: Mapping[str, str],
) -> dict[str, Any]:
    sampler = _Sampler(
        sampler_command,
        interval_seconds=sampler_interval_seconds,
        environment=environment,
    )
    if sampler.command is not None:
        sampler.sample_once()
    started = time.monotonic()
    output_tail_buffer = _BoundedTail(_OUTPUT_TAIL_LIMIT)
    first_diagnostic_at: float | None = None
    first_diagnostic_basis: str | None = None
    timed_out = False
    launch_error: str | None = None
    returncode: int | None = None
    reader_errors: list[str] = []
    lint_temporary_path: Path | None = None
    lint_temporary_stream: BinaryIO | None = None
    lint_artifact: dict[str, Any] = {}
    lint_protocol_error: str | None = None
    lint_protocol_checked_at: float | None = None

    if spec.kind is ArmKind.PREFLIGHT_LINT:
        if spec.result_path is None:
            lint_protocol_error = "lint arm has no result artifact path"
        else:
            lint_temporary_stream = tempfile.NamedTemporaryFile(  # noqa: SIM115
                mode="w+b",
                dir=spec.result_path.parent,
                prefix=f".{spec.result_path.name}.",
                suffix=".tmp",
                delete=False,
            )
            lint_temporary_path = Path(lint_temporary_stream.name)

    sampler.start()
    try:
        process = subprocess.Popen(
            spec.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            bufsize=0,
            env=dict(environment),
            start_new_session=(os.name == "posix"),
        )
    except OSError as exc:
        launch_error = f"{type(exc).__name__}: {exc}"
        process = None

    if process is not None:
        assert process.stdout is not None
        assert process.stderr is not None
        messages: queue.Queue[tuple[float, str, bytes | None]] = queue.Queue(
            maxsize=_STREAM_QUEUE_CHUNKS
        )
        stdout_reader = threading.Thread(
            target=_reader,
            args=(process.stdout, messages, "stdout"),
            kwargs={
                "copy_to": lint_temporary_stream,
                "errors": reader_errors,
            },
            name=f"metax-benchmark-{spec.name}-stdout-reader",
            daemon=True,
        )
        stderr_reader = threading.Thread(
            target=_reader,
            args=(process.stderr, messages, "stderr"),
            kwargs={"copy_to": None, "errors": reader_errors},
            name=f"metax-benchmark-{spec.name}-stderr-reader",
            daemon=True,
        )
        stdout_reader.start()
        stderr_reader.start()
        deadline = started + timeout_seconds
        readers_finished: set[str] = set()
        termination_requested = False
        termination_grace_deadline: float | None = None
        while process.poll() is None or len(readers_finished) < 2:
            now = time.monotonic()
            if (
                now >= deadline
                and (process.poll() is None or len(readers_finished) < 2)
                and not termination_requested
            ):
                timed_out = True
                termination_requested = True
                _terminate_process_group(process)
                termination_grace_deadline = time.monotonic() + 2.0
            if (
                termination_grace_deadline is not None
                and time.monotonic() >= termination_grace_deadline
                and len(readers_finished) < 2
            ):
                reader_errors.append(
                    "stream readers did not reach EOF within the "
                    "post-termination grace period"
                )
                break
            try:
                message = messages.get(timeout=0.05)
            except queue.Empty:
                continue
            observed_at, stream_name, chunk = message
            if chunk is None:
                readers_finished.add(stream_name)
            else:
                output_tail_buffer.append(chunk)
                if spec.kind is not ArmKind.PREFLIGHT_LINT:
                    tail = output_tail_buffer.text()
                    marker = "METAX_BENCHMARK_DIAGNOSTIC:"
                    classified = _stream_classification(tail)
                    actionable = (
                        marker in tail
                        or classified["category"] != "UNCLASSIFIED_RUNTIME"
                    )
                    if actionable and first_diagnostic_at is None:
                        first_diagnostic_at = observed_at
                        first_diagnostic_basis = (
                            "explicit marker"
                            if marker in tail
                            else f"stream classifier:{classified['category']}"
                        )
        if process.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=1)
        returncode = 124 if timed_out else process.returncode
        stdout_reader.join(timeout=1)
        stderr_reader.join(timeout=1)
        if not stdout_reader.is_alive():
            process.stdout.close()
        if not stderr_reader.is_alive():
            process.stderr.close()

    if lint_temporary_stream is not None:
        try:
            lint_temporary_stream.flush()
            os.fsync(lint_temporary_stream.fileno())
        except (OSError, ValueError) as exc:
            reader_errors.append(
                f"stdout temporary flush: {type(exc).__name__}: {exc}"
            )
        finally:
            with suppress(OSError, ValueError):
                lint_temporary_stream.close()

    if spec.kind is ArmKind.PREFLIGHT_LINT:
        try:
            if lint_protocol_error is not None:
                raise _LintProtocolError(lint_protocol_error)
            if timed_out:
                raise _LintProtocolError("lint command timed out")
            if launch_error:
                raise _LintProtocolError(
                    f"lint command could not launch: {launch_error}"
                )
            if reader_errors:
                raise _LintProtocolError("; ".join(reader_errors))
            if lint_temporary_path is None or spec.result_path is None:
                raise _LintProtocolError(
                    "lint stdout temporary artifact is unavailable"
                )
            lint_artifact = _validate_lint_stdout(
                lint_temporary_path,
                returncode=returncode,
            )
            _publish_temp_no_clobber(lint_temporary_path, spec.result_path)
            lint_temporary_path = None
        except (OSError, ValueError) as exc:
            lint_artifact = {}
            lint_protocol_error = f"{type(exc).__name__}: {exc}"
        finally:
            lint_protocol_checked_at = time.monotonic()
            if lint_temporary_path is not None:
                with suppress(OSError):
                    lint_temporary_path.unlink()

    finished = time.monotonic()
    sampler_stopped = sampler.stop()
    if sampler.command is not None and sampler_stopped:
        sampler.sample_once()
    output_tail = output_tail_buffer.text()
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
        "lint_artifact": lint_artifact,
        "lint_protocol_error": lint_protocol_error,
        "lint_protocol_checked_at": lint_protocol_checked_at,
        "metrics": sampler.metrics(started=started, finished=finished),
    }


def _preflight_classification(
    report: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    decision = report.get("decision")
    decision = decision if isinstance(decision, Mapping) else {}
    value = (
        decision.get("final_decision")
        or decision.get("status")
        or report.get("status")
    )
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
            "suggestion": decisive.get("remediation")
            or decisive.get("suggestion"),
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
    if spec.kind in {ArmKind.PREFLIGHT_LINT, ArmKind.PREFLIGHT_STATIC}:
        if outcome == "FAIL":
            # Static preflight never starts an engine or loads weight payloads.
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
    direct_protocol_error: str | None = None
    version_binding: dict[str, Any] | None = None
    if spec.kind is ArmKind.PREFLIGHT_LINT:
        artifact = raw["lint_artifact"]
    elif spec.kind is ArmKind.DIRECT_VLLM:
        artifact, direct_protocol_error, version_binding = (
            _validate_direct_artifact(spec, raw)
        )
        if direct_protocol_error is not None:
            version_binding = {
                **version_binding,
                "status": "UNKNOWN",
                "reason": "direct runtime artifact protocol was not validated",
            }
    else:
        artifact = _load_object(spec.result_path)
    artifact_protocol_error = (
        raw["lint_protocol_error"]
        if spec.kind is ArmKind.PREFLIGHT_LINT
        else direct_protocol_error
        if spec.kind is ArmKind.DIRECT_VLLM
        else None
    )
    artifact_protocol_status = (
        "NOT_APPLICABLE"
        if spec.kind not in {ArmKind.PREFLIGHT_LINT, ArmKind.DIRECT_VLLM}
        else "UNKNOWN"
        if artifact_protocol_error
        else "PASS"
    )
    if spec.kind is ArmKind.PREFLIGHT_LINT and raw["lint_protocol_error"]:
        outcome = "UNKNOWN"
        classification = {
            "category": "PROTOCOL_ERROR",
            "status": "UNKNOWN",
            "matched_pattern": None,
            "suggestion": (
                "Inspect lint stdout/stderr and rerun with a matching "
                "metax-model-preflight installation."
            ),
            "details": raw["lint_protocol_error"],
        }
    elif spec.kind is ArmKind.DIRECT_VLLM and direct_protocol_error:
        outcome = "UNKNOWN"
        classification = {
            "category": "PROTOCOL_ERROR",
            "status": "UNKNOWN",
            "matched_pattern": None,
            "suggestion": (
                "Inspect runtime-result.json and the worker exit status; do "
                "not treat this arm as a runtime success."
            ),
            "details": direct_protocol_error,
        }
    elif raw["timed_out"]:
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
    elif spec.kind in {ArmKind.PREFLIGHT_LINT, ArmKind.PREFLIGHT_STATIC} and artifact:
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

    if spec.kind is ArmKind.PREFLIGHT_LINT:
        actionable_lint_result = classification["category"] != "NONE"
        first_at = (
            raw["lint_protocol_checked_at"] if actionable_lint_result else None
        )
        first_basis = (
            "final lint JSON protocol validation"
            if first_at is not None
            else None
        )
    elif spec.kind is ArmKind.DIRECT_VLLM and direct_protocol_error:
        first_at = raw["finished_monotonic"]
        first_basis = "direct runtime artifact protocol validation"
    else:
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
        artifact={} if artifact_protocol_error else artifact,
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
        "target_vllm_version": spec.target_vllm_version,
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
            "coverage": raw["metrics"]["coverage"],
        },
        "exit": {
            "category": exit_category,
            "returncode": raw["returncode"],
            "timed_out": raw["timed_out"],
            "launch_error": raw["launch_error"],
        },
        "error_classification": classification,
        "artifact_protocol": {
            "status": artifact_protocol_status,
            "error": artifact_protocol_error,
        },
        "version_binding": version_binding,
        "result_artifact": str(spec.result_path) if spec.result_path else None,
        "output_tail": raw["output_tail"],
    }


def _metric_value(metric: Any) -> float | None:
    if not isinstance(metric, Mapping) or metric.get("status") == "UNKNOWN":
        return None
    value = metric.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _difference(
    first: float | None,
    second: float | None,
    *,
    meaning: str,
    estimated: bool = False,
) -> dict[str, Any]:
    if (
        first is None
        or second is None
        or not math.isfinite(first)
        or not math.isfinite(second)
    ):
        return _unknown("both A and B metrics are required")
    result = round(second - first, 6)
    return (
        _estimated(result, meaning)
        if estimated
        else _observed(result, meaning)
    )


def _unknown_comparison(reason: str) -> dict[str, Any]:
    return {
        "status": "UNKNOWN",
        "reason": reason,
        "wall_time_saved_seconds": _unknown(reason),
        "actionable_diagnostic_time_saved_seconds": _unknown(reason),
        "gpu_seconds_saved": _unknown(reason),
    }


def _comparison(arms: Mapping[str, Any]) -> dict[str, Any]:
    preflight = arms.get("preflight")
    baseline = arms.get("direct_vllm")
    if not isinstance(preflight, Mapping) or not isinstance(baseline, Mapping):
        return _unknown_comparison("required arms are missing")
    if (
        preflight.get("kind") != ArmKind.PREFLIGHT_LINT.value
        or baseline.get("kind") != ArmKind.DIRECT_VLLM.value
    ):
        return _unknown_comparison(
            "A/B comparison requires preflight_lint and direct_vllm arm kinds"
        )
    for arm_name, arm in (("preflight", preflight), ("direct_vllm", baseline)):
        protocol = arm.get("artifact_protocol")
        if (
            isinstance(protocol, Mapping)
            and protocol.get("status") == "UNKNOWN"
        ):
            return _unknown_comparison(
                f"{arm_name} artifact protocol was not validated"
            )
    version_binding = baseline.get("version_binding")
    if isinstance(version_binding, Mapping) and version_binding.get("status") in {
        "MISMATCH",
        "UNKNOWN",
    }:
        return _unknown_comparison(
            str(version_binding.get("reason") or "runtime version is unbound")
        )
    preflight_coverage = preflight.get("sampler")
    preflight_coverage = (
        preflight_coverage.get("coverage")
        if isinstance(preflight_coverage, Mapping)
        else {}
    )
    baseline_coverage = baseline.get("sampler")
    baseline_coverage = (
        baseline_coverage.get("coverage")
        if isinstance(baseline_coverage, Mapping)
        else {}
    )
    full_gpu_coverage = (
        isinstance(preflight_coverage, Mapping)
        and isinstance(baseline_coverage, Mapping)
        and preflight_coverage.get("complete") is True
        and baseline_coverage.get("complete") is True
    )
    gpu_seconds_saved = (
        _difference(
            _metric_value(preflight.get("gpu_seconds")),
            _metric_value(baseline.get("gpu_seconds")),
            meaning="direct_vllm minus preflight",
            estimated=True,
        )
        if full_gpu_coverage
        else _unknown(
            "both arms require complete sampler boundary coverage"
        )
    )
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
        "gpu_seconds_saved": gpu_seconds_saved,
    }


def build_default_arms(
    *,
    python_executable: str,
    model: str,
    artifact_root: Path,
    tensor_parallel_size: int,
    max_model_len: int,
    target_vllm_version: str | None = None,
    preflight_first: bool = True,
) -> tuple[ArmSpec, ArmSpec]:
    """Build a CPU-safe lint arm and an equivalent direct runtime arm."""

    preflight_dir = artifact_root / "preflight"
    preflight_report = preflight_dir / "lint.json"
    preflight_command = [
        python_executable,
        "-m",
        "metax_model_preflight",
        "lint",
        model,
        "--format",
        "json",
        "--tensor-parallel-size",
        str(tensor_parallel_size),
    ]
    if target_vllm_version is not None:
        preflight_command.extend(
            ("--target-vllm-version", target_vllm_version)
        )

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
        kind=ArmKind.PREFLIGHT_LINT,
        command=tuple(preflight_command),
        result_path=preflight_report,
        target_vllm_version=target_vllm_version,
    )
    direct = ArmSpec(
        name="direct_vllm",
        kind=ArmKind.DIRECT_VLLM,
        command=direct_command,
        result_path=direct_result,
        target_vllm_version=target_vllm_version,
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
    protocol_eligible = {
        arm.name: arm.kind for arm in arms
    } == {
        "preflight": ArmKind.PREFLIGHT_LINT,
        "direct_vllm": ArmKind.DIRECT_VLLM,
    }
    if any(
        arm.kind in {ArmKind.PREFLIGHT_LINT, ArmKind.DIRECT_VLLM}
        and arm.result_path is None
        for arm in arms
    ):
        raise ValueError(
            "preflight_lint and direct_vllm arms require result artifact paths"
        )
    if not _positive_finite_number(timeout_seconds):
        raise ValueError("timeout_seconds must be a positive finite number")
    if not _positive_finite_number(sampler_interval_seconds):
        raise ValueError(
            "sampler_interval_seconds must be a positive finite number"
        )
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
        "comparison_protocol_eligible": protocol_eligible,
        "arms": {
            arm.name: {
                "kind": arm.kind.value,
                "command": list(arm.command),
                "result_artifact": (
                    str(arm.result_path) if arm.result_path else None
                ),
                "target_vllm_version": arm.target_vllm_version,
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

    requested_output = output_path.expanduser()
    if requested_output.exists() or requested_output.is_symlink():
        raise FileExistsError(f"benchmark output already exists: {requested_output}")
    resolved_output = requested_output.resolve()
    if resolved_output in {Path("/"), Path.home()}:
        raise ValueError("refusing broad benchmark output path")
    if resolved_output.exists():
        raise FileExistsError(f"benchmark output already exists: {resolved_output}")
    artifact_directories: list[Path] = []
    for arm in arms:
        if arm.result_path is None:
            continue
        requested_directory = arm.result_path.expanduser().parent
        if requested_directory.exists() or requested_directory.is_symlink():
            raise FileExistsError(
                f"benchmark arm artifact directory already exists: "
                f"{requested_directory}"
            )
        artifact_directory = requested_directory.resolve()
        if artifact_directory in artifact_directories:
            raise ValueError(
                f"benchmark arms must use distinct artifact directories: "
                f"{artifact_directory}"
            )
        artifact_directories.append(artifact_directory)
        if artifact_directory.exists():
            raise FileExistsError(
                f"benchmark arm artifact directory already exists: "
                f"{artifact_directory}"
            )
    for artifact_directory in artifact_directories:
        artifact_directory.mkdir(parents=True, exist_ok=False)

    started_at = datetime.now(timezone.utc).isoformat()
    observations: dict[str, Any] = {}
    for arm in arms:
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
                (
                    "GPU-seconds uses left-hold integration over observed "
                    "bracketing samples clipped to each arm window; it remains "
                    "an estimate rather than a hardware counter."
                ),
                (
                    "Engine and full-weight boundaries remain UNKNOWN unless the "
                    "arm produced explicit phase evidence."
                ),
                "A bounded runtime pass is not a production deployment guarantee.",
            ],
        }
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    _write_json_no_clobber(resolved_output, report)
    return report
