from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

from examples.create_synthetic_fixture import create_fixture
from metax_model_preflight.benchmark import (
    GPU_GATE,
    ArmKind,
    ArmSpec,
    _Sample,
    _Sampler,
    build_default_arms,
    run_ab_benchmark,
)
from metax_model_preflight.linting import LintOptions, run_lint
from metax_model_preflight.runtime.worker import (
    _distribution_versions,
)
from metax_model_preflight.runtime.worker import (
    _write as _write_worker_result,
)


def _python_command(code: str, *arguments: str) -> tuple[str, ...]:
    return (sys.executable, "-c", code, *arguments)


def _real_lint_payload(
    root: Path,
    *,
    profile: str = "tp2-incompatible",
    family: str = "awq",
    tensor_parallel_size: int = 2,
) -> tuple[int, dict[str, object]]:
    model = create_fixture(
        root,
        profile=profile,
        family=family,
    )
    result = run_lint(
        LintOptions(
            model=str(model),
            tensor_parallel_size=tensor_parallel_size,
            target_vllm_version="0.20.0",
        )
    )
    return {"PASS": 0, "FAIL": 1, "UNKNOWN": 3}[result.status.value], result.report


def _runtime_payload(
    *,
    status: str,
    vllm_version: str | None = "0.20.0",
    vllm_metax_version: str | None = None,
    error: str | None = None,
) -> dict[str, object]:
    passed = status == "PASS"
    payload: dict[str, object] = {
        "status": status,
        "last_completed_phase": "cleanup" if passed else "worker_started",
        "timings_ms": {},
        "runtime_versions": {
            "source": "importlib.metadata",
            "distributions": {
                "vllm": {
                    "version": vllm_version,
                    "available": vllm_version is not None,
                    "error": (
                        None
                        if vllm_version is not None
                        else "distribution metadata was not found"
                    ),
                },
                "vllm-metax": {
                    "version": vllm_metax_version,
                    "available": vllm_metax_version is not None,
                    "error": (
                        None
                        if vllm_metax_version is not None
                        else "distribution metadata was not found"
                    ),
                },
            },
        },
        "phases": {
            phase: {
                "status": "PASS" if passed else "UNKNOWN",
                "duration_ms": None,
            }
            for phase in ("initialization", "weight_load", "prefill", "decode")
        },
        "worker": {
            "workload_completed": passed,
            "completion_recorded": True,
            "cleanup": {
                "attempted": True,
                "completed": True,
                "method": "drop_python_references_then_process_exit",
            },
        },
    }
    if passed:
        payload["generated_token_count"] = 2
    if error is not None:
        payload["error"] = error
    return payload


class BenchmarkHarnessTests(unittest.TestCase):
    def test_worker_records_runtime_distribution_versions(self) -> None:
        def version(distribution_name: str) -> str:
            if distribution_name == "vllm":
                return "0.20.0"
            raise metadata.PackageNotFoundError(distribution_name)

        with patch(
            "metax_model_preflight.runtime.worker.metadata.version",
            side_effect=version,
        ):
            observed = _distribution_versions()

        self.assertEqual(observed["source"], "importlib.metadata")
        self.assertEqual(
            observed["distributions"]["vllm"]["version"],
            "0.20.0",
        )
        self.assertIsNone(
            observed["distributions"]["vllm-metax"]["version"]
        )

    def test_worker_json_writer_rejects_nonfinite_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = root / "runtime.json"
            with self.assertRaises(ValueError):
                _write_worker_result(result, {"value": float("nan")})

            self.assertFalse(result.exists())
            self.assertFalse(list(root.glob(".runtime.json.*.tmp")))

    def test_default_is_a_no_write_no_process_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sentinel = root / "must-not-exist"
            code = "from pathlib import Path; import sys; Path(sys.argv[1]).touch()"
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.GENERIC,
                    _python_command(code, str(sentinel)),
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command(code, str(sentinel)),
                ),
            )
            output = root / "benchmark.json"

            report = run_ab_benchmark(
                case_id="dry-run",
                arms=arms,
                output_path=output,
                timeout_seconds=1,
            )

            self.assertTrue(report["dry_run"])
            self.assertFalse(sentinel.exists())
            self.assertFalse(output.exists())

    def test_execute_requires_the_existing_gpu_gate_before_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_path = root / "arm" / "result.json"
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                    result_path,
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )
            environment = dict(os.environ)
            environment.pop(GPU_GATE, None)

            with self.assertRaises(PermissionError):
                run_ab_benchmark(
                    case_id="locked",
                    arms=arms,
                    output_path=root / "benchmark.json",
                    timeout_seconds=1,
                    execute=True,
                    environment=environment,
                )

            self.assertFalse(result_path.parent.exists())
            self.assertFalse((root / "benchmark.json").exists())

    def test_fake_preflight_and_direct_failure_are_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            preflight_report = root / "artifacts" / "preflight" / "report.json"
            direct_result = (
                root / "artifacts" / "direct-vllm" / "runtime-result.json"
            )
            preflight_payload = {
                "decision": {
                    "final_decision": "BLOCKED",
                    "status": "FAIL",
                },
                "findings": [
                    {
                        "status": "FAIL",
                        "rule_id": "MXPF-WEIGHT-002",
                        "remediation": "Restore the checkpoint.",
                    }
                ],
            }
            direct_payload = _runtime_payload(
                status="UNKNOWN",
                error="unsupported quantization configuration",
            )
            writer = (
                "import json, pathlib, sys; "
                "pathlib.Path(sys.argv[1]).write_text(sys.argv[2]); "
                "raise SystemExit(int(sys.argv[3]))"
            )
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.PREFLIGHT_STATIC,
                    _python_command(
                        writer,
                        str(preflight_report),
                        json.dumps(preflight_payload),
                        "2",
                    ),
                    preflight_report,
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.DIRECT_VLLM,
                    _python_command(
                        writer,
                        str(direct_result),
                        json.dumps(direct_payload),
                        "1",
                    ),
                    direct_result,
                ),
            )
            output = root / "benchmark.json"
            environment = {**os.environ, GPU_GATE: "1"}

            report = run_ab_benchmark(
                case_id="fake-failure",
                arms=arms,
                output_path=output,
                timeout_seconds=2,
                execute=True,
                environment=environment,
            )

            persisted = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(persisted, report)
            preflight = report["arms"]["preflight"]
            direct = report["arms"]["direct_vllm"]
            self.assertEqual(preflight["outcome"], "FAIL")
            self.assertEqual(
                preflight["failure_before_engine_creation"],
                "YES",
            )
            self.assertEqual(
                preflight["failure_before_full_weight_load"],
                "YES",
            )
            self.assertEqual(
                preflight["error_classification"]["category"],
                "PREFLIGHT_BLOCKER",
            )
            self.assertEqual(direct["outcome"], "FAIL")
            self.assertEqual(
                direct["error_classification"]["category"],
                "CONFIGURATION",
            )
            self.assertEqual(
                direct["failure_before_engine_creation"],
                "UNKNOWN",
            )
            self.assertEqual(
                direct["failure_before_full_weight_load"],
                "UNKNOWN",
            )
            self.assertEqual(
                direct["peak_memory_mib"]["status"],
                "UNKNOWN",
            )
            self.assertEqual(direct["gpu_seconds"]["status"], "UNKNOWN")
            self.assertFalse(report["comparison_protocol_eligible"])
            self.assertEqual(report["comparison"]["status"], "UNKNOWN")
            self.assertIn(
                "preflight_lint and direct_vllm",
                report["comparison"]["reason"],
            )
            self.assertEqual(
                report["comparison"][
                    "actionable_diagnostic_time_saved_seconds"
                ]["status"],
                "UNKNOWN",
            )

    def test_direct_protocol_errors_never_fall_back_to_pass(self) -> None:
        pass_payload = _runtime_payload(status="PASS")
        incomplete_payload = json.loads(json.dumps(pass_payload))
        del incomplete_payload["phases"]["decode"]
        incomplete_worker = json.loads(json.dumps(pass_payload))
        del incomplete_worker["worker"]["completion_recorded"]
        unknown_payload = _runtime_payload(status="UNKNOWN")
        cases = (
            ("missing", None, 0),
            ("invalid-json", "{not-json", 0),
            ("nonfinite-json", '{"status": NaN}', 1),
            ("incomplete-pass", json.dumps(incomplete_payload), 0),
            ("incomplete-worker", json.dumps(incomplete_worker), 0),
            ("pass-exit-mismatch", json.dumps(pass_payload), 1),
            ("unknown-exit-mismatch", json.dumps(unknown_payload), 0),
        )
        writer = (
            "import pathlib, sys; "
            "pathlib.Path(sys.argv[1]).write_text(sys.argv[2], encoding='utf-8'); "
            "raise SystemExit(int(sys.argv[3]))"
        )
        for case_name, serialized, returncode in cases:
            with (
                self.subTest(case_name=case_name),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                direct_result = root / "artifacts" / "direct" / "runtime.json"
                direct_command = (
                    _python_command("raise SystemExit(0)")
                    if serialized is None
                    else _python_command(
                        writer,
                        str(direct_result),
                        serialized,
                        str(returncode),
                    )
                )
                arms = (
                    ArmSpec(
                        "preflight",
                        ArmKind.GENERIC,
                        _python_command("raise SystemExit(0)"),
                    ),
                    ArmSpec(
                        "direct_vllm",
                        ArmKind.DIRECT_VLLM,
                        direct_command,
                        direct_result,
                        "0.20.0",
                    ),
                )

                report = run_ab_benchmark(
                    case_id=f"direct-{case_name}",
                    arms=arms,
                    output_path=root / "benchmark.json",
                    timeout_seconds=2,
                    execute=True,
                    environment={**os.environ, GPU_GATE: "1"},
                )

                direct = report["arms"]["direct_vllm"]
                self.assertEqual(direct["outcome"], "UNKNOWN")
                self.assertEqual(
                    direct["error_classification"]["category"],
                    "PROTOCOL_ERROR",
                )
                self.assertEqual(
                    direct["artifact_protocol"]["status"],
                    "UNKNOWN",
                )
                self.assertEqual(report["comparison"]["status"], "UNKNOWN")

    def test_direct_runtime_version_binding_controls_comparison(self) -> None:
        writer = (
            "import pathlib, sys; "
            "pathlib.Path(sys.argv[1]).write_text(sys.argv[2], encoding='utf-8'); "
            "raise SystemExit(0)"
        )
        for actual_version, expected_binding, expected_comparison in (
            ("0.20.0", "MATCH", "UNKNOWN"),
            ("0.17.0", "MISMATCH", "UNKNOWN"),
            (None, "UNKNOWN", "UNKNOWN"),
        ):
            with (
                self.subTest(actual_version=actual_version),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                direct_result = root / "artifacts" / "direct" / "runtime.json"
                payload = _runtime_payload(
                    status="PASS",
                    vllm_version=actual_version,
                )
                arms = (
                    ArmSpec(
                        "preflight",
                        ArmKind.GENERIC,
                        _python_command("raise SystemExit(0)"),
                    ),
                    ArmSpec(
                        "direct_vllm",
                        ArmKind.DIRECT_VLLM,
                        _python_command(
                            writer,
                            str(direct_result),
                            json.dumps(payload),
                        ),
                        direct_result,
                        "0.20.0",
                    ),
                )

                report = run_ab_benchmark(
                    case_id=f"version-{actual_version or 'missing'}",
                    arms=arms,
                    output_path=root / "benchmark.json",
                    timeout_seconds=2,
                    execute=True,
                    environment={**os.environ, GPU_GATE: "1"},
                )

                direct = report["arms"]["direct_vllm"]
                self.assertEqual(direct["outcome"], "PASS")
                self.assertEqual(
                    direct["version_binding"]["status"],
                    expected_binding,
                )
                self.assertEqual(
                    report["comparison"]["status"],
                    expected_comparison,
                )

    def test_vllm_and_metax_distribution_version_conflict_is_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            direct_result = root / "artifacts" / "direct" / "runtime.json"
            payload = _runtime_payload(
                status="PASS",
                vllm_version="0.20.0",
                vllm_metax_version="0.17.0+metax.build",
            )
            writer = (
                "import pathlib, sys; "
                "pathlib.Path(sys.argv[1]).write_text("
                "sys.argv[2], encoding='utf-8'); raise SystemExit(0)"
            )
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.DIRECT_VLLM,
                    _python_command(
                        writer,
                        str(direct_result),
                        json.dumps(payload),
                    ),
                    direct_result,
                    "0.20.0",
                ),
            )

            report = run_ab_benchmark(
                case_id="distribution-version-conflict",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=2,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

        binding = report["arms"]["direct_vllm"]["version_binding"]
        self.assertEqual(binding["status"], "MISMATCH")
        self.assertEqual(report["comparison"]["status"], "UNKNOWN")

    def test_missing_explicit_target_keeps_comparison_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            direct_result = root / "artifacts" / "direct" / "runtime.json"
            payload = _runtime_payload(status="PASS", vllm_version="0.20.0")
            writer = (
                "import pathlib, sys; "
                "pathlib.Path(sys.argv[1]).write_text("
                "sys.argv[2], encoding='utf-8'); raise SystemExit(0)"
            )
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.DIRECT_VLLM,
                    _python_command(
                        writer,
                        str(direct_result),
                        json.dumps(payload),
                    ),
                    direct_result,
                    None,
                ),
            )

            report = run_ab_benchmark(
                case_id="missing-target-version",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=2,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

        binding = report["arms"]["direct_vllm"]["version_binding"]
        self.assertEqual(binding["status"], "UNKNOWN")
        self.assertEqual(report["comparison"]["status"], "UNKNOWN")

    def test_direct_timeout_is_a_protocol_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            direct_result = root / "artifacts" / "direct" / "runtime.json"
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.DIRECT_VLLM,
                    _python_command("import time; time.sleep(2)"),
                    direct_result,
                    "0.20.0",
                ),
            )

            report = run_ab_benchmark(
                case_id="direct-timeout",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=0.1,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

            direct = report["arms"]["direct_vllm"]
            self.assertEqual(direct["outcome"], "UNKNOWN")
            self.assertEqual(
                direct["error_classification"]["category"],
                "PROTOCOL_ERROR",
            )
            self.assertEqual(direct["exit"]["category"], "TIMEOUT")
            self.assertEqual(report["comparison"]["status"], "UNKNOWN")

    def test_lint_fail_stdout_is_saved_in_full_and_classified(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lint_result = root / "artifacts" / "preflight" / "lint.json"
            exit_code, lint_payload = _real_lint_payload(root / "model")
            self.assertEqual(exit_code, 1)
            serialized = json.dumps(lint_payload, sort_keys=True)
            emit_lint = (
                "import sys; "
                "sys.stdout.write(sys.argv[1]); "
                "print('unsupported quantization configuration', file=sys.stderr); "
                "raise SystemExit(int(sys.argv[2]))"
            )
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.PREFLIGHT_LINT,
                    _python_command(emit_lint, serialized, str(exit_code)),
                    lint_result,
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )

            report = run_ab_benchmark(
                case_id="lint-fail",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=2,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

            self.assertEqual(
                json.loads(lint_result.read_text(encoding="utf-8")),
                lint_payload,
            )
            self.assertFalse(
                list(lint_result.parent.glob(f".{lint_result.name}.*.tmp"))
            )
            self.assertFalse(list(root.glob(".benchmark.json.*.tmp")))
            preflight = report["arms"]["preflight"]
            self.assertEqual(preflight["outcome"], "FAIL")
            self.assertEqual(preflight["exit"]["returncode"], 1)
            self.assertEqual(
                preflight["error_classification"]["category"],
                "PREFLIGHT_BLOCKER",
            )
            self.assertEqual(
                preflight["error_classification"]["suggestion"],
                next(
                    finding["suggestion"]
                    for finding in lint_payload["findings"]
                    if finding["status"] == "FAIL"
                ),
            )
            self.assertEqual(
                preflight["first_actionable_diagnostic_seconds"]["method"],
                "final lint JSON protocol validation",
            )
            self.assertEqual(
                preflight["failure_before_engine_creation"],
                "YES",
            )
            self.assertEqual(
                preflight["failure_before_full_weight_load"],
                "YES",
            )

    def test_lint_exit_mismatch_is_protocol_error_and_is_not_published(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, lint_payload = _real_lint_payload(root / "model")
            lint_result = root / "artifacts" / "preflight" / "lint.json"
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.PREFLIGHT_LINT,
                    _python_command(
                        "import sys; sys.stdout.write(sys.argv[1]); "
                        "raise SystemExit(0)",
                        json.dumps(lint_payload),
                    ),
                    lint_result,
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )

            report = run_ab_benchmark(
                case_id="lint-exit-mismatch",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=2,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

            preflight = report["arms"]["preflight"]
            self.assertEqual(preflight["outcome"], "UNKNOWN")
            self.assertEqual(
                preflight["error_classification"]["category"],
                "PROTOCOL_ERROR",
            )
            self.assertIn(
                "requires exit 1, observed 0",
                preflight["error_classification"]["details"],
            )
            self.assertFalse(lint_result.exists())
            self.assertFalse(list(lint_result.parent.glob(".*.tmp")))

    def test_lint_recomputes_finding_counts_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exit_code, generated = _real_lint_payload(root / "model")
            lint_payload = json.loads(json.dumps(generated))
            lint_payload["statistics"]["finding_counts"]["PASS"] += 1
            lint_result = root / "artifacts" / "preflight" / "lint.json"
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.PREFLIGHT_LINT,
                    _python_command(
                        "import sys; sys.stdout.write(sys.argv[1]); "
                        "raise SystemExit(int(sys.argv[2]))",
                        json.dumps(lint_payload),
                        str(exit_code),
                    ),
                    lint_result,
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )

            report = run_ab_benchmark(
                case_id="lint-count-mismatch",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=2,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

            preflight = report["arms"]["preflight"]
            self.assertEqual(preflight["outcome"], "UNKNOWN")
            self.assertEqual(
                preflight["error_classification"]["category"],
                "PROTOCOL_ERROR",
            )
            self.assertIn(
                "finding counts are inconsistent",
                preflight["error_classification"]["details"],
            )
            self.assertFalse(lint_result.exists())

    def test_lint_rejects_wrong_public_schema_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exit_code, generated = _real_lint_payload(root / "model")
            lint_payload = json.loads(json.dumps(generated))
            lint_payload["command"] = "doctor"
            lint_result = root / "artifacts" / "preflight" / "lint.json"
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.PREFLIGHT_LINT,
                    _python_command(
                        "import sys; sys.stdout.write(sys.argv[1]); "
                        "raise SystemExit(int(sys.argv[2]))",
                        json.dumps(lint_payload),
                        str(exit_code),
                    ),
                    lint_result,
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )

            report = run_ab_benchmark(
                case_id="lint-wrong-command",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=2,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

            preflight = report["arms"]["preflight"]
            self.assertEqual(preflight["outcome"], "UNKNOWN")
            self.assertEqual(
                preflight["error_classification"]["category"],
                "PROTOCOL_ERROR",
            )
            self.assertIn(
                "lint-report.schema.json",
                preflight["error_classification"]["details"],
            )
            self.assertFalse(lint_result.exists())

    def test_invalid_lint_json_is_protocol_error_and_temporary_is_cleaned(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lint_result = root / "artifacts" / "preflight" / "lint.json"
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.PREFLIGHT_LINT,
                    _python_command(
                        "import sys; "
                        "sys.stdout.write('{not-json'); "
                        "print('unsupported quantization', file=sys.stderr); "
                        "raise SystemExit(3)"
                    ),
                    lint_result,
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )

            report = run_ab_benchmark(
                case_id="lint-invalid-json",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=2,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

            preflight = report["arms"]["preflight"]
            self.assertEqual(preflight["outcome"], "UNKNOWN")
            self.assertEqual(
                preflight["error_classification"]["category"],
                "PROTOCOL_ERROR",
            )
            self.assertEqual(
                preflight["first_actionable_diagnostic_seconds"]["method"],
                "final lint JSON protocol validation",
            )
            self.assertFalse(lint_result.exists())
            self.assertFalse(list(lint_result.parent.glob(".*.tmp")))

    def test_large_schema_valid_lint_stdout_is_published_byte_for_byte(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            huge_reference = "not-a-model-" + ("x" * 40_000)
            lint = run_lint(
                LintOptions(
                    model=huge_reference,
                    tensor_parallel_size=1,
                    target_vllm_version="0.20.0",
                )
            )
            self.assertEqual(lint.status.value, "UNKNOWN")
            serialized = json.dumps(
                lint.report,
                ensure_ascii=False,
                sort_keys=True,
            )
            self.assertGreater(len(serialized.encode("utf-8")), 32_000)
            payload_path = root / "large-lint-stdout.json"
            payload_path.write_text(serialized, encoding="utf-8")
            lint_result = root / "artifacts" / "preflight" / "lint.json"
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.PREFLIGHT_LINT,
                    _python_command(
                        "import pathlib, sys; "
                        "sys.stdout.write("
                        "pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')); "
                        "raise SystemExit(3)",
                        str(payload_path),
                    ),
                    lint_result,
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )

            report = run_ab_benchmark(
                case_id="lint-large-output",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=3,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

            self.assertEqual(
                lint_result.read_text(encoding="utf-8"),
                serialized,
            )
            self.assertEqual(
                report["arms"]["preflight"]["outcome"],
                "UNKNOWN",
            )
            self.assertLessEqual(
                len(report["arms"]["preflight"]["output_tail"].encode("utf-8")),
                32_000,
            )
            self.assertFalse(list(lint_result.parent.glob(".*.tmp")))

    def test_lint_timeout_is_protocol_error_without_published_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lint_result = root / "artifacts" / "preflight" / "lint.json"
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.PREFLIGHT_LINT,
                    _python_command("import time; time.sleep(2)"),
                    lint_result,
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )

            report = run_ab_benchmark(
                case_id="lint-timeout",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=0.1,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

            preflight = report["arms"]["preflight"]
            self.assertEqual(preflight["outcome"], "UNKNOWN")
            self.assertEqual(
                preflight["error_classification"]["category"],
                "PROTOCOL_ERROR",
            )
            self.assertEqual(preflight["exit"]["category"], "TIMEOUT")
            self.assertFalse(lint_result.exists())
            self.assertFalse(list(lint_result.parent.glob(".*.tmp")))

    def test_existing_arm_artifact_directory_is_rejected_before_launch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lint_result = root / "artifacts" / "preflight" / "lint.json"
            lint_result.parent.mkdir(parents=True)
            sentinel = root / "launched"
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.PREFLIGHT_LINT,
                    _python_command(
                        "from pathlib import Path; import sys; "
                        "Path(sys.argv[1]).touch()",
                        str(sentinel),
                    ),
                    lint_result,
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )

            with self.assertRaises(FileExistsError):
                run_ab_benchmark(
                    case_id="old-arm-directory",
                    arms=arms,
                    output_path=root / "benchmark.json",
                    timeout_seconds=2,
                    execute=True,
                    environment={**os.environ, GPU_GATE: "1"},
                )

            self.assertFalse(sentinel.exists())
            self.assertFalse((root / "benchmark.json").exists())

    def test_existing_report_is_rejected_without_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "benchmark.json"
            output.write_text("retained\n", encoding="utf-8")
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )

            with self.assertRaises(FileExistsError):
                run_ab_benchmark(
                    case_id="old-report",
                    arms=arms,
                    output_path=output,
                    timeout_seconds=2,
                    execute=True,
                    environment={**os.environ, GPU_GATE: "1"},
                )

            self.assertEqual(output.read_text(encoding="utf-8"), "retained\n")

    def test_no_known_blocker_is_not_promoted_to_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            preflight_report = root / "preflight" / "report.json"
            payload = {
                "decision": {
                    "final_decision": "NO_KNOWN_BLOCKER",
                    "status": "UNKNOWN",
                },
                "findings": [],
            }
            writer = (
                "import pathlib, sys; "
                "pathlib.Path(sys.argv[1]).write_text(sys.argv[2]); "
                "raise SystemExit(3)"
            )
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.PREFLIGHT_STATIC,
                    _python_command(
                        writer,
                        str(preflight_report),
                        json.dumps(payload),
                    ),
                    preflight_report,
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )

            report = run_ab_benchmark(
                case_id="no-known-blocker",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=2,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

            preflight = report["arms"]["preflight"]
            self.assertEqual(preflight["outcome"], "NO_KNOWN_BLOCKER")
            self.assertEqual(
                preflight["error_classification"]["category"],
                "NO_KNOWN_BLOCKER",
            )
            self.assertEqual(
                preflight["failure_before_engine_creation"],
                "UNKNOWN",
            )
            self.assertEqual(
                preflight["failure_before_full_weight_load"],
                "UNKNOWN",
            )

    def test_timeout_is_unknown_and_process_is_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arms = (
                ArmSpec(
                    "preflight",
                    ArmKind.GENERIC,
                    _python_command("import time; time.sleep(2)"),
                ),
                ArmSpec(
                    "direct_vllm",
                    ArmKind.GENERIC,
                    _python_command("raise SystemExit(0)"),
                ),
            )

            report = run_ab_benchmark(
                case_id="timeout",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=0.1,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

            preflight = report["arms"]["preflight"]
            self.assertEqual(preflight["outcome"], "UNKNOWN")
            self.assertEqual(preflight["exit"]["category"], "TIMEOUT")
            self.assertTrue(preflight["exit"]["timed_out"])

    def test_fake_sampler_records_memory_and_gpu_seconds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sleep = _python_command("import time; time.sleep(0.35)")
            arms = (
                ArmSpec("preflight", ArmKind.GENERIC, sleep),
                ArmSpec("direct_vllm", ArmKind.GENERIC, sleep),
            )
            sampler = _python_command(
                "import json; print(json.dumps({"
                "'memory_used_mib': [100, 200], "
                "'gpu_utilization_fraction': [0.5, 0.25]}))"
            )

            report = run_ab_benchmark(
                case_id="sampled",
                arms=arms,
                output_path=root / "benchmark.json",
                timeout_seconds=2,
                sampler_command=sampler,
                sampler_interval_seconds=0.02,
                execute=True,
                environment={**os.environ, GPU_GATE: "1"},
            )

            for arm in report["arms"].values():
                self.assertEqual(
                    arm["peak_memory_mib"]["status"],
                    "OBSERVED",
                )
                self.assertEqual(
                    arm["peak_memory_mib"]["value"]["peak_total"],
                    300.0,
                )
                self.assertEqual(arm["gpu_seconds"]["status"], "ESTIMATED")
                self.assertGreater(arm["gpu_seconds"]["value"], 0)
                coverage = arm["sampler"]["coverage"]
                self.assertGreaterEqual(coverage["interval_count"], 1)
                self.assertGreater(coverage["covered_seconds"], 0)
                self.assertEqual(coverage["fraction"], 1)
                self.assertTrue(coverage["left_boundary_observed"])
                self.assertTrue(coverage["right_boundary_observed"])
                self.assertTrue(coverage["complete"])
                self.assertAlmostEqual(
                    arm["gpu_seconds"]["value"],
                    coverage["covered_seconds"] * 0.75,
                    places=4,
                )
            self.assertEqual(
                report["comparison"]["gpu_seconds_saved"]["status"],
                "UNKNOWN",
            )

    def test_sampler_integrates_bracketing_intervals_clipped_to_window(self) -> None:
        sampler = _Sampler(
            ("not-started",),
            interval_seconds=1,
            environment={},
        )
        sampler.samples = [
            _Sample(9.9, (999.0,), (1.0,)),
            _Sample(10.2, (100.0,), (1.0,)),
            _Sample(10.6, (200.0,), (0.5,)),
            _Sample(11.1, (999.0,), (1.0,)),
        ]

        metrics = sampler.metrics(started=10.0, finished=11.0)

        self.assertEqual(
            metrics["peak_memory_mib"]["value"]["peak_total"],
            200.0,
        )
        self.assertAlmostEqual(metrics["gpu_seconds"]["value"], 0.8)
        self.assertEqual(metrics["coverage"]["interval_count"], 3)
        self.assertAlmostEqual(metrics["coverage"]["covered_seconds"], 1.0)
        self.assertAlmostEqual(metrics["coverage"]["fraction"], 1.0)
        self.assertTrue(metrics["coverage"]["left_boundary_observed"])
        self.assertTrue(metrics["coverage"]["right_boundary_observed"])
        self.assertTrue(metrics["coverage"]["complete"])

    def test_nonfinite_timing_inputs_are_rejected_before_writes(self) -> None:
        arms = (
            ArmSpec(
                "preflight",
                ArmKind.GENERIC,
                _python_command("raise SystemExit(0)"),
            ),
            ArmSpec(
                "direct_vllm",
                ArmKind.GENERIC,
                _python_command("raise SystemExit(0)"),
            ),
        )
        for value in (float("nan"), float("inf"), float("-inf")):
            with (
                self.subTest(timeout=value),
                tempfile.TemporaryDirectory() as directory,
            ):
                output = Path(directory) / "benchmark.json"
                with self.assertRaises(ValueError):
                    run_ab_benchmark(
                        case_id="nonfinite-timeout",
                        arms=arms,
                        output_path=output,
                        timeout_seconds=value,
                    )
                self.assertFalse(output.exists())
            with (
                self.subTest(interval=value),
                tempfile.TemporaryDirectory() as directory,
            ):
                output = Path(directory) / "benchmark.json"
                with self.assertRaises(ValueError):
                    run_ab_benchmark(
                        case_id="nonfinite-interval",
                        arms=arms,
                        output_path=output,
                        timeout_seconds=1,
                        sampler_interval_seconds=value,
                    )
                self.assertFalse(output.exists())

    def test_nonfinite_sampler_json_is_rejected(self) -> None:
        for constant in ("NaN", "Infinity", "1e309"):
            with (
                self.subTest(constant=constant),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                sleep = _python_command("import time; time.sleep(0.12)")
                arms = (
                    ArmSpec("preflight", ArmKind.GENERIC, sleep),
                    ArmSpec("direct_vllm", ArmKind.GENERIC, sleep),
                )
                sampler = _python_command(
                    "import sys; print('{\"memory_used_mib\": [' "
                    "+ sys.argv[1] + '], "
                    "\"gpu_utilization_fraction\": [' "
                    "+ sys.argv[1] + ']}')",
                    constant,
                )

                report = run_ab_benchmark(
                    case_id=f"nonfinite-sampler-{constant}",
                    arms=arms,
                    output_path=root / "benchmark.json",
                    timeout_seconds=2,
                    sampler_command=sampler,
                    sampler_interval_seconds=0.02,
                    execute=True,
                    environment={**os.environ, GPU_GATE: "1"},
                )

                for arm in report["arms"].values():
                    self.assertEqual(
                        arm["peak_memory_mib"]["status"],
                        "UNKNOWN",
                    )
                    self.assertEqual(arm["gpu_seconds"]["status"], "UNKNOWN")
                    self.assertEqual(
                        arm["sampler"]["coverage"]["in_window_sample_count"],
                        0,
                    )

    def test_default_arms_keep_configuration_equal_and_route_b_lint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            arms = build_default_arms(
                python_executable="/runtime/python",
                model="/models/example",
                artifact_root=Path(directory) / "artifacts",
                tensor_parallel_size=2,
                max_model_len=512,
                target_vllm_version="0.20.0",
            )

            preflight, direct = arms
            self.assertEqual(preflight.name, "preflight")
            self.assertEqual(preflight.kind, ArmKind.PREFLIGHT_LINT)
            self.assertIn("lint", preflight.command)
            self.assertIn("--format", preflight.command)
            self.assertEqual(
                preflight.command[preflight.command.index("--format") + 1],
                "json",
            )
            self.assertNotIn("doctor", preflight.command)
            self.assertNotIn("--run-runtime", preflight.command)
            self.assertNotIn("--probe-hardware", preflight.command)
            self.assertNotIn("--max-model-len", preflight.command)
            self.assertEqual(
                preflight.command[
                    preflight.command.index("--target-vllm-version") + 1
                ],
                "0.20.0",
            )
            self.assertEqual(preflight.result_path.name, "lint.json")
            self.assertEqual(preflight.target_vllm_version, "0.20.0")
            self.assertIn("metax_model_preflight.runtime.worker", direct.command)
            self.assertEqual(direct.target_vllm_version, "0.20.0")
            for command in (preflight.command, direct.command):
                self.assertIn("/models/example", command)
                self.assertEqual(
                    command[command.index("--tensor-parallel-size") + 1],
                    "2",
                )
            self.assertEqual(
                direct.command[direct.command.index("--max-model-len") + 1],
                "512",
            )


if __name__ == "__main__":
    unittest.main()
