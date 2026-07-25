from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from metax_model_preflight.benchmark import (
    GPU_GATE,
    ArmKind,
    ArmSpec,
    build_default_arms,
    run_ab_benchmark,
)


def _python_command(code: str, *arguments: str) -> tuple[str, ...]:
    return (sys.executable, "-c", code, *arguments)


class BenchmarkHarnessTests(unittest.TestCase):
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
            direct_payload = {
                "status": "UNKNOWN",
                "last_completed_phase": "worker_started",
                "phases": {},
                "error": "unsupported quantization configuration",
            }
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
            self.assertEqual(
                report["comparison"][
                    "actionable_diagnostic_time_saved_seconds"
                ]["status"],
                "OBSERVED",
            )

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
            sleep = _python_command("import time; time.sleep(0.15)")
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
                self.assertGreater(arm["sampler"]["sample_count"], 0)

    def test_default_arms_keep_configuration_equal_and_preflight_static(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            arms = build_default_arms(
                python_executable="/runtime/python",
                model="/models/example",
                artifact_root=Path(directory) / "artifacts",
                tensor_parallel_size=2,
                max_model_len=512,
            )

            preflight, direct = arms
            self.assertEqual(preflight.name, "preflight")
            self.assertNotIn("--run-runtime", preflight.command)
            self.assertIn("--probe-hardware", preflight.command)
            self.assertIn("metax_model_preflight.runtime.worker", direct.command)
            for command in (preflight.command, direct.command):
                self.assertIn("/models/example", command)
                self.assertEqual(
                    command[command.index("--tensor-parallel-size") + 1],
                    "2",
                )
                self.assertEqual(
                    command[command.index("--max-model-len") + 1],
                    "512",
                )


if __name__ == "__main__":
    unittest.main()
