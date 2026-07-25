from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from metax_model_preflight.assessment import FinalDecision, assess_public_stages
from metax_model_preflight.metax.environment import collect_environment
from metax_model_preflight.models import Finding, Stage, StageResult, Status
from metax_model_preflight.pipeline import _overall_status
from metax_model_preflight.runtime.classifier import classify_runtime_error
from metax_model_preflight.runtime.runner import run_minimal_runtime
from metax_model_preflight.runtime.worker import main as worker_main


class EnvironmentRuntimeTests(unittest.TestCase):
    @patch("metax_model_preflight.metax.environment.shutil.which")
    @patch("metax_model_preflight.metax.environment.run_official_collector")
    @patch("metax_model_preflight.metax.environment._run")
    def test_cpu_default_never_executes_mx_smi(
        self,
        run,
        official_collector,
        which,
    ) -> None:
        with patch.dict(
            "os.environ",
            {"METAX_PREFLIGHT_ENABLE_GPU": "1"},
            clear=True,
        ):
            environment = collect_environment(probe_hardware=False)

        run.assert_not_called()
        official_collector.assert_not_called()
        which.assert_not_called()
        self.assertFalse(environment["hardware"]["probe_executed"])
        self.assertIsNone(environment["hardware"]["mx_smi_path"])
        self.assertNotIn("official_collector", environment)

    @patch("metax_model_preflight.metax.environment.run_official_collector")
    @patch("metax_model_preflight.metax.environment._run")
    @patch("metax_model_preflight.metax.environment.shutil.which")
    def test_hardware_request_without_gpu_gate_skips_official_collector(
        self,
        which,
        run,
        official_collector,
    ) -> None:
        which.return_value = None
        with patch.dict("os.environ", {}, clear=True):
            environment = collect_environment(probe_hardware=True)

        run.assert_not_called()
        official_collector.assert_not_called()
        self.assertNotIn("official_collector", environment)

    @patch("metax_model_preflight.metax.environment.run_official_collector")
    @patch("metax_model_preflight.metax.environment._run")
    @patch("metax_model_preflight.metax.environment.shutil.which")
    def test_hardware_request_and_gpu_gate_use_official_collector(
        self,
        which,
        run,
        official_collector,
    ) -> None:
        which.return_value = None
        official_collector.return_value = {
            "collector": "vllm_collect_env",
            "status": "COMPLETED",
            "executed": True,
        }
        with patch.dict(
            "os.environ",
            {"METAX_PREFLIGHT_ENABLE_GPU": "1"},
            clear=True,
        ):
            environment = collect_environment(probe_hardware=True)

        run.assert_not_called()
        official_collector.assert_called_once_with()
        self.assertEqual(
            environment["official_collector"]["status"],
            "COMPLETED",
        )

    def test_runtime_pass_with_collector_mismatch_is_evidence_conflict(self) -> None:
        environment = StageResult(
            name=Stage.ENVIRONMENT,
            status=Status.UNKNOWN,
            required=True,
            executed=True,
            summary="environment sources disagree",
            findings=[
                Finding(
                    rule_id="MXPF-ENV-001",
                    status=Status.UNKNOWN,
                    stage=Stage.ENVIRONMENT,
                    summary="official and local environment sources disagree",
                    evidence={
                        "collector_mismatches": [
                            {
                                "field": "software.vllm",
                                "state": "MISMATCH",
                            }
                        ]
                    },
                ),
                Finding(
                    rule_id="MXPF-000-HARDWARE-TARGET",
                    status=Status.PASS,
                    stage=Stage.ENVIRONMENT,
                    summary="target hardware observed",
                ),
            ],
        )
        runtime = StageResult(
            name=Stage.RUNTIME,
            status=Status.PASS,
            required=True,
            executed=True,
            summary="bounded runtime passed",
        )

        status, summary = _overall_status([environment, runtime])
        assessment = assess_public_stages(
            {
                "static_model": {"status": "PASS"},
                "environment": {"status": "UNKNOWN"},
                "capability_match": {"status": "UNKNOWN"},
                "runtime": {
                    "status": "PASS",
                    "reason_code": "runtime.passed",
                },
            },
            legacy_status=status,
            legacy_summary=summary,
        )

        self.assertEqual(status, Status.UNKNOWN)
        self.assertIn("conflict", summary)
        self.assertEqual(assessment.final_decision, FinalDecision.UNKNOWN)
        self.assertEqual(assessment.reason_code, "evidence.conflict")

    def test_kernel_error_classification(self) -> None:
        result = classify_runtime_error(
            "RuntimeError: operator _C::scaled_fp4_quant.out does not exist"
        )
        self.assertEqual(result["category"], "KERNEL_MISSING")
        self.assertEqual(result["status"], "FAIL")

    def test_gptq_tensor_parallel_shape_error_is_configuration_failure(self) -> None:
        result = classify_runtime_error(
            "ValueError: The input size is not aligned with the quantized weight shape. "
            "This can be caused by too large tensor parallel size."
        )

        self.assertEqual(result["category"], "CONFIGURATION")
        self.assertEqual(result["status"], "FAIL")
        self.assertIn("tensor_parallel_size", result["suggestion"])
        self.assertIn("checkpoint", result["suggestion"])

    def test_incomplete_quantized_shape_alignment_text_stays_unknown(self) -> None:
        result = classify_runtime_error(
            "ValueError: The input size is not aligned with the quantized weight shape."
        )

        self.assertEqual(result["category"], "UNCLASSIFIED_RUNTIME")
        self.assertEqual(result["status"], "UNKNOWN")

    def test_missing_named_tokenizer_class_is_configuration_failure(self) -> None:
        result = classify_runtime_error(
            "ValueError: Tokenizer class TokenizersBackend does not exist "
            "or is not currently imported."
        )

        self.assertEqual(result["category"], "CONFIGURATION")
        self.assertEqual(result["status"], "FAIL")
        self.assertIn("tokenizer_config", result["suggestion"])

    def test_unknown_runtime_text_stays_unknown(self) -> None:
        result = classify_runtime_error("something new happened")
        self.assertEqual(result["category"], "UNCLASSIFIED_RUNTIME")
        self.assertEqual(result["status"], "UNKNOWN")

    @patch("metax_model_preflight.runtime.runner.subprocess.run")
    def test_runtime_gate_prevents_worker_process(self, run) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ",
            {},
            clear=True,
        ):
            result = run_minimal_runtime(
                model_path=Path(directory) / "model",
                work_dir=Path(directory) / "runtime",
                enabled=True,
            )

        run.assert_not_called()
        self.assertFalse(result.executed)
        self.assertEqual(result.status, Status.UNKNOWN)

    @patch("metax_model_preflight.runtime.runner.subprocess.run")
    def test_runtime_success_persists_runner_classification(self, run) -> None:
        with tempfile.TemporaryDirectory() as directory:
            work_dir = Path(directory) / "runtime"

            def completed(command, **kwargs):
                result_path = Path(command[command.index("--result") + 1])
                result_path.write_text(
                    json.dumps(
                        {
                            "status": "PASS",
                            "last_completed_phase": "prefill_and_decode",
                            "generated_token_count": 2,
                            "phases": {
                                name: {"status": "PASS", "duration_ms": None}
                                for name in (
                                    "initialization",
                                    "weight_load",
                                    "prefill",
                                    "decode",
                                )
                            },
                            "worker": {
                                "workload_completed": True,
                                "completion_recorded": True,
                                "cleanup": {
                                    "attempted": True,
                                    "completed": True,
                                },
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 0)

            run.side_effect = completed
            with patch.dict(
                "os.environ",
                {"METAX_PREFLIGHT_ENABLE_GPU": "1"},
                clear=True,
            ):
                result = run_minimal_runtime(
                    model_path=Path(directory) / "model",
                    work_dir=work_dir,
                    enabled=True,
                )

            persisted = json.loads(
                (work_dir / "runtime-result.json").read_text(encoding="utf-8")
            )

        self.assertTrue(result.executed)
        self.assertEqual(result.status, Status.PASS)
        self.assertEqual(persisted["generated_token_count"], 2)
        self.assertEqual(persisted["runner"]["classified_status"], "PASS")
        self.assertEqual(persisted["runner"]["classification"]["category"], "NONE")
        self.assertTrue(persisted["runner"]["process_exit_observed"])
        self.assertTrue(persisted["runner"]["clean_exit_observed"])
        self.assertFalse(persisted["runner"]["evidence_gaps"])

    @patch("metax_model_preflight.runtime.runner.subprocess.run")
    def test_runtime_missing_phase_cannot_pass(self, run) -> None:
        with tempfile.TemporaryDirectory() as directory:
            work_dir = Path(directory) / "runtime"

            def completed(command, **kwargs):
                del kwargs
                result_path = Path(command[command.index("--result") + 1])
                result_path.write_text(
                    json.dumps(
                        {
                            "status": "PASS",
                            "phases": {
                                name: {"status": "PASS"}
                                for name in (
                                    "initialization",
                                    "weight_load",
                                    "prefill",
                                )
                            },
                            "worker": {
                                "workload_completed": True,
                                "completion_recorded": True,
                                "cleanup": {
                                    "attempted": True,
                                    "completed": True,
                                },
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 0)

            run.side_effect = completed
            with patch.dict(
                "os.environ",
                {"METAX_PREFLIGHT_ENABLE_GPU": "1"},
                clear=True,
            ):
                result = run_minimal_runtime(
                    model_path=Path(directory) / "model",
                    work_dir=work_dir,
                    enabled=True,
                )
            persisted = json.loads(
                (work_dir / "runtime-result.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result.status, Status.UNKNOWN)
        self.assertEqual(
            persisted["runner"]["classification"]["category"],
            "INCOMPLETE_RUNTIME_EVIDENCE",
        )
        self.assertIn(
            "runtime phase decode is not PASS",
            persisted["runner"]["evidence_gaps"],
        )

    @patch("metax_model_preflight.runtime.runner.subprocess.run")
    def test_runtime_missing_cleanup_cannot_pass(self, run) -> None:
        with tempfile.TemporaryDirectory() as directory:
            work_dir = Path(directory) / "runtime"

            def completed(command, **kwargs):
                del kwargs
                result_path = Path(command[command.index("--result") + 1])
                result_path.write_text(
                    json.dumps(
                        {
                            "status": "PASS",
                            "phases": {
                                name: {"status": "PASS"}
                                for name in (
                                    "initialization",
                                    "weight_load",
                                    "prefill",
                                    "decode",
                                )
                            },
                            "worker": {
                                "workload_completed": True,
                                "completion_recorded": True,
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 0)

            run.side_effect = completed
            with patch.dict(
                "os.environ",
                {"METAX_PREFLIGHT_ENABLE_GPU": "1"},
                clear=True,
            ):
                result = run_minimal_runtime(
                    model_path=Path(directory) / "model",
                    work_dir=work_dir,
                    enabled=True,
                )
            persisted = json.loads(
                (work_dir / "runtime-result.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result.status, Status.UNKNOWN)
        self.assertIn(
            "worker cleanup was not attempted",
            persisted["runner"]["evidence_gaps"],
        )

    @patch("metax_model_preflight.runtime.runner.subprocess.run")
    def test_runtime_timeout_still_creates_result_artifact(self, run) -> None:
        run.side_effect = subprocess.TimeoutExpired(["worker"], 1)
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ",
            {"METAX_PREFLIGHT_ENABLE_GPU": "1"},
            clear=True,
        ):
            work_dir = Path(directory) / "runtime"
            result = run_minimal_runtime(
                model_path=Path(directory) / "model",
                work_dir=work_dir,
                enabled=True,
                timeout_seconds=1,
            )
            persisted = json.loads(
                (work_dir / "runtime-result.json").read_text(encoding="utf-8")
            )

        self.assertTrue(result.executed)
        self.assertEqual(result.status, Status.UNKNOWN)
        self.assertTrue(persisted["runner"]["timed_out"])
        self.assertEqual(persisted["runner"]["returncode"], 124)
        self.assertFalse(persisted["runner"]["clean_exit_observed"])

    def test_worker_records_four_phases_cleanup_and_completion(self) -> None:
        fake_vllm = types.ModuleType("vllm")

        class FakeSamplingParams:
            def __init__(self, **kwargs) -> None:
                self.options = kwargs

        class FakeLLM:
            def __init__(self, **kwargs) -> None:
                self.options = kwargs

            def generate(self, prompts, params, *, use_tqdm):
                del prompts, params, use_tqdm
                return [
                    SimpleNamespace(
                        outputs=[SimpleNamespace(token_ids=[101, 102])]
                    )
                ]

        fake_vllm.LLM = FakeLLM
        fake_vllm.SamplingParams = FakeSamplingParams

        with tempfile.TemporaryDirectory() as directory:
            result_path = Path(directory) / "runtime-result.json"
            argv = [
                "runtime.worker",
                "--model",
                str(Path(directory) / "model"),
                "--result",
                str(result_path),
            ]
            with (
                patch.dict(sys.modules, {"vllm": fake_vllm}),
                patch.dict(
                    "os.environ",
                    {"METAX_PREFLIGHT_ENABLE_GPU": "1"},
                    clear=True,
                ),
                patch.object(sys, "argv", argv),
            ):
                exit_code = worker_main()
            persisted = json.loads(result_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(persisted["status"], "PASS")
        self.assertEqual(
            {
                name: value["status"]
                for name, value in persisted["phases"].items()
            },
            {
                "initialization": "PASS",
                "weight_load": "PASS",
                "prefill": "PASS",
                "decode": "PASS",
            },
        )
        self.assertTrue(persisted["worker"]["workload_completed"])
        self.assertTrue(persisted["worker"]["completion_recorded"])
        self.assertTrue(persisted["worker"]["cleanup"]["attempted"])
        self.assertTrue(persisted["worker"]["cleanup"]["completed"])
        self.assertEqual(persisted["last_completed_phase"], "cleanup")


if __name__ == "__main__":
    unittest.main()
