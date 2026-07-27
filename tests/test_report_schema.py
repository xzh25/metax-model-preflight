from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from metax_model_preflight.pipeline import DoctorOptions, run_doctor
from metax_model_preflight.reporting.schema_adapter import adapt_report
from metax_model_preflight.reporting.text import render_text_report

from .helpers import make_quant_model


class PublicReportSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        schema_path = (
            Path(__file__).resolve().parents[1] / "schemas" / "report.schema.json"
        )
        cls.schema = json.loads(schema_path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(cls.schema)
        cls.validator = Draft202012Validator(
            cls.schema,
            format_checker=FormatChecker(),
        )

    def assert_schema_valid(self, report: object) -> None:
        errors = sorted(
            self.validator.iter_errors(report),
            key=lambda error: tuple(str(item) for item in error.absolute_path),
        )
        if errors:
            details = "\n".join(
                f"{'/'.join(str(item) for item in error.absolute_path) or '<root>'}: "
                f"{error.message}"
                for error in errors
            )
            self.fail(f"public report does not match report.schema.json:\n{details}")

    def test_cpu_doctor_report_matches_public_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            model.mkdir()
            make_quant_model(model)
            output = base / "evidence"

            result = run_doctor(
                DoctorOptions(
                    model=str(model),
                    output_dir=output,
                )
            )

            persisted = json.loads(
                (output / "report.json").read_text(encoding="utf-8")
            )
            self.assert_schema_valid(result.report)
            self.assert_schema_valid(persisted)
            self.assertEqual(persisted, dict(result.report))
            self.assertEqual(
                persisted["assessment"],
                {
                    "static_model": "UNKNOWN",
                    "environment_match": "UNKNOWN",
                    "capability_match": "UNDECLARED",
                    "runtime_smoke_eager": "NOT_RUN",
                    "runtime_default_path": "NOT_RUN",
                },
            )
            self.assertEqual(
                persisted["decision"]["final_decision"],
                "UNKNOWN",
            )
            self.assertEqual(result.report.get("model"), persisted["model"])
            self.assertEqual(
                set(persisted["stages"]),
                {"static_model", "environment", "capability_match", "runtime"},
            )
            self.assertEqual(persisted["stages"]["runtime"]["status"], "UNKNOWN")
            self.assertEqual(
                persisted["stages"]["runtime"]["reason_code"],
                "runtime.not_run",
            )
            self.assertIn("internal", persisted["extensions"])
            artifact_ids = {
                item["artifact_id"] for item in persisted["evidence"]["artifacts"]
            }
            evidence_refs = {
                reference
                for finding in persisted["findings"]
                for reference in finding["evidence_refs"]
            }
            self.assertTrue(evidence_refs)
            self.assertLessEqual(evidence_refs, artifact_ids)
            rendered = render_text_report(persisted)
            self.assertIn("Final decision: UNKNOWN", rendered)
            self.assertIn("static_model", rendered)
            self.assertEqual(
                (output / "report.txt").read_text(encoding="utf-8"),
                rendered,
            )

    def test_unresolved_model_still_produces_schema_valid_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            missing = base / "missing-model"
            output = base / "evidence"

            run_doctor(
                DoctorOptions(
                    model=str(missing),
                    output_dir=output,
                )
            )

            persisted = json.loads(
                (output / "report.json").read_text(encoding="utf-8")
            )
            self.assert_schema_valid(persisted)
            self.assertEqual(persisted["model"]["inspection_status"], "UNKNOWN")
            self.assertEqual(persisted["decision"]["status"], "UNKNOWN")
            self.assertIsNone(persisted["decision"]["deployable"])

    def test_adapter_requires_four_phases_and_worker_lifecycle_for_runtime_pass(
        self,
    ) -> None:
        complete_result = {
            "status": "PASS",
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
            "runner": {
                "returncode": 0,
                "timed_out": False,
                "process_exit_observed": True,
                "clean_exit_observed": True,
            },
        }

        def adapt(result: dict[str, object]) -> dict[str, object]:
            runtime_stage = {
                "name": "runtime",
                "status": "PASS",
                "required": True,
                "executed": True,
                "summary": "runtime completed",
                "duration_ms": 1,
                "findings": [],
                "evidence": {"result": result},
            }
            return adapt_report(
                {
                    "schema_version": "1.0",
                    "report_id": "runtime-adapter-test",
                    "generated_at": "2026-07-25T00:00:00+00:00",
                    "status": "PASS",
                    "summary": "runtime completed",
                    "tool": {
                        "version": "test",
                        "rule_catalog_version": "test",
                        "build_revision": None,
                    },
                    "request": {
                        "model": "/tmp/model",
                        "revision": None,
                        "allow_download": False,
                        "probe_hardware": True,
                        "run_runtime": True,
                        "tensor_parallel_size": 1,
                        "max_model_len": 256,
                        "runtime_timeout_seconds": 30,
                    },
                    "model": {},
                    "environment": {},
                    "capability": {},
                    "runtime": runtime_stage,
                    "stages": [runtime_stage],
                    "findings": [],
                    "validity": {"status": "UNKNOWN", "keys": {}},
                }
            )

        complete = adapt(deepcopy(complete_result))
        self.assertEqual(complete["stages"]["runtime"]["status"], "PASS")
        self.assertEqual(
            complete["decision"]["final_decision"],
            "OBSERVED_RUNTIME_PASS",
        )
        self.assertIsNone(complete["decision"]["deployable"])
        self.assertEqual(
            {
                check["name"]: check["status"]
                for check in complete["stages"]["runtime"]["checks"]
            },
            {
                "runtime.initialization": "PASS",
                "runtime.weight_load": "PASS",
                "runtime.prefill": "PASS",
                "runtime.decode": "PASS",
            },
        )

        missing_phase_result = deepcopy(complete_result)
        del missing_phase_result["phases"]["decode"]
        missing_phase = adapt(missing_phase_result)
        self.assertEqual(missing_phase["stages"]["runtime"]["status"], "UNKNOWN")
        self.assertEqual(missing_phase["decision"]["status"], "UNKNOWN")
        self.assertEqual(
            {
                check["name"]: check["status"]
                for check in missing_phase["stages"]["runtime"]["checks"]
            }["runtime.decode"],
            "UNKNOWN",
        )

        missing_cleanup_result = deepcopy(complete_result)
        missing_cleanup_result["worker"]["cleanup"]["completed"] = False
        missing_cleanup = adapt(missing_cleanup_result)
        self.assertEqual(missing_cleanup["stages"]["runtime"]["status"], "UNKNOWN")
        self.assertEqual(missing_cleanup["decision"]["status"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
