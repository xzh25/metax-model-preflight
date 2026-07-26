from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from metax_model_preflight.cli import main

from .helpers import make_quant_model, write_json


class CliTests(unittest.TestCase):
    def test_evaluate_cases_reports_thresholds(self) -> None:
        cases = Path(__file__).resolve().parents[1] / "cases"
        stdout = StringIO()

        with redirect_stdout(stdout):
            exit_code = main(["evaluate-cases", "--cases-dir", str(cases)])

        result = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 2)
        self.assertTrue(result["failure_recall"]["meets_threshold"])
        self.assertFalse(result["false_block_rate"]["evidence_complete"])
        self.assertFalse(result["meets_thresholds"])

    def test_cpu_doctor_creates_unknown_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            model.mkdir()
            make_quant_model(model)
            output = base / "evidence"
            stdout = StringIO()
            with redirect_stdout(stdout):
                exit_code = main(
                    ["doctor", str(model), "--output-dir", str(output)]
                )
            self.assertEqual(exit_code, 3)
            self.assertTrue((output / "report.json").is_file())
            self.assertIn("Final decision: UNKNOWN", stdout.getvalue())

    def test_missing_model_is_unknown_not_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "evidence"
            stdout = StringIO()
            stderr = StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exit_code = main(
                    [
                        "doctor",
                        str(Path(directory) / "not-a-model"),
                        "--output-dir",
                        str(output),
                    ]
                )
            self.assertEqual(exit_code, 3)
            self.assertTrue((output / "report.json").is_file())
            self.assertNotIn("Traceback", stderr.getvalue())

    def test_check_report_exit_codes_use_public_validity_states(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            model.mkdir()
            make_quant_model(model)
            output = base / "evidence"
            with redirect_stdout(StringIO()):
                main(["doctor", str(model), "--output-dir", str(output)])

            stdout = StringIO()
            with redirect_stdout(stdout):
                valid_exit = main(["check-report", str(output / "report.json")])
            self.assertEqual(valid_exit, 0)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "VALID")

            with (model / "config.json").open("a", encoding="utf-8") as stream:
                stream.write(" ")
            stdout = StringIO()
            with redirect_stdout(stdout):
                stale_exit = main(["check-report", str(output / "report.json")])
            self.assertEqual(stale_exit, 2)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "STALE")

    def test_check_report_unknown_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            output = base / "evidence"
            with redirect_stdout(StringIO()):
                main(
                    [
                        "doctor",
                        str(base / "missing-model"),
                        "--output-dir",
                        str(output),
                    ]
                )

            stdout = StringIO()
            with redirect_stdout(stdout):
                exit_code = main(["check-report", str(output / "report.json")])
            self.assertEqual(exit_code, 3)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "UNKNOWN")

    def test_export_support_command_creates_only_the_public_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            model.mkdir()
            make_quant_model(model)
            evidence = base / "evidence"
            with redirect_stdout(StringIO()):
                main(["doctor", str(model), "--output-dir", str(evidence)])

            support = base / "support"
            stdout = StringIO()
            with redirect_stdout(stdout):
                exit_code = main(
                    [
                        "export-support",
                        str(evidence),
                        "--output-dir",
                        str(support),
                    ]
                )

            result = json.loads(stdout.getvalue())
            self.assertEqual(exit_code, 0)
            self.assertEqual(result["file_count"], 3)
            self.assertEqual(
                {path.name for path in support.iterdir()},
                {"manifest.json", "report.json", "report.txt"},
            )
            public_report = json.loads(
                (support / "report.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("internal", public_report["extensions"])

    def test_capabilities_command_rejects_unknown_schema_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "invalid-capability.json"
            write_json(
                manifest,
                {
                    "schema_version": "999",
                    "capability_id": "forged",
                    "authority": "official",
                },
            )
            stderr = StringIO()

            with redirect_stderr(stderr):
                exit_code = main(["capabilities", str(manifest)])

            self.assertEqual(exit_code, 64)
            self.assertIn("unsupported capability schema_version", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
