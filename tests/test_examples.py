from __future__ import annotations

import json
import platform
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.create_synthetic_fixture import create_fixture
from examples.generate_sample_bundle import generate_sample_bundle
from metax_model_preflight.reporting.validity import (
    RULE_CATALOG_VERSION,
    check_report_validity,
    quick_model_state_fingerprint,
)

_CREDENTIAL_TOKEN = re.compile(
    r"\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9_]{20,}|"
    r"hf_[A-Za-z0-9]{16,})\b"
)


class SyntheticExampleTests(unittest.TestCase):
    def test_fixture_and_generated_bundle_are_reproducible_and_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            first_model = create_fixture(base / "first" / "synthetic-model")
            second_model = create_fixture(base / "second" / "synthetic-model")
            self.assertEqual(
                quick_model_state_fingerprint(first_model),
                quick_model_state_fingerprint(second_model),
            )

            output = base / "sample-report"
            with patch(
                "metax_model_preflight.metax.environment._read_maca_version",
                return_value={
                    "version": "3.5.3.20",
                    "source": "/opt/maca/Version.txt",
                },
            ):
                generated = generate_sample_bundle(first_model, output)
            self.assertEqual(generated["validation"]["status"], "VALID")
            self.assertFalse(generated["validation"]["schema_errors"])
            self.assertFalse(generated["validation"]["integrity_errors"])
            self.assertFalse(list(output.rglob("*.safetensors")))

            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["request"]["model_input"], "synthetic-model")
            self.assertEqual(report["model"]["source"], "synthetic-model")
            self.assertNotIn("internal", report["extensions"])
            self.assertFalse(report["extensions"]["sample"]["model_weights_in_bundle"])
            self.assertEqual(report["decision"]["final_decision"], "UNKNOWN")
            self.assertEqual(report["assessment"]["runtime_smoke_eager"], "NOT_RUN")

            text = "\n".join(
                path.read_text(encoding="utf-8")
                for path in output.rglob("*")
                if path.is_file()
            )
            for forbidden in (
                str(base),
                str(first_model),
                str(Path.home()),
                platform.node(),
            ):
                if forbidden:
                    self.assertNotIn(forbidden, text)
            self.assertNotIn("/opt/maca/Version.txt", text)
            self.assertIn("<machine-path>", text)
            self.assertIsNone(_CREDENTIAL_TOKEN.search(text))

    def test_committed_bundle_has_valid_schema_and_integrity(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        sample = project_root / "examples" / "sample-report"
        report_path = sample / "report.json"
        self.assertTrue(report_path.is_file())
        self.assertFalse(list(sample.rglob("*.safetensors")))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            report["tool"]["ruleset_version"],
            RULE_CATALOG_VERSION,
        )

        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(Path(directory) / "synthetic-model")
            validation = check_report_validity(report_path, model_root=model)

        self.assertFalse(validation["schema_errors"])
        self.assertFalse(validation["integrity_errors"])
        self.assertIn(validation["status"], {"VALID", "STALE"})

        text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sample.rglob("*")
            if path.is_file()
        )
        self.assertNotIn(str(Path.home()), text)
        if platform.node():
            self.assertNotIn(platform.node(), text)
        self.assertIsNone(_CREDENTIAL_TOKEN.search(text))


if __name__ == "__main__":
    unittest.main()
