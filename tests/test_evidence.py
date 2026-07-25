from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from metax_model_preflight.metax.environment import collect_environment
from metax_model_preflight.pipeline import DoctorOptions, run_doctor
from metax_model_preflight.reporting.evidence import write_evidence_bundle
from metax_model_preflight.reporting.validity import (
    check_report_validity,
    make_validity,
    validity_keys,
)
from metax_model_preflight.util import sha256_file, sha256_json

from .helpers import capability, make_quant_model, write_json


class EvidenceTests(unittest.TestCase):
    def test_bundle_and_staleness(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            model.mkdir()
            make_quant_model(model)
            environment = collect_environment(probe_hardware=False)
            empty_capability = sha256_json({})
            keys = validity_keys(
                model_root=model,
                environment=environment,
                capability_fingerprint=empty_capability,
            )
            report = {
                "schema_version": "1.0",
                "report_id": "test",
                "generated_at": "2026-07-25T00:00:00+00:00",
                "status": "UNKNOWN",
                "summary": "test",
                "execution_mode": "cpu-static",
                "tool": {"name": "metax-model-preflight", "version": "test"},
                "model": {"source": {"root": str(model)}},
                "environment": environment,
                "capability": {"source_path": None},
                "stages": [],
                "findings": [],
                "validity": make_validity(keys),
            }
            bundle = write_evidence_bundle(base / "evidence", report, tensor_manifest=[])
            report_path = Path(bundle["report"])
            current = check_report_validity(report_path, model_root=model)
            self.assertEqual(current["status"], "VALID")
            self.assertEqual(current["format"], "legacy")

            with (model / "config.json").open("a", encoding="utf-8") as stream:
                stream.write(" ")
            stale = check_report_validity(report_path, model_root=model)
            self.assertEqual(stale["status"], "STALE")
            self.assertIn("model_state", {item["key"] for item in stale["changes"]})

            manifest = json.loads(
                (base / "evidence" / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["complete"])
            self.assertIn(
                "Verdict:       UNKNOWN",
                (base / "evidence" / "report.txt").read_text(encoding="utf-8"),
            )

    def test_public_report_uses_model_and_capability_references(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            model.mkdir()
            make_quant_model(model)
            capability_path = base / "capability.json"
            capability_value = capability()
            write_json(capability_path, capability_value)
            output = base / "evidence"

            run_doctor(
                DoctorOptions(
                    model=str(model),
                    output_dir=output,
                    capability_path=capability_path,
                )
            )
            report_path = output / "report.json"
            current = check_report_validity(report_path)
            self.assertEqual(current["status"], "VALID")
            self.assertEqual(current["format"], "public")
            self.assertFalse(current["schema_errors"])
            self.assertFalse(current["integrity_errors"])
            self.assertTrue((output / "capability-snapshot.json").is_file())
            persisted = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(
                persisted["capability"]["snapshot_artifact"],
                "capability-snapshot.json",
            )

            capability_value["notes"].append("changed after the report")
            write_json(capability_path, capability_value)
            stale = check_report_validity(report_path)
            self.assertEqual(stale["status"], "STALE")
            self.assertIn(
                "capability_digest",
                {item["key"] for item in stale["changes"]},
            )

    def test_public_report_falls_back_to_internal_model_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            model.mkdir()
            make_quant_model(model)
            output = base / "evidence"
            run_doctor(DoctorOptions(model=str(model), output_dir=output))
            report_path = output / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["model"]["source"] = "missing-relative-model"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            report_entry = next(
                item for item in manifest["files"] if item["path"] == "report.json"
            )
            report_entry["size"] = report_path.stat().st_size
            report_entry["sha256"] = sha256_file(report_path)
            write_json(manifest_path, manifest)

            current = check_report_validity(report_path)
            self.assertEqual(current["status"], "VALID")

    def test_public_report_tampering_fails_bundle_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            model.mkdir()
            make_quant_model(model)
            output = base / "evidence"
            run_doctor(DoctorOptions(model=str(model), output_dir=output))
            report_path = output / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["decision"]["status"] = "UNKNOWN"
            report["decision"]["deployable"] = True
            report_path.write_text(json.dumps(report), encoding="utf-8")

            result = check_report_validity(report_path)

            self.assertEqual(result["status"], "UNKNOWN")
            self.assertTrue(result["schema_errors"])
            self.assertIn(
                "manifest sha256 mismatch: report.json",
                result["integrity_errors"],
            )

    def test_gpu_report_without_current_hardware_probe_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model"
            model.mkdir()
            make_quant_model(model)
            output = base / "evidence"

            probed_environment = collect_environment(probe_hardware=False)
            probed_environment["hardware"].update(
                {
                    "probe_requested": True,
                    "probe_executed": True,
                    "attached_gpu_count": 2,
                    "gpu_models": ["MetaX C500", "MetaX C500"],
                    "gpu_memory_total_mib": [65536, 65536],
                    "driver_version": "test-driver",
                    "maca_version": "test-maca",
                }
            )
            probed_environment["fingerprint"] = sha256_json(
                {
                    "hardware": probed_environment["hardware"],
                    "software": probed_environment["software"],
                }
            )
            with patch(
                "metax_model_preflight.pipeline.collect_environment",
                return_value=probed_environment,
            ):
                run_doctor(
                    DoctorOptions(
                        model=str(model),
                        output_dir=output,
                        probe_hardware=True,
                    )
                )

            report_path = output / "report.json"
            without_probe = check_report_validity(report_path)
            self.assertEqual(without_probe["status"], "UNKNOWN")
            self.assertTrue(without_probe["hardware_probe_required"])
            self.assertIn(
                "hardware_fingerprint",
                without_probe["unverifiable"],
            )
            self.assertNotIn(
                "hardware_fingerprint",
                {change["key"] for change in without_probe["changes"]},
            )

            with patch(
                "metax_model_preflight.reporting.validity.collect_environment",
                return_value=probed_environment,
            ):
                with_probe = check_report_validity(
                    report_path,
                    probe_hardware=True,
                )
            self.assertEqual(with_probe["status"], "VALID")
            self.assertFalse(with_probe["hardware_probe_required"])


if __name__ == "__main__":
    unittest.main()
