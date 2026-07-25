from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from metax_model_preflight.checks import capability_findings, environment_findings
from metax_model_preflight.errors import CapabilityError
from metax_model_preflight.metax.capabilities import load_capabilities
from metax_model_preflight.model.inspector import inspect_model
from metax_model_preflight.model.resolver import resolve_model
from metax_model_preflight.models import Status
from metax_model_preflight.util import sha256_file

from .helpers import capability, make_quant_model, write_json

ROOT = Path(__file__).resolve().parents[1]
CAPABILITY_PATHS = sorted((ROOT / "data" / "capabilities").glob("*.json"))


class CapabilityTests(unittest.TestCase):
    def _inspect(self, root: Path, bits: int = 4):
        reader = make_quant_model(root, bits=bits)
        return inspect_model(resolve_model(str(root)), tensor_reader=reader)

    @staticmethod
    def _environment() -> dict:
        return {
            "software": {
                "torch": "2.8.0",
                "vllm": "0.23.0",
                "vllm_metax": "0.23.0",
                "mcoplib": "1.0.0",
            },
            "hardware": {
                "probe_executed": False,
                "gpu_models": [],
                "gpu_memory_total_mib": [],
            },
        }

    def test_authoritative_mismatch_is_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inspection = self._inspect(root, bits=8)
            manifest = root / "capability.json"
            write_json(manifest, capability(bits=[4]))
            profile = load_capabilities(manifest)
            finding = next(
                item
                for item in capability_findings(inspection, profile)
                if item.rule_id == "MXPF-QUANT-001"
            )
            self.assertEqual(finding.status, Status.FAIL)

    def test_provisional_mismatch_is_unknown_not_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inspection = self._inspect(root, bits=8)
            manifest = root / "capability.json"
            write_json(manifest, capability(authority="provisional", bits=[4]))
            profile = load_capabilities(manifest)
            findings = capability_findings(inspection, profile)
            bits = next(item for item in findings if item.rule_id == "MXPF-QUANT-001")
            authority = next(
                item
                for item in findings
                if item.rule_id == "MXPF-CAPABILITY-AUTHORITY"
            )
            self.assertEqual(bits.status, Status.UNKNOWN)
            self.assertEqual(authority.status, Status.UNKNOWN)

    def test_null_constraint_means_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inspection = self._inspect(root)
            value = capability()
            value["constraints"]["quantization_profiles"][0]["group_sizes"] = None
            manifest = root / "capability.json"
            write_json(manifest, value)
            profile = load_capabilities(manifest)
            finding = next(
                item
                for item in capability_findings(inspection, profile)
                if item.rule_id == "MXPF-QUANT-002"
            )
            self.assertEqual(finding.status, Status.UNKNOWN)

    def test_quantization_profiles_are_never_merged_as_a_cartesian_product(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root, bits=4, group_size=64)
            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )
            value = capability(bits=[4, 8])
            template = value["constraints"]["quantization_profiles"][0]
            profile_a = {
                **copy.deepcopy(template),
                "profile_id": "gptq-4bit-g128",
                "bits": [4],
                "group_sizes": [128],
            }
            profile_b = {
                **copy.deepcopy(template),
                "profile_id": "gptq-8bit-g64",
                "bits": [8],
                "group_sizes": [64],
            }
            value["constraints"]["quantization_profiles"] = [
                profile_a,
                profile_b,
            ]
            manifest = root / "capability.json"
            write_json(manifest, value)

            findings = {
                item.rule_id: item
                for item in capability_findings(
                    inspection,
                    load_capabilities(manifest),
                )
            }

            self.assertEqual(findings["MXPF-MODEL-001"].status, Status.FAIL)
            self.assertEqual(findings["MXPF-QUANT-001"].status, Status.FAIL)
            self.assertEqual(findings["MXPF-QUANT-002"].status, Status.FAIL)
            self.assertNotEqual(findings["MXPF-QUANT-003"].status, Status.PASS)

    def test_profile_manifest_does_not_fall_back_to_flat_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inspection = self._inspect(root)
            value = capability()
            value["constraints"]["quantization_profiles"] = [
                value["constraints"]["quantization_profiles"][1]
            ]
            manifest = root / "capability.json"
            write_json(manifest, value)

            findings = {
                item.rule_id: item
                for item in capability_findings(
                    inspection,
                    load_capabilities(manifest),
                )
            }

            self.assertEqual(findings["MXPF-MODEL-001"].status, Status.FAIL)
            self.assertNotEqual(findings["MXPF-QUANT-001"].status, Status.PASS)

    def test_one_complete_quantization_profile_can_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inspection = self._inspect(root)
            manifest = root / "capability.json"
            write_json(manifest, capability())
            findings = {
                item.rule_id: item
                for item in capability_findings(
                    inspection,
                    load_capabilities(manifest),
                )
            }

            self.assertEqual(findings["MXPF-MODEL-001"].status, Status.PASS)
            self.assertEqual(findings["MXPF-QUANT-001"].status, Status.PASS)
            self.assertEqual(findings["MXPF-QUANT-002"].status, Status.PASS)

    def test_all_supported_software_declarations_must_match_for_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = capability()
            value["constraints"]["software_components"] = [
                {
                    "name": "torch",
                    "version_spec": "==2.8.0",
                    "state": "supported",
                    "source_ids": [],
                },
                {
                    "name": "mcoplib",
                    "version_spec": "==9.9.9",
                    "state": "supported",
                    "source_ids": [],
                },
            ]
            manifest = root / "capability.json"
            write_json(manifest, value)

            finding = next(
                item
                for item in environment_findings(
                    self._environment(),
                    load_capabilities(manifest),
                )
                if item.rule_id == "MXPF-ENV-001"
            )

            self.assertEqual(finding.status, Status.UNKNOWN)
            self.assertEqual(
                [item["name"] for item in finding.evidence["component_mismatches"]],
                ["mcoplib"],
            )

    def test_all_supported_software_declarations_can_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = capability()
            value["constraints"]["software_components"] = [
                {
                    "name": "torch",
                    "version_spec": "==2.8.0",
                    "state": "supported",
                    "source_ids": [],
                },
                {
                    "name": "mcoplib",
                    "version_spec": "==1.0.0",
                    "state": "supported",
                    "source_ids": [],
                },
            ]
            manifest = root / "capability.json"
            write_json(manifest, value)

            finding = next(
                item
                for item in environment_findings(
                    self._environment(),
                    load_capabilities(manifest),
                )
                if item.rule_id == "MXPF-ENV-001"
            )

            self.assertEqual(finding.status, Status.PASS)

    def test_explicit_unsupported_software_needs_exhaustive_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = capability()
            value["constraints"]["software_components"] = [
                {
                    "name": "mcoplib",
                    "version_spec": "==1.0.0",
                    "state": "unsupported",
                    "source_ids": [],
                }
            ]
            value["constraints"]["coverage"]["software_components"] = "partial"
            manifest = root / "capability.json"
            write_json(manifest, value)
            partial = next(
                item
                for item in environment_findings(
                    self._environment(),
                    load_capabilities(manifest),
                )
                if item.rule_id == "MXPF-ENV-001"
            )
            self.assertEqual(partial.status, Status.UNKNOWN)

            value["constraints"]["coverage"]["software_components"] = "exhaustive"
            write_json(manifest, value)
            exhaustive = next(
                item
                for item in environment_findings(
                    self._environment(),
                    load_capabilities(manifest),
                )
                if item.rule_id == "MXPF-ENV-001"
            )
            self.assertEqual(exhaustive.status, Status.FAIL)

    def test_schema_invalid_capability_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "capability.json"
            write_json(
                manifest,
                {
                    "$schema": "../../schemas/capability.schema.json",
                    "schema_version": "1.0.0",
                    "capability_id": "incomplete-capability",
                    "authority": "official",
                },
            )

            with self.assertRaisesRegex(CapabilityError, "violates capability.schema.json"):
                load_capabilities(manifest)

    def test_unknown_capability_schema_version_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "capability.json"
            value = capability()
            value["schema_version"] = "9.9.9"
            write_json(manifest, value)

            with self.assertRaisesRegex(CapabilityError, "unsupported.*9.9.9"):
                load_capabilities(manifest)

    def test_repository_capability_manifests_match_schema(self) -> None:
        self.assertTrue(CAPABILITY_PATHS)
        for path in CAPABILITY_PATHS:
            with self.subTest(path=path):
                profile = load_capabilities(path)
                self.assertEqual(profile.source_path, path.resolve())
                self.assertTrue(profile.profile_id)

    def test_observed_capability_manifest_stays_narrow_and_non_authoritative(
        self,
    ) -> None:
        path = ROOT / "data" / "capabilities" / "c500-observed-20260725.json"
        profile = load_capabilities(path)
        raw = profile.raw

        self.assertEqual(profile.authority_level, "observed")
        self.assertFalse(profile.is_authoritative)
        self.assertTrue(
            set(raw["constraints"]["coverage"].values()) <= {"partial", "unknown"}
        )
        self.assertEqual(len(raw["constraints"]["quantization_profiles"]), 2)
        for item in raw["constraints"]["quantization_profiles"]:
            self.assertEqual(item["model_architectures"], ["Qwen2ForCausalLM"])
            self.assertEqual(item["bits"], [4])
            self.assertEqual(item["group_sizes"], [128])
            self.assertIsNone(item["packing_layouts"])
            self.assertIsNone(item["scale_dtypes"])
            self.assertIsNone(item["compute_dtypes"])
            self.assertEqual(item["parameters"]["tensor_parallel_sizes"], [1])

        for source in raw["sources"]:
            uri = source["uri"]
            self.assertTrue(uri.startswith("../../cases/observed/"))
            source_path = (path.parent / uri).resolve()
            self.assertTrue(source_path.is_file())
            self.assertEqual(source["digest"]["algorithm"], "sha256")
            self.assertEqual(source["digest"]["value"], sha256_file(source_path))


if __name__ == "__main__":
    unittest.main()
