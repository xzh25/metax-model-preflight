from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from metax_model_preflight.checks import capability_findings, environment_findings
from metax_model_preflight.errors import CapabilityError
from metax_model_preflight.metax.capabilities import load_capabilities
from metax_model_preflight.model.inspector import inspect_model
from metax_model_preflight.model.resolver import resolve_model
from metax_model_preflight.models import Status

from .helpers import capability, make_quant_model, write_json


class CapabilityTrustTests(unittest.TestCase):
    def _load(self, root: Path, value: dict[str, Any]):
        manifest = root / "capability.json"
        write_json(manifest, value)
        return load_capabilities(manifest)

    def _inspection(self, root: Path):
        reader = make_quant_model(root)
        return inspect_model(resolve_model(str(root)), tensor_reader=reader)

    @staticmethod
    def _kernel_declaration() -> dict[str, Any]:
        return {
            "name": "gptq.qwen2.gemm",
            "state": "supported",
            "parameters": {
                "required_for": {
                    "quantization_algorithms": ["gptq"],
                    "model_architectures": ["Qwen2ForCausalLM"],
                    "bits": [4],
                }
            },
            "source_ids": ["test-source"],
        }

    @staticmethod
    def _inventory(
        *,
        producer: bool = True,
        required_features: list[str] | None = None,
        state: str = "available",
    ) -> dict[str, Any]:
        value: dict[str, Any] = {
            "probe_executed": True,
            "complete": True,
            "required_features": (
                required_features
                if required_features is not None
                else ["gptq.qwen2.gemm"]
            ),
            "features": [{"name": "gptq.qwen2.gemm", "state": state}],
        }
        if producer:
            value["producer"] = {"name": "synthetic-mcoplib", "version": "1.0"}
        return value

    def _kernel_finding(
        self,
        inventory: Any,
        *,
        mutate_manifest: Any = None,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inspection = self._inspection(root)
            value = capability()
            value["constraints"]["kernel_features"] = [
                self._kernel_declaration()
            ]
            if mutate_manifest is not None:
                mutate_manifest(value)
            profile = self._load(root, value)
            environment = {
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
                "kernel_inventory": inventory,
            }
            return next(
                item
                for item in environment_findings(
                    environment,
                    profile,
                    inspection,
                )
                if item.rule_id == "MXPF-KERNEL-001"
            )

    def test_verified_with_auditable_source_and_no_signature_is_authoritative(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = self._load(Path(directory), capability())

        self.assertTrue(profile.is_authoritative)
        self.assertFalse(profile.authority_assessment["signature_present"])
        self.assertEqual(
            profile.authority_assessment["auditable_source_ids"],
            ["test-source"],
        )

    def test_self_declared_verified_without_auditable_source_is_not_authoritative(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            value = capability()
            value["sources"] = []
            profile = self._load(Path(directory), value)

        self.assertFalse(profile.is_authoritative)
        self.assertIn(
            "no auditable source",
            " ".join(profile.authority_assessment["reasons"]),
        )

    def test_internal_note_cannot_elevate_verified_authority(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            value = capability()
            value["sources"][0]["kind"] = "internal_note"
            profile = self._load(Path(directory), value)

        self.assertFalse(profile.is_authoritative)

    def test_official_requires_a_vendor_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            value = capability(authority="official")
            profile = self._load(Path(directory), value)
            self.assertFalse(profile.is_authoritative)

            value["sources"][0]["kind"] = "vendor_document"
            profile = self._load(Path(directory), value)
            self.assertTrue(profile.is_authoritative)

    def test_missing_issuer_is_rejected_by_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            value = capability()
            del value["authority_details"]["issuer"]

            with self.assertRaisesRegex(
                CapabilityError,
                "authority_details",
            ):
                self._load(Path(directory), value)

    def test_expired_manifest_cannot_produce_authoritative_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inspection = self._inspection(root)
            value = capability()
            value["lifecycle"]["expires_at"] = "2000-01-01T00:00:00Z"
            profile = self._load(root, value)
            findings = {
                item.rule_id: item
                for item in capability_findings(inspection, profile)
            }

        self.assertFalse(profile.is_authoritative)
        self.assertEqual(
            profile.authority_assessment["lifecycle"]["status"],
            "expired",
        )
        self.assertEqual(
            findings["MXPF-CAPABILITY-AUTHORITY"].status,
            Status.UNKNOWN,
        )
        self.assertEqual(findings["MXPF-MODEL-001"].status, Status.UNKNOWN)

    def test_future_manifest_is_not_yet_authoritative(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            value = capability()
            value["lifecycle"]["valid_from"] = "2999-01-01T00:00:00Z"
            profile = self._load(Path(directory), value)

        self.assertFalse(profile.is_authoritative)
        self.assertEqual(
            profile.authority_assessment["lifecycle"]["status"],
            "not_yet_valid",
        )

    def test_arbitrary_nonempty_inventory_list_is_unknown(self) -> None:
        finding = self._kernel_finding(
            [{"name": "unrelated", "state": "available"}]
        )

        self.assertEqual(finding.status, Status.UNKNOWN)

    def test_inventory_without_producer_is_unknown(self) -> None:
        finding = self._kernel_finding(self._inventory(producer=False))

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertIn("producer", finding.summary)

    def test_inventory_not_aligned_to_required_features_is_unknown(self) -> None:
        finding = self._kernel_finding(
            self._inventory(required_features=["unrelated.feature"])
        )

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertIn("aligned", finding.summary)

    def test_aligned_complete_inventory_can_pass(self) -> None:
        finding = self._kernel_finding(self._inventory())

        self.assertEqual(finding.status, Status.PASS)

    def test_explicit_missing_required_feature_can_fail(self) -> None:
        finding = self._kernel_finding(self._inventory(state="missing"))

        self.assertEqual(finding.status, Status.FAIL)
        self.assertEqual(
            finding.evidence["missing_features"],
            ["gptq.qwen2.gemm"],
        )

    def test_unlinked_kernel_requirement_is_unknown(self) -> None:
        def unlink(value: dict[str, Any]) -> None:
            value["constraints"]["kernel_features"][0]["source_ids"] = []

        finding = self._kernel_finding(
            self._inventory(),
            mutate_manifest=unlink,
        )

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertIn("auditable", finding.summary)


if __name__ == "__main__":
    unittest.main()
