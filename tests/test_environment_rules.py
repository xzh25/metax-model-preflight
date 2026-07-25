from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from typing import Any

from metax_model_preflight.checks import environment_findings
from metax_model_preflight.errors import CapabilityError
from metax_model_preflight.metax.capabilities import load_capabilities
from metax_model_preflight.models import Status

from .helpers import capability, write_json

CONDITION_LANGUAGE = {
    "name": "software_versions",
    "version": "1",
}
ROOT = Path(__file__).resolve().parents[1]
OBSERVED_CAPABILITY = (
    ROOT / "data" / "capabilities" / "c500-observed-20260725.json"
)


class EnvironmentRuleTests(unittest.TestCase):
    @staticmethod
    def _environment() -> dict[str, Any]:
        return {
            "system": {"python": "3.10.10"},
            "software": {
                "huggingface_hub": "0.36.2",
                "mcoplib": "0.4.2+maca3.5.3.20.torch2.8",
                "safetensors": "0.7.0",
                "torch": "2.8.0+metax3.5.3.9",
                "transformers": "4.57.6",
                "vllm": "0.17.0",
                "vllm_metax": "0.17.0+gd10261.d20260409.maca3.5.3.20.torch2.8",
            },
            "maca": {
                "version": "3.5.3.19",
                "source": "/opt/maca/Version.txt",
            },
            "hardware": {
                "probe_executed": True,
                "gpu_models": ["MetaX C500"],
                "gpu_memory_total_mib": [65536],
                "driver_version": "3.8.30",
                "maca_version": "3.5.3.20",
            },
        }

    @staticmethod
    def _component(name: str, version: str) -> dict[str, Any]:
        return {
            "name": name,
            "version_spec": f"=={version}",
            "state": "supported",
            "source_ids": [],
        }

    def _finding(
        self,
        value: dict[str, Any],
        *,
        environment: dict[str, Any] | None = None,
    ):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "capability.json"
            write_json(manifest, value)
            profile = load_capabilities(manifest)
            return next(
                item
                for item in environment_findings(
                    environment or self._environment(),
                    profile,
                )
                if item.rule_id == "MXPF-ENV-001"
            )

    def _manifest_with_positive_matrix(self) -> dict[str, Any]:
        value = capability()
        value["constraints"]["software_components"] = [
            self._component("torch", "2.8.0+metax3.5.3.9"),
        ]
        return value

    def test_collector_sections_supply_every_observed_component_version(self) -> None:
        value = capability()
        expected = {
            "driver": "3.8.30",
            "huggingface_hub": "0.36.2",
            "maca": "3.5.3.20",
            "mcoplib": "0.4.2+maca3.5.3.20.torch2.8",
            "python": "3.10.10",
            "safetensors": "0.7.0",
            "torch": "2.8.0+metax3.5.3.9",
            "transformers": "4.57.6",
            "vllm": "0.17.0",
            "vllm_metax": (
                "0.17.0+gd10261.d20260409.maca3.5.3.20.torch2.8"
            ),
        }
        value["constraints"]["software_components"] = [
            self._component(name, version) for name, version in expected.items()
        ]

        finding = self._finding(value)

        self.assertEqual(finding.status, Status.PASS)
        self.assertEqual(finding.evidence["versions"], expected)
        self.assertFalse(finding.evidence["component_mismatches"])

    def test_official_collector_mismatch_keeps_environment_unknown(self) -> None:
        environment = self._environment()
        environment["official_collector"] = {
            "status": "COMPLETED",
            "executed": True,
            "stdout_sha256": "b" * 64,
            "verification": {
                "software.vllm": {
                    "state": "MISMATCH",
                    "local": "0.17.0",
                    "official": "0.18.0",
                }
            },
        }

        finding = self._finding(
            self._manifest_with_positive_matrix(),
            environment=environment,
        )

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertIn("sources disagree", finding.summary)
        self.assertEqual(
            finding.evidence["collector_mismatches"][0]["field"],
            "software.vllm",
        )

    def test_repository_observed_matrix_reads_nested_collector_versions(self) -> None:
        finding = next(
            item
            for item in environment_findings(
                self._environment(),
                load_capabilities(OBSERVED_CAPABILITY),
            )
            if item.rule_id == "MXPF-ENV-001"
        )

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertFalse(finding.evidence["component_mismatches"])
        self.assertEqual(
            {item["name"] for item in finding.evidence["component_matches"]},
            {
                "driver",
                "huggingface_hub",
                "maca",
                "mcoplib",
                "python",
                "safetensors",
                "torch",
                "transformers",
                "vllm",
                "vllm_metax",
            },
        )

    def test_schema_valid_known_bad_condition_is_fail(self) -> None:
        value = self._manifest_with_positive_matrix()
        value["constraints"]["known_incompatibilities"] = [
            {
                "incompatibility_id": "bad-runtime-pair",
                "description": "Synthetic exact bad runtime combination.",
                "condition": {
                    "versions": {
                        "driver": "==3.8.30",
                        "torch": "==2.8.0+metax3.5.3.9",
                    }
                },
                "remediation": "Use another reviewed runtime combination.",
                "source_ids": [],
            }
        ]
        value["extensions"][
            "metax_model_preflight.known_incompatibility_condition_language"
        ] = CONDITION_LANGUAGE

        finding = self._finding(value)

        self.assertEqual(finding.status, Status.FAIL)
        self.assertEqual(
            finding.evidence["incompatible_hits"][0]["incompatibility_id"],
            "bad-runtime-pair",
        )

    def test_schema_valid_known_good_condition_allows_positive_matrix_pass(
        self,
    ) -> None:
        value = self._manifest_with_positive_matrix()
        value["constraints"]["known_incompatibilities"] = [
            {
                "incompatibility_id": "different-driver-only",
                "description": "Only another driver is known bad.",
                "condition": {
                    "versions": {
                        "driver": "==0.0.1",
                        "missing_after_mismatch": "==1.0",
                    }
                },
                "remediation": None,
                "source_ids": [],
            }
        ]
        value["extensions"][
            "metax_model_preflight.known_incompatibility_condition_language"
        ] = CONDITION_LANGUAGE

        finding = self._finding(value)

        self.assertEqual(finding.status, Status.PASS)
        self.assertFalse(finding.evidence["incompatible_hits"])
        self.assertFalse(finding.evidence["unresolved_incompatibilities"])

    def test_schema_valid_unknown_condition_language_is_unknown(self) -> None:
        value = self._manifest_with_positive_matrix()
        value["constraints"]["known_incompatibilities"] = [
            {
                "incompatibility_id": "future-condition-language",
                "description": "A condition this preflight release cannot parse.",
                "condition": {
                    "versions": {"torch": "==2.8.0+metax3.5.3.9"}
                },
                "remediation": None,
                "source_ids": [],
            }
        ]
        value["extensions"][
            "metax_model_preflight.known_incompatibility_condition_language"
        ] = {
            "name": "software_versions",
            "version": "2",
        }

        finding = self._finding(value)

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertEqual(
            finding.evidence["unresolved_incompatibilities"][0][
                "incompatibility_id"
            ],
            "future-condition-language",
        )
        self.assertFalse(
            finding.evidence["incompatibility_condition_language_supported"]
        )

    def test_legacy_top_level_versions_is_rejected_by_capability_schema(self) -> None:
        value = self._manifest_with_positive_matrix()
        incompatibility = {
            "incompatibility_id": "legacy-top-level-versions",
            "description": "Legacy invalid shape.",
            "condition": {},
            "remediation": None,
            "source_ids": [],
        }
        incompatibility["versions"] = {"torch": "==2.8.0"}
        value["constraints"]["known_incompatibilities"] = [incompatibility]

        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "capability.json"
            write_json(manifest, copy.deepcopy(value))
            with self.assertRaisesRegex(
                CapabilityError,
                "violates capability.schema.json",
            ):
                load_capabilities(manifest)


if __name__ == "__main__":
    unittest.main()
