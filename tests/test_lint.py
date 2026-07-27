from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib import metadata
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator

from examples.create_synthetic_fixture import create_fixture
from metax_model_preflight.checks.tp_contracts import load_static_ruleset
from metax_model_preflight.cli import main


class StaticLintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        schema_path = (
            Path(__file__).resolve().parents[1]
            / "schemas"
            / "lint-report.schema.json"
        )
        cls.schema = json.loads(schema_path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(cls.schema)
        cls.validator = Draft202012Validator(cls.schema)

    @classmethod
    def _run_json(
        cls,
        model: Path,
        *arguments: str,
    ) -> tuple[int, dict[str, object]]:
        stdout = StringIO()
        with redirect_stdout(stdout):
            exit_code = main(
                [
                    "lint",
                    str(model),
                    *arguments,
                    "--format",
                    "json",
                ]
            )
        report = json.loads(stdout.getvalue())
        cls.validator.validate(report)
        return exit_code, report

    def test_lint_schema_is_draft_2020_12_with_canonical_identity(self) -> None:
        self.assertEqual(
            self.schema["$schema"],
            "https://json-schema.org/draft/2020-12/schema",
        )
        self.assertEqual(
            self.schema["$id"],
            "urn:metax:model-preflight:schema:lint-report:1.0.0",
        )

    @patch(
        "metax_model_preflight.linting.metadata.version",
        side_effect=metadata.PackageNotFoundError,
    )
    def test_schema_validates_pass_fail_and_unknown_reports(self, _version) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            clean = create_fixture(
                base / "clean",
                profile="clean",
                family="gptq",
            )
            incompatible = create_fixture(
                base / "incompatible",
                profile="tp2-incompatible",
                family="awq",
            )
            pass_code, pass_report = self._run_json(
                clean,
                "--tensor-parallel-size",
                "1",
                "--target-vllm-version",
                "0.20.0",
            )
            unknown_code, unknown_report = self._run_json(
                clean,
                "--tensor-parallel-size",
                "2",
            )
            fail_code, fail_report = self._run_json(
                incompatible,
                "--tensor-parallel-size",
                "2",
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(
            [
                (pass_code, pass_report["status"]),
                (fail_code, fail_report["status"]),
                (unknown_code, unknown_report["status"]),
            ],
            [
                (0, "PASS"),
                (1, "FAIL"),
                (3, "UNKNOWN"),
            ],
        )
        self.assertEqual(
            pass_report["$schema"],
            "urn:metax:model-preflight:schema:lint-report:1.0.0",
        )
        invalid_status = {**pass_report, "status": "SKIP"}
        self.assertFalse(self.validator.is_valid(invalid_status))

    def test_packaged_ruleset_has_explicit_route_b_lifecycle_and_digest(self) -> None:
        ruleset = load_static_ruleset()

        self.assertEqual(ruleset.ruleset_id, "metax-route-b-static")
        self.assertEqual(
            set(ruleset.stable_rule_ids),
            {
                "MXPF-WEIGHT-001",
                "MXPF-WEIGHT-002",
                "MXPF-WEIGHT-003",
            },
        )
        self.assertEqual(len(ruleset.sha256), 64)
        contract = ruleset.contracts[0]
        self.assertEqual(
            contract["target_vllm_versions"],
            ["0.17.0", "0.18.0", "0.19.0", "0.20.0"],
        )
        self.assertEqual(set(contract["families"]), {"gptq", "awq"})
        self.assertEqual(
            [item["contract_id"] for item in ruleset.layout_contracts],
            ["qwen2-dense-projection-layout-v1"],
        )

    def test_ruleset_pins_metax_adapter_inheritance_chain(self) -> None:
        ruleset = load_static_ruleset()
        contract = ruleset.contracts[0]
        layout = ruleset.layout_contracts[0]
        sources = {
            source["source_id"]: source for source in ruleset.sources
        }
        metax_revisions = {
            "0.17.0": "14d1f8889bf08c3a368f572d885d04f95ea88dfb",
            "0.18.0": "d439f38762777498e6293c9ee32a07287d959ae9",
            "0.19.0": "cfbfef3d80518a14995b4a9cf46fae2565b01ff7",
            "0.20.0": "600f6b6dd5906c2253da2626e75efad410b9f3f6",
        }
        upstream_revisions = {
            "0.17.0": "b31e9326a7d9394aab8c767f8ebe225c65594b60",
            "0.18.0": "bcf2be96120005e9aea171927f85055a6a5c0cf6",
            "0.19.0": "2a69949bdadf0e8942b7a1619b229cb475beef20",
            "0.20.0": "88d34c6409e9fb3c7b8ca0c04756f061d2099eb1",
        }
        source_digests = {
            "0.17.0": {
                "base-config": (
                    "658fe59c20c5df76e86aa17dbb70cf5770fdf8a589dfb311"
                    "afc6a6282f5a551a"
                ),
                "weight-utils": (
                    "a6f583476549b718d5b0e900a128c26796dd9af30796255c"
                    "b4dd187d43f82e52"
                ),
                "model-config": (
                    "a2c15bbd49ae237ab340536223f6a59b29c9efb449878084"
                    "eca3f59c36e600e0"
                ),
                "linear": (
                    "a70b22d97ebbd0a9340295307996f03a1a2038be1a86be90"
                    "2a3959e46e75c5a4"
                ),
            },
            "0.18.0": {
                "base-config": (
                    "658fe59c20c5df76e86aa17dbb70cf5770fdf8a589dfb311"
                    "afc6a6282f5a551a"
                ),
                "weight-utils": (
                    "e7c4934a6fea0f6a3a5116d88221f24904bc34106890ac6e"
                    "524051886239f46d"
                ),
                "model-config": (
                    "7cd5f1fa1bbeb81b42b9a7263f242b612970311e4d755bd3"
                    "1ced0ad34c97efe0"
                ),
                "linear": (
                    "b8be54d8f4849818da7b1ca97315854f5e60fcb3b5c6837"
                    "cd13501589e47f6c1"
                ),
            },
            "0.19.0": {
                "base-config": (
                    "658fe59c20c5df76e86aa17dbb70cf5770fdf8a589dfb311"
                    "afc6a6282f5a551a"
                ),
                "weight-utils": (
                    "92c0b8ac8c6ae309af383fa6b2896a6d825ed8cd7995b678"
                    "8741c25d6b83134e"
                ),
                "model-config": (
                    "d712dc1e9856cfc839832745254957e3c135c8693310abd54"
                    "670fde97a01de81"
                ),
                "linear": (
                    "db35d8070e734f2a5d4f705213bcc30a44cab2642c4d29ce"
                    "fd83a14339bef346"
                ),
            },
            "0.20.0": {
                "base-config": (
                    "161ed86b388bf0046aa48d81965ae9f030fff41c3272cc25f"
                    "b3b77dc1e55e5ca"
                ),
                "weight-utils": (
                    "eac985cbab1b3ddfcfa170c236b82ee0a78e3d70291e633c"
                    "243a848f93a5d6e1"
                ),
                "model-config": (
                    "bae5239e76832af767eac3d250fcf8da7986fef0605a4eeba"
                    "ee7bc6a125a3cc6"
                ),
                "linear": (
                    "4bc3c8cc2696c05ca6e3ac01be72c77a78c493281af616de"
                    "21a97d51b015e6ed"
                ),
            },
        }
        self.assertEqual(
            {
                branch["version"]: branch["revision"]
                for branch in contract["metax_release_branches"]
            },
            metax_revisions,
        )

        layout_source_ids = set(layout["source_ids"])
        tp_source_ids = set(contract["source_ids"])
        for version, metax_revision in metax_revisions.items():
            for family, expected_digest in {
                "gptq": (
                    "855e95ea94ef4d4d8f4be7893f422d66606642b97dcc6f47"
                    "c9dcfeb882d4fb5b"
                ),
                "awq": (
                    "1e15cb94ca4279781f9771e3cf341f4ec149593a4185482bc"
                    "3349a41e2689c99"
                ),
            }.items():
                source_id = f"vllm-metax-{version}-{family}-adapter"
                source = sources[source_id]
                self.assertEqual(source["revision"], metax_revision)
                self.assertEqual(source["sha256"], expected_digest)
                self.assertIn(f"/blob/{metax_revision}/", source["uri"])
                self.assertIn("without defining", source["assertion"])
                self.assertIn(source_id, layout_source_ids)
                self.assertIn(source_id, tp_source_ids)

            for source_kind, expected_digest in source_digests[
                version
            ].items():
                source_id = f"vllm-{version}-{source_kind}"
                source = sources[source_id]
                self.assertEqual(
                    source["revision"],
                    upstream_revisions[version],
                )
                self.assertEqual(source["sha256"], expected_digest)
                if source_kind in {
                    "base-config",
                    "weight-utils",
                    "model-config",
                }:
                    self.assertIn(source_id, layout_source_ids)
                if source_kind in {"linear", "model-config"}:
                    self.assertIn(source_id, tp_source_ids)

    @patch(
        "metax_model_preflight.linting.metadata.version",
        side_effect=metadata.PackageNotFoundError,
    )
    def test_minimal_fixture_with_unproven_layer_coverage_is_unknown(
        self,
        _version,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(Path(directory) / "minimal")
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "1",
            )

        self.assertEqual(exit_code, 3)
        self.assertEqual(report["status"], "UNKNOWN")
        for rule_id in ("MXPF-WEIGHT-001", "MXPF-WEIGHT-002"):
            finding = next(
                item
                for item in report["findings"]
                if item["rule_id"] == rule_id
            )
            self.assertEqual(finding["status"], "UNKNOWN")

    @patch(
        "metax_model_preflight.linting.metadata.version",
        side_effect=metadata.PackageNotFoundError,
    )
    def test_missing_configured_layer_is_unknown_not_pass(self, _version) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "incomplete",
                profile="clean",
                family="gptq",
            )
            config_path = model / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["num_hidden_layers"] = 2
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "1",
            )

        self.assertEqual(exit_code, 3)
        self.assertEqual(report["status"], "UNKNOWN")
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-001"
        )
        self.assertEqual(finding["status"], "UNKNOWN")
        self.assertIn(
            "model.layers.1.self_attn.k_proj",
            finding["evidence"]["layout_coverage"]["missing_tensor_groups"],
        )

    @patch(
        "metax_model_preflight.linting.metadata.version",
        side_effect=metadata.PackageNotFoundError,
    )
    def test_unbounded_layer_count_is_rejected_as_unknown(self, _version) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "unbounded-layers",
                profile="clean",
                family="gptq",
            )
            config_path = model / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["num_hidden_layers"] = 1_000_000_000
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "1",
            )

        self.assertEqual(exit_code, 3)
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-001"
        )
        self.assertEqual(finding["status"], "UNKNOWN")
        self.assertIn(
            "safety limit",
            finding["evidence"]["layout_coverage"]["reason"],
        )

    @patch(
        "metax_model_preflight.linting.metadata.version",
        side_effect=metadata.PackageNotFoundError,
    )
    def test_missing_projection_dimensions_are_unknown_for_tp1(
        self,
        _version,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "missing-dimensions",
                profile="clean",
                family="awq",
            )
            config_path = model / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config.pop("intermediate_size")
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "1",
            )

        self.assertEqual(exit_code, 3)
        self.assertEqual(report["status"], "UNKNOWN")
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-002"
        )
        self.assertEqual(finding["status"], "UNKNOWN")
        self.assertTrue(finding["evidence"]["unsupported_sample"])

    def test_unreviewed_explicit_packing_layout_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "marlin",
                profile="clean",
                family="gptq",
            )
            config_path = model / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["quantization_config"]["checkpoint_format"] = "marlin"
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "1",
            )

        self.assertEqual(exit_code, 3)
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-002"
        )
        self.assertEqual(finding["status"], "UNKNOWN")
        self.assertIn("reviewed format contract", finding["summary"])

    def test_awq_version_is_not_part_of_the_vllm_static_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "awq-no-version",
                profile="clean",
                family="awq",
            )
            config_path = model / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["quantization_config"].pop("version")
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "1",
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 0)
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-003"
        )
        self.assertEqual(finding["status"], "PASS")
        quantization = next(
            item
            for item in finding["evidence"]["subchecks"]
            if item["name"] == "quantization_fields"
        )
        self.assertNotIn(
            "version",
            quantization["evidence"]["observed_config"],
        )

    def test_missing_gptq_desc_act_is_deterministic_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "gptq-no-desc-act",
                profile="clean",
                family="gptq",
            )
            config_path = model / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["quantization_config"].pop("desc_act")
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            exit_code, report = self._run_json(
                model,
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 1)
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-003"
        )
        self.assertEqual(finding["status"], "FAIL")
        quantization = next(
            item
            for item in finding["evidence"]["subchecks"]
            if item["name"] == "quantization_fields"
        )
        self.assertEqual(
            quantization["evidence"]["missing_config_fields"],
            ["desc_act"],
        )

    def test_missing_awq_zero_point_is_deterministic_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "awq-no-zero-point",
                profile="clean",
                family="awq",
            )
            config_path = model / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["quantization_config"].pop("zero_point")
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            exit_code, report = self._run_json(
                model,
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 1)
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-003"
        )
        self.assertEqual(finding["status"], "FAIL")

    def test_awq_non_four_bit_layout_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "awq-eight-bit",
                profile="clean",
                family="awq",
                bits=8,
            )
            exit_code, report = self._run_json(
                model,
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 3)
        self.assertEqual(report["status"], "UNKNOWN")
        consistency = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-003"
        )
        quantization = next(
            item
            for item in consistency["evidence"]["subchecks"]
            if item["name"] == "quantization_fields"
        )
        self.assertEqual(quantization["status"], "UNKNOWN")
        self.assertEqual(quantization["evidence"]["allowed_bits"], [4])

    def test_non_i32_packed_dtype_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "gptq-i16",
                profile="clean",
                family="gptq",
                packed_dtype="I16",
            )
            exit_code, report = self._run_json(
                model,
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 3)
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-002"
        )
        self.assertEqual(finding["status"], "UNKNOWN")
        self.assertIn(
            "I32",
            finding["evidence"]["unsupported_sample"][0]["reason"],
        )

    def test_unreviewed_tensor_suffix_aliases_are_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "aliases",
                profile="clean",
                family="gptq",
                canonical_suffixes=False,
            )
            exit_code, report = self._run_json(
                model,
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 3)
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-001"
        )
        self.assertEqual(finding["status"], "UNKNOWN")
        self.assertIn("outside the reviewed", finding["summary"])

    def test_full_input_group_remainder_fails_at_tp1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "group-incompatible",
                profile="group-incompatible",
                family="gptq",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "1",
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 1)
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-002"
        )
        self.assertEqual(finding["status"], "FAIL")
        self.assertIn(
            "not divisible",
            finding["evidence"]["contradiction_sample"][0]["reason"],
        )

    def test_clean_tp4_checks_row_column_and_kv_replication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "clean",
                profile="clean",
                family="gptq",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "4",
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 0)
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-002"
        )
        partition = finding["evidence"]["target_tp_partition"]
        self.assertEqual(partition["status"], "PASS")
        self.assertEqual(len(partition["checked_tp_groups"]), 7)
        self.assertEqual(
            {
                item["parallelism"]
                for item in partition["checked_tp_groups"]
            },
            {"row", "column"},
        )

    def test_tp3_nonintegral_partition_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "clean",
                profile="clean",
                family="awq",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "3",
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 1)
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-002"
        )
        partition = finding["evidence"]["target_tp_partition"]
        self.assertEqual(partition["status"], "FAIL")
        self.assertTrue(partition["violations"])

    @patch(
        "metax_model_preflight.linting.metadata.version",
        side_effect=metadata.PackageNotFoundError,
    )
    def test_tp1_without_target_version_is_unknown(self, _version) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "clean",
                profile="clean",
                family="gptq",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "1",
            )

        self.assertEqual(exit_code, 3)
        self.assertEqual(report["status"], "UNKNOWN")
        target = report["target_vllm"]
        self.assertEqual(target["source"], "unavailable")
        self.assertTrue(target["required_for_selected_checks"])
        self.assertNotIn("environment", report)
        self.assertEqual(report["scope"]["metax_environment"], "NOT_COLLECTED")
        self.assertEqual(report["scope"]["runtime"], "NOT_RUN")
        self.assertEqual(
            report["scope"]["non_quantized_weight_completeness"],
            "NOT_CHECKED",
        )

    def test_tp1_clean_lint_passes_with_reviewed_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "clean",
                profile="clean",
                family="gptq",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "1",
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(report["status"], "PASS")

    @patch(
        "metax_model_preflight.linting.metadata.version",
        side_effect=metadata.PackageNotFoundError,
    )
    def test_tp2_without_target_version_is_unknown(self, _version) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "clean",
                profile="clean",
                family="gptq",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "2",
            )

        self.assertEqual(exit_code, 3)
        self.assertEqual(report["status"], "UNKNOWN")
        self.assertTrue(report["target_vllm"]["required_for_selected_checks"])
        target_finding = next(
            finding
            for finding in report["findings"]
            if finding["rule_id"] == "MXPF-TARGET-VLLM"
        )
        self.assertEqual(target_finding["status"], "UNKNOWN")

    def test_clean_tp2_fixture_passes_with_explicit_reviewed_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "clean",
                profile="clean",
                family="gptq",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "2",
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["target_vllm"]["source"], "cli")
        self.assertEqual(report["target_vllm"]["normalized_version"], "0.20.0")
        self.assertEqual(report["ruleset"]["version"], "1.0.0")
        self.assertEqual(len(report["ruleset"]["sha256"]), 64)
        rule_ids = [item["rule_id"] for item in report["findings"]]
        self.assertEqual(len(rule_ids), len(set(rule_ids)))

    def test_gptq_and_awq_tp2_incompatibility_is_stable_across_releases(self) -> None:
        for family in ("gptq", "awq"):
            for target in ("0.17.0", "0.18.0", "0.19.0", "0.20.0"):
                with (
                    self.subTest(family=family, target=target),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    model = create_fixture(
                        Path(directory) / "incompatible",
                        profile="tp2-incompatible",
                        family=family,
                    )
                    exit_code, report = self._run_json(
                        model,
                        "--tensor-parallel-size",
                        "2",
                        "--target-vllm-version",
                        target,
                    )

                    self.assertEqual(exit_code, 1)
                    self.assertEqual(report["status"], "FAIL")
                    shape_finding = next(
                        finding
                        for finding in report["findings"]
                        if finding["rule_id"] == "MXPF-WEIGHT-002"
                    )
                    partition = shape_finding["evidence"]["target_tp_partition"]
                    self.assertEqual(partition["status"], "FAIL")
                    self.assertEqual(
                        partition["contract_id"],
                        "qwen2-linear-input-partition-v1",
                    )
                    self.assertEqual(
                        partition["normalized_target_vllm_version"],
                        target,
                    )
                    self.assertTrue(partition["contract_sources"])

    def test_unreviewed_target_version_remains_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "incompatible",
                profile="tp2-incompatible",
                family="awq",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "2",
                "--target-vllm-version",
                "0.21.0",
            )

        self.assertEqual(exit_code, 3)
        self.assertEqual(report["status"], "UNKNOWN")
        shape_finding = next(
            finding
            for finding in report["findings"]
            if finding["rule_id"] == "MXPF-WEIGHT-002"
        )
        self.assertEqual(shape_finding["status"], "UNKNOWN")

    def test_unreviewed_target_version_is_unknown_for_tp1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "clean",
                profile="clean",
                family="gptq",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "1",
                "--target-vllm-version",
                "0.21.0",
            )

        self.assertEqual(exit_code, 3)
        target_finding = next(
            finding
            for finding in report["findings"]
            if finding["rule_id"] == "MXPF-TARGET-VLLM"
        )
        self.assertEqual(target_finding["status"], "UNKNOWN")
        self.assertIn("outside the reviewed", target_finding["summary"])

    def test_explicit_malformed_version_is_unknown_even_for_tp1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "clean",
                profile="clean",
                family="gptq",
            )
            exit_code, report = self._run_json(
                model,
                "--target-vllm-version",
                "latest",
            )

        self.assertEqual(exit_code, 3)
        target_finding = next(
            finding
            for finding in report["findings"]
            if finding["rule_id"] == "MXPF-TARGET-VLLM"
        )
        self.assertEqual(target_finding["status"], "UNKNOWN")

    def test_usage_error_keeps_argparse_exit_code_two(self) -> None:
        stderr = StringIO()
        with (
            self.assertRaises(SystemExit) as raised,
            patch("sys.stderr", stderr),
        ):
            main(["lint", "model", "--tensor-parallel-size", "0"])

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("must be at least 1", stderr.getvalue())

    def test_resolution_failure_still_emits_each_stable_rule_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing-model"
            exit_code, report = self._run_json(
                missing,
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 3)
        for rule_id in (
            "MXPF-WEIGHT-001",
            "MXPF-WEIGHT-002",
            "MXPF-WEIGHT-003",
        ):
            self.assertEqual(
                sum(
                    item["rule_id"] == rule_id
                    for item in report["findings"]
                ),
                1,
            )

    def test_nonstandard_safetensors_index_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "nonstandard-index",
                profile="clean",
                family="gptq",
            )
            (model / "custom.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.layers.0.self_attn.q_proj.qweight": (
                                "model.safetensors"
                            )
                        }
                    }
                ),
                encoding="utf-8",
            )
            exit_code, report = self._run_json(
                model,
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 3)
        finding = next(
            item
            for item in report["findings"]
            if item["rule_id"] == "MXPF-WEIGHT-003"
        )
        self.assertEqual(finding["status"], "UNKNOWN")
        self.assertIn("UnsupportedIndexLayoutError", finding["details"])

    @patch(
        "metax_model_preflight.linting.metadata.version",
        return_value="0.20.0+metax.build",
    )
    def test_installed_distribution_metadata_is_observable_target(self, _version) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "clean",
                profile="clean",
                family="awq",
            )
            exit_code, report = self._run_json(
                model,
                "--tensor-parallel-size",
                "2",
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(
            report["target_vllm"]["source"],
            "installed-package-metadata",
        )
        self.assertEqual(report["target_vllm"]["normalized_version"], "0.20.0")

    @patch(
        "metax_model_preflight.linting.inspect_model",
        side_effect=PermissionError("fixture is not readable"),
    )
    def test_permission_error_is_unknown_not_fail(self, _inspect) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            exit_code, report = self._run_json(
                model,
                "--target-vllm-version",
                "0.20.0",
            )

        self.assertEqual(exit_code, 3)
        self.assertEqual(report["status"], "UNKNOWN")
        finding = next(
            finding
            for finding in report["findings"]
            if finding["rule_id"] == "MXPF-WEIGHT-003"
        )
        self.assertEqual(finding["status"], "UNKNOWN")
        self.assertIn("PermissionError", finding["details"])

    def test_text_output_is_derived_from_lint_json_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = create_fixture(
                Path(directory) / "clean",
                profile="clean",
                family="gptq",
            )
            stdout = StringIO()
            with redirect_stdout(stdout):
                exit_code = main(
                    [
                        "lint",
                        str(model),
                        "--target-vllm-version",
                        "0.20.0",
                        "--format",
                        "text",
                    ]
                )

        self.assertEqual(exit_code, 0)
        self.assertIn("Status: PASS", stdout.getvalue())
        self.assertIn("PASS is not a deployment certification", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
