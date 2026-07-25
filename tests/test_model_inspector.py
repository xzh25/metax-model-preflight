from __future__ import annotations

import tempfile
import unittest
from builtins import __import__ as builtin_import
from pathlib import Path
from unittest.mock import patch

from metax_model_preflight.checks import model_findings
from metax_model_preflight.model.inspector import inspect_model
from metax_model_preflight.model.resolver import ResolvedModel, resolve_model
from metax_model_preflight.models import Status

from .helpers import make_quant_model, write_json


class ModelInspectorTests(unittest.TestCase):
    def test_production_reader_scans_headers_without_importing_torch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_quant_model(root)

            def guarded_import(
                name: str,
                globals: object = None,
                locals: object = None,
                fromlist: object = (),
                level: int = 0,
            ) -> object:
                if name == "torch" or name.startswith("torch."):
                    raise AssertionError("CPU metadata scan imported torch")
                return builtin_import(name, globals, locals, fromlist, level)

            with patch("builtins.__import__", side_effect=guarded_import):
                inspection = inspect_model(resolve_model(str(root)))

            self.assertFalse(inspection.scan_errors)
            self.assertEqual(inspection.tensor_summary["tensor_count"], 3)

    def test_local_resolver_and_gptq_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root)
            resolved = resolve_model(str(root))
            inspection = inspect_model(resolved, tensor_reader=reader)

            self.assertEqual(resolved.source_kind, "local")
            self.assertEqual(inspection.architecture, "Qwen2ForCausalLM")
            self.assertEqual(inspection.quantization["family"], "gptq")
            self.assertEqual(inspection.tensor_summary["tensor_count"], 3)
            self.assertTrue(inspection.fingerprints["weight_structure"])
            findings = model_findings(inspection)
            self.assertFalse(any(item.status is Status.FAIL for item in findings))

    def test_missing_index_shard_is_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(
                root / "config.json",
                {
                    "architectures": ["Qwen2ForCausalLM"],
                    "quantization_config": {
                        "quant_method": "gptq",
                        "bits": 4,
                        "group_size": 128,
                    },
                },
            )
            write_json(
                root / "model.safetensors.index.json",
                {"weight_map": {"x.qweight": "missing.safetensors"}},
            )
            resolved = ResolvedModel(str(root), root, "local")
            inspection = inspect_model(resolved)
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-003"
                and "missing shards" in item.summary
            )
            self.assertEqual(finding.status, Status.FAIL)
            self.assertEqual(inspection.missing_shards, ["missing.safetensors"])

    def test_declared_awq_without_qzeros_fails_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root, method="awq")
            reader.records["model.safetensors"] = [
                record
                for record in reader.records["model.safetensors"]
                if not record["name"].endswith(".qzeros")
            ]
            inspection = inspect_model(resolve_model(str(root)), tensor_reader=reader)
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-001"
            )
            self.assertEqual(finding.status, Status.FAIL)

    def test_gptq_shape_mismatch_is_a_deterministic_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root)
            scales = next(
                record
                for record in reader.records["model.safetensors"]
                if record["name"].endswith(".scales")
            )
            scales["shape"] = [8, 8]

            inspection = inspect_model(resolve_model(str(root)), tensor_reader=reader)
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-002"
            )

            self.assertEqual(finding.status, Status.FAIL)
            self.assertIn("contradict", finding.summary)

    def test_awq_shape_mismatch_cannot_pass_rank_only_check(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root, method="awq")
            qzeros = next(
                record
                for record in reader.records["model.safetensors"]
                if record["name"].endswith(".qzeros")
            )
            qzeros["shape"] = [2, 8]

            inspection = inspect_model(resolve_model(str(root)), tensor_reader=reader)
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-002"
            )

            self.assertEqual(finding.status, Status.FAIL)

    def test_fused_rank_three_layout_remains_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root)
            for record in reader.records["model.safetensors"]:
                record["shape"] = [2, *record["shape"]]

            inspection = inspect_model(resolve_model(str(root)), tensor_reader=reader)
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-002"
            )

            self.assertEqual(finding.status, Status.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
