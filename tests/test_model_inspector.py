from __future__ import annotations

import json
import tempfile
import unittest
from builtins import __import__ as builtin_import
from pathlib import Path
from unittest.mock import patch

from metax_model_preflight.checks import model_findings
from metax_model_preflight.model.inspector import inspect_model
from metax_model_preflight.model.resolver import ResolvedModel, resolve_model
from metax_model_preflight.models import Status
from metax_model_preflight.pipeline import DoctorOptions, run_doctor

from .helpers import FakeTensorReader, make_quant_model, write_json


def make_qwen_gptq_row_parallel_model(
    root: Path,
    *,
    architecture: str = "Qwen2ForCausalLM",
) -> FakeTensorReader:
    write_json(
        root / "config.json",
        {
            "architectures": [architecture],
            "model_type": "qwen2",
            "hidden_size": 896,
            "intermediate_size": 4864,
            "num_attention_heads": 7,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "num_hidden_layers": 1,
            "quantization_config": {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "zero_point": True,
                "desc_act": False,
            },
        },
    )
    shard = root / "model.safetensors"
    shard.write_bytes(b"synthetic-header-read-by-fake-reader")
    shapes = {
        "model.layers.0.self_attn.o_proj.qweight": ("I32", [112, 896]),
        "model.layers.0.self_attn.o_proj.qzeros": ("I32", [7, 112]),
        "model.layers.0.self_attn.o_proj.scales": ("F16", [7, 896]),
        "model.layers.0.mlp.down_proj.qweight": ("I32", [608, 896]),
        "model.layers.0.mlp.down_proj.qzeros": ("I32", [38, 112]),
        "model.layers.0.mlp.down_proj.scales": ("F16", [38, 896]),
    }
    return FakeTensorReader(
        {
            shard.name: [
                {
                    "name": name,
                    "dtype": dtype,
                    "shape": shape,
                    "file": shard.name,
                }
                for name, (dtype, shape) in shapes.items()
            ]
        }
    )


class ModelInspectorTests(unittest.TestCase):
    @staticmethod
    def _weight_shape_finding(
        root: Path,
        reader: FakeTensorReader,
        *,
        tensor_parallel_size: int,
        vllm_version: str | None,
    ):
        inspection = inspect_model(
            resolve_model(str(root)),
            tensor_reader=reader,
        )
        return next(
            item
            for item in model_findings(
                inspection,
                tensor_parallel_size=tensor_parallel_size,
                vllm_version=vllm_version,
            )
            if item.rule_id == "MXPF-WEIGHT-002"
        )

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

    def test_qwen_gptq_tp2_group_partition_is_early_static_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_qwen_gptq_row_parallel_model(root)

            finding = self._weight_shape_finding(
                root,
                reader,
                tensor_parallel_size=2,
                vllm_version="0.17.0",
            )

        self.assertEqual(finding.status, Status.FAIL)
        partition = finding.evidence["target_tp_partition"]
        self.assertEqual(partition["status"], "FAIL")
        violation = next(
            item
            for item in partition["violations"]
            if item["tensor_group"].endswith("self_attn.o_proj")
        )
        self.assertEqual(violation["input_features"], 896)
        self.assertEqual(violation["input_size_per_partition"], 448)
        self.assertEqual(violation["group_size"], 128)
        self.assertEqual(violation["remainder"], 64)

    def test_qwen_gptq_tp1_does_not_trigger_partition_block(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_qwen_gptq_row_parallel_model(root)

            finding = self._weight_shape_finding(
                root,
                reader,
                tensor_parallel_size=1,
                vllm_version="0.17.0",
            )

        self.assertEqual(finding.status, Status.PASS)
        self.assertEqual(
            finding.evidence["target_tp_partition"]["status"],
            "NOT_APPLICABLE",
        )

    def test_qwen_tp2_outside_verified_vllm_version_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_qwen_gptq_row_parallel_model(root)

            finding = self._weight_shape_finding(
                root,
                reader,
                tensor_parallel_size=2,
                vllm_version="0.18.0",
            )

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertIn(
            "outside the verified",
            finding.evidence["target_tp_partition"]["reason"],
        )

    def test_qwen_tp2_incomplete_row_layout_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_qwen_gptq_row_parallel_model(root)
            reader.records["model.safetensors"] = [
                record
                for record in reader.records["model.safetensors"]
                if ".mlp.down_proj." not in record["name"]
            ]

            finding = self._weight_shape_finding(
                root,
                reader,
                tensor_parallel_size=2,
                vllm_version="0.17.0",
            )

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertTrue(
            finding.evidence["target_tp_partition"]["missing_row_groups"]
        )

    def test_qwen_like_tensor_names_with_other_architecture_are_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_qwen_gptq_row_parallel_model(
                root,
                architecture="OtherForCausalLM",
            )

            finding = self._weight_shape_finding(
                root,
                reader,
                tensor_parallel_size=2,
                vllm_version="0.17.0",
            )

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertIn(
            "explicit Qwen2",
            finding.evidence["target_tp_partition"]["reason"],
        )

    def test_qwen_tp2_missing_config_dimensions_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_qwen_gptq_row_parallel_model(root)
            config_path = root / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config.pop("head_dim")
            config.pop("num_attention_heads")
            write_json(config_path, config)

            finding = self._weight_shape_finding(
                root,
                reader,
                tensor_parallel_size=2,
                vllm_version="0.17.0",
            )

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertIn(
            "verified against config",
            finding.evidence["target_tp_partition"]["reason"],
        )

    @patch(
        "metax_model_preflight.pipeline.installed_package_versions",
        return_value={"vllm": "0.17.0"},
    )
    @patch(
        "metax_model_preflight.pipeline.model_findings",
        wraps=model_findings,
    )
    def test_pipeline_passes_target_tp_and_vllm_version_to_static_rules(
        self,
        findings,
        _versions,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "model"
            root.mkdir()
            reader = make_qwen_gptq_row_parallel_model(root)
            with patch(
                "metax_model_preflight.pipeline.inspect_model",
                side_effect=lambda resolved: inspect_model(
                    resolved,
                    tensor_reader=reader,
                ),
            ):
                run_doctor(
                    DoctorOptions(
                        model=str(root),
                        output_dir=Path(directory) / "evidence",
                        tensor_parallel_size=2,
                    )
                )

        self.assertEqual(findings.call_args.kwargs["tensor_parallel_size"], 2)
        self.assertEqual(findings.call_args.kwargs["vllm_version"], "0.17.0")


if __name__ == "__main__":
    unittest.main()
