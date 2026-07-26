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
from metax_model_preflight.util import sha256_file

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
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "head_dim": 64,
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
        "model.layers.0.self_attn.q_proj.qweight": ("I32", [112, 896]),
        "model.layers.0.self_attn.q_proj.qzeros": ("I32", [7, 112]),
        "model.layers.0.self_attn.q_proj.scales": ("F16", [7, 896]),
        "model.layers.0.self_attn.k_proj.qweight": ("I32", [112, 128]),
        "model.layers.0.self_attn.k_proj.qzeros": ("I32", [7, 16]),
        "model.layers.0.self_attn.k_proj.scales": ("F16", [7, 128]),
        "model.layers.0.self_attn.v_proj.qweight": ("I32", [112, 128]),
        "model.layers.0.self_attn.v_proj.qzeros": ("I32", [7, 16]),
        "model.layers.0.self_attn.v_proj.scales": ("F16", [7, 128]),
        "model.layers.0.self_attn.o_proj.qweight": ("I32", [112, 896]),
        "model.layers.0.self_attn.o_proj.qzeros": ("I32", [7, 112]),
        "model.layers.0.self_attn.o_proj.scales": ("F16", [7, 896]),
        "model.layers.0.mlp.gate_proj.qweight": ("I32", [112, 4864]),
        "model.layers.0.mlp.gate_proj.qzeros": ("I32", [7, 608]),
        "model.layers.0.mlp.gate_proj.scales": ("F16", [7, 4864]),
        "model.layers.0.mlp.up_proj.qweight": ("I32", [112, 4864]),
        "model.layers.0.mlp.up_proj.qzeros": ("I32", [7, 608]),
        "model.layers.0.mlp.up_proj.scales": ("F16", [7, 4864]),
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

    def test_embedded_quantization_config_does_not_parse_ignored_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root)
            write_json(root / "quantize_config.json", {"bits": 8})

            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-003"
            )
            source_check = next(
                item
                for item in finding.evidence["subchecks"]
                if item["name"] == "quantization_sources"
            )

            self.assertEqual(finding.status, Status.PASS)
            self.assertEqual(source_check["status"], Status.PASS.value)
            self.assertEqual(
                inspection.quantization["selected_source"],
                "config.json#quantization_config",
            )
            self.assertFalse(inspection.quantization["source_conflicts"])
            ignored = next(
                item
                for item in inspection.quantization["metadata_sources"]
                if item["source"] == "quantize_config.json"
            )
            self.assertEqual(ignored["kind"], "sidecar-ignored")

    def test_embedded_quantization_config_ignores_malformed_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root)
            (root / "quantize_config.json").write_text("{", encoding="utf-8")

            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-003"
            )
            source_check = next(
                item
                for item in finding.evidence["subchecks"]
                if item["name"] == "quantization_sources"
            )

            self.assertEqual(finding.status, Status.PASS)
            self.assertEqual(source_check["status"], Status.PASS.value)
            self.assertFalse(
                inspection.quantization["source_comparison_unknowns"]
            )

    def test_equivalent_normalized_quantization_sources_do_not_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root)
            write_json(
                root / "quantize_config.json",
                {
                    "quantization_method": "GPTQ",
                    "w_bit": 4,
                    "q_group_size": 128,
                    "scale_dtype": "F16",
                },
            )

            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-003"
            )

            self.assertEqual(finding.status, Status.PASS)
            self.assertFalse(inspection.quantization["source_conflicts"])
            self.assertFalse(
                inspection.quantization["source_comparison_unknowns"]
            )
            self.assertEqual(
                inspection.quantization["selected_field_sources"]["bits"],
                "config.json#quantization_config",
            )

    def test_malformed_loader_selected_sidecar_is_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root)
            config_path = root / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config.pop("quantization_config")
            config["quantization"] = "gptq"
            write_json(config_path, config)
            (root / "quantize_config.json").write_text("{", encoding="utf-8")

            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-003"
            )
            source_check = next(
                item
                for item in finding.evidence["subchecks"]
                if item["name"] == "quantization_sources"
            )

        self.assertEqual(finding.status, Status.FAIL)
        self.assertEqual(source_check["status"], Status.FAIL.value)
        self.assertIn("malformed", source_check["summary"])

    def test_gptq_unrecognized_fallback_sidecar_is_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root)
            config_path = root / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config.pop("quantization_config")
            write_json(config_path, config)
            write_json(
                root / "quantization_config.json",
                {
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": 128,
                    "desc_act": False,
                    "checkpoint_format": "gptq",
                },
            )

            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-003"
            )
            source_check = next(
                item
                for item in finding.evidence["subchecks"]
                if item["name"] == "quantization_sources"
            )

        self.assertEqual(finding.status, Status.FAIL)
        self.assertEqual(source_check["status"], Status.FAIL.value)
        self.assertFalse(source_check["evidence"]["applicable_sidecars"])

    def test_awq_multiple_loader_sidecars_are_fail_even_if_equal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root, method="awq")
            config_path = root / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config.pop("quantization_config")
            write_json(config_path, config)
            sidecar = {
                "quant_method": "awq",
                "w_bit": 4,
                "q_group_size": 128,
                "zero_point": True,
                "version": "GEMM",
            }
            write_json(root / "quant_config.json", sidecar)
            write_json(root / "quantize_config.json", sidecar)

            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-003"
            )
            source_check = next(
                item
                for item in finding.evidence["subchecks"]
                if item["name"] == "quantization_sources"
            )

        self.assertEqual(finding.status, Status.FAIL)
        self.assertEqual(
            source_check["evidence"]["applicable_sidecars"],
            ["quant_config.json", "quantize_config.json"],
        )

    def test_awq_loader_aliases_in_one_sidecar_are_supported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root, method="awq")
            config_path = root / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config.pop("quantization_config")
            write_json(config_path, config)
            write_json(
                root / "quant_config.json",
                {
                    "quant_method": "awq",
                    "w_bit": 4,
                    "q_group_size": 128,
                    "zero_point": True,
                    "version": "GEMM",
                },
            )

            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-003"
            )
            format_check = next(
                item
                for item in finding.evidence["subchecks"]
                if item["name"] == "quantization_fields"
            )

        self.assertEqual(finding.status, Status.PASS)
        self.assertEqual(
            format_check["evidence"]["selected_config_keys"]["bits"],
            "w_bit",
        )
        self.assertEqual(
            format_check["evidence"]["selected_config_keys"]["group_size"],
            "q_group_size",
        )

    def test_tensor_summary_counts_only_exact_canonical_suffixes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "config.json", {"model_type": "qwen2"})
            shard = root / "model.safetensors"
            shard.write_bytes(b"header-read-by-fake-reader")
            suffixes = (
                "qweight",
                "weight_packed",
                "qzeros",
                "zeros",
                "scales",
                "scale",
                "g_idx",
                "gidx",
                "QWEIGHT",
            )
            reader = FakeTensorReader(
                {
                    shard.name: [
                        {
                            "name": f"layer.proj.{suffix}",
                            "dtype": "I32",
                            "shape": [1],
                            "file": shard.name,
                        }
                        for suffix in suffixes
                    ]
                }
            )

            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )

            self.assertEqual(
                inspection.tensor_summary["quant_tensor_counts"],
                {
                    "g_idx": 1,
                    "qweight": 1,
                    "qzeros": 1,
                    "scales": 1,
                },
            )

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
                        "zero_point": True,
                        "desc_act": False,
                        "checkpoint_format": "gptq",
                        "scale_dtype": "float16",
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

    def test_index_cannot_reference_a_shard_outside_the_model_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "model"
            root.mkdir()
            write_json(
                root / "config.json",
                {
                    "architectures": ["Qwen2ForCausalLM"],
                    "model_type": "qwen2",
                },
            )
            outside = base / "outside.safetensors"
            outside.write_bytes(b"must-not-be-read")
            write_json(
                root / "model.safetensors.index.json",
                {"weight_map": {"x.qweight": "../outside.safetensors"}},
            )

            with self.assertRaisesRegex(ValueError, "unsafe shard path"):
                inspect_model(resolve_model(str(root)))

    def test_index_weight_map_must_be_a_non_empty_object(self) -> None:
        for invalid in ([], {}):
            with (
                self.subTest(weight_map=invalid),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                write_json(
                    root / "config.json",
                    {
                        "architectures": ["Qwen2ForCausalLM"],
                        "model_type": "qwen2",
                    },
                )
                write_json(
                    root / "model.safetensors.index.json",
                    {"weight_map": invalid},
                )

                with self.assertRaisesRegex(
                    ValueError,
                    "weight_map must be a non-empty object",
                ):
                    inspect_model(resolve_model(str(root)))

    def test_weight_manifests_never_hash_tensor_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root)

            def reject_weight_hash(
                path: Path,
                *,
                chunk_size: int = 1024 * 1024,
            ) -> str:
                if path.suffix in {".safetensors", ".bin", ".pt", ".pth"}:
                    raise AssertionError(f"weight payload was hashed: {path}")
                return sha256_file(path, chunk_size=chunk_size)

            with patch(
                "metax_model_preflight.util.sha256_file",
                side_effect=reject_weight_hash,
            ):
                inspection = inspect_model(
                    resolve_model(str(root)),
                    tensor_reader=reader,
                )

            self.assertTrue(inspection.fingerprints["model_state"])
            self.assertNotIn("sha256", inspection.weight_files[0])

    def test_unsupported_weight_files_keep_weight_check_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(
                root / "config.json",
                {
                    "architectures": ["Qwen2ForCausalLM"],
                    "model_type": "qwen2",
                    "quantization_config": {
                        "quant_method": "gptq",
                        "bits": 4,
                        "group_size": 128,
                        "zero_point": True,
                        "desc_act": False,
                        "checkpoint_format": "gptq",
                        "scale_dtype": "float16",
                    },
                },
            )
            for name in ("pytorch_model.bin", "weights.pt", "weights.pth"):
                (root / name).write_bytes(b"unsupported-weight-payload")

            inspection = inspect_model(resolve_model(str(root)))
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-003"
            )
            weight_check = next(
                item
                for item in finding.evidence["subchecks"]
                if item["name"] == "weight_files"
            )

            self.assertEqual(finding.status, Status.UNKNOWN)
            self.assertEqual(weight_check["status"], Status.UNKNOWN.value)
            self.assertEqual(
                [item["path"] for item in inspection.unsupported_weight_files],
                ["pytorch_model.bin", "weights.pt", "weights.pth"],
            )
            self.assertTrue(
                all(
                    "sha256" not in item
                    for item in inspection.unsupported_weight_files
                )
            )

    def test_missing_all_weight_files_keeps_weight_check_failed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(
                root / "config.json",
                {
                    "architectures": ["Qwen2ForCausalLM"],
                    "model_type": "qwen2",
                    "quantization_config": {
                        "quant_method": "gptq",
                        "bits": 4,
                        "group_size": 128,
                    },
                },
            )

            inspection = inspect_model(resolve_model(str(root)))
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-003"
            )
            weight_check = next(
                item
                for item in finding.evidence["subchecks"]
                if item["name"] == "weight_files"
            )

            self.assertEqual(finding.status, Status.FAIL)
            self.assertEqual(weight_check["status"], Status.FAIL.value)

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

    def test_gptq_g_idx_header_must_match_full_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root)
            reader.records["model.safetensors"].append(
                {
                    "name": "model.layers.0.self_attn.q_proj.g_idx",
                    "dtype": "I32",
                    "shape": [127],
                    "file": "model.safetensors",
                }
            )

            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-002"
            )

        self.assertEqual(finding.status, Status.FAIL)
        contradiction = finding.evidence["contradiction_sample"][0]
        self.assertIn("g_idx must be I32", contradiction["reason"])

    def test_awq_g_idx_header_is_outside_the_reviewed_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root, method="awq")
            reader.records["model.safetensors"].append(
                {
                    "name": "model.layers.0.self_attn.q_proj.g_idx",
                    "dtype": "I32",
                    "shape": [128],
                    "file": "model.safetensors",
                }
            )

            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-002"
            )

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertIn(
            "AWQ g_idx",
            finding.evidence["unsupported_sample"][0]["reason"],
        )

    def test_unmodeled_dynamic_config_prevents_shape_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_quant_model(root)
            config_path = root / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["quantization_config"]["dynamic"] = {
                "model.layers.0.self_attn.q_proj": {"group_size": 64}
            }
            write_json(config_path, config)
            scales = next(
                record
                for record in reader.records["model.safetensors"]
                if record["name"].endswith(".scales")
            )
            scales["shape"] = [8, 8]

            inspection = inspect_model(
                resolve_model(str(root)),
                tensor_reader=reader,
            )
            finding = next(
                item
                for item in model_findings(inspection)
                if item.rule_id == "MXPF-WEIGHT-002"
            )

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertIn("format contract", finding.summary)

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
        self.assertEqual(violation["input_group_remainder"], 64)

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

    def test_qwen_tp2_outside_reviewed_vllm_versions_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = make_qwen_gptq_row_parallel_model(root)

            finding = self._weight_shape_finding(
                root,
                reader,
                tensor_parallel_size=2,
                vllm_version="0.21.0",
            )

        self.assertEqual(finding.status, Status.UNKNOWN)
        self.assertIn(
            "no reviewed TP contract",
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
            finding.evidence["target_tp_partition"]["missing_tp_groups"]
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
            "no reviewed checkpoint format contract matches this model",
            finding.evidence["format_contract"]["reason"],
        )
        self.assertNotIn("target_tp_partition", finding.evidence)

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
        self.assertTrue(
            any(
                "configured projection dimensions are unavailable"
                in item["reason"]
                for item in finding.evidence["unsupported_sample"]
            )
        )
        self.assertNotIn("target_tp_partition", finding.evidence)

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
