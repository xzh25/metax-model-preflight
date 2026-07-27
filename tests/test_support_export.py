from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from metax_model_preflight.reporting import support as support_module
from metax_model_preflight.reporting.support import export_support_bundle

_CANONICAL_REPORT_SCHEMA = "urn:metax:model-preflight:schema:report:1.0.0"
_EXTERNAL_REPORT_SCHEMA = "https://support.example.invalid/report-v1.schema.json"


def _source_report() -> dict[str, object]:
    fingerprint = {"algorithm": "sha256", "value": "a" * 64}
    return {
        "$schema": _EXTERNAL_REPORT_SCHEMA,
        "schema_version": "1.0.0",
        "report_id": "report:support-test",
        "generated_at": "2026-07-26T00:00:00+00:00",
        "tool": {
            "name": "metax-model-preflight",
            "version": "0.1.0.dev0",
            "ruleset_version": "1.0",
            "build_revision": "b" * 40,
        },
        "request": {
            "model_input": "/home/alice/private-model",
            "requested_revision": "main",
            "mode": "full",
            "options": {"probe_hardware": True, "run_runtime": True},
        },
        "model": {
            "source": "/srv/models/private-model",
            "resolved_revision": "c" * 40,
            "architecture": "Qwen2ForCausalLM",
            "quantization": {"algorithm": "gptq", "bits": 4, "group_size": 128},
            "files": [
                {
                    "path": "model.safetensors",
                    "digest": fingerprint,
                }
            ],
            "structure_fingerprint": fingerprint,
        },
        "environment": {
            "probe_status": "PASS",
            "host_id": f"sha256:{'d' * 64}",
            "gpu_devices": [{"model": "MetaX C500", "memory_gib": 64}],
            "software_components": [
                {"name": "vllm_metax", "version": "0.24.0+metax"}
            ],
            "hardware_fingerprint": fingerprint,
            "software_fingerprint": fingerprint,
        },
        "capability": {"digest": fingerprint},
        "assessment": {
            "static_model": "PASS",
            "environment_match": "PASS",
            "capability_match": "UNKNOWN",
            "runtime_smoke_eager": "FAIL",
            "runtime_default_path": "UNKNOWN",
        },
        "stages": {
            "static_model": {"status": "PASS", "summary": "static checks passed"},
            "environment": {"status": "PASS", "summary": "C500 observed"},
            "capability_match": {
                "status": "UNKNOWN",
                "summary": "capability evidence incomplete",
            },
            "runtime": {"status": "FAIL", "summary": "runtime failed"},
        },
        "findings": [
            {
                "finding_id": "finding:001",
                "rule_id": "MXPF-016-RUNTIME",
                "status": "FAIL",
                "message": "load failed at /home/alice/private-model/model.py",
                "details": {"text": "password=hunter2"},
                "remediation": "Open a support issue.",
            }
        ],
        "decision": {
            "final_decision": "BLOCKED",
            "status": "FAIL",
            "deployable": False,
            "summary": "Runtime failure blocks deployment.",
        },
        "evidence": {
            "bundle_format": "metax-preflight-evidence/1",
            "artifacts": [
                {
                    "artifact_id": "artifact:runtime-stdout",
                    "path": "runtime/runtime-stdout.log",
                    "media_type": "text/plain",
                    "redacted": False,
                    "digest": None,
                }
            ],
            "redactions": [],
            "reproduction": {
                "command": [
                    "/usr/bin/python3",
                    "-m",
                    "metax_model_preflight",
                    "/home/alice/private-model",
                ]
            },
        },
        "validity": {
            "status": "VALID",
            "reason": "fingerprints captured",
            "staleness_inputs": {
                "model_fingerprint": fingerprint,
                "hardware_fingerprint": fingerprint,
            },
        },
        "extensions": {
            "internal": {
                "environment": {
                    "hostname": "secret-c500-host",
                    "user": "alice",
                    "python_executable": "/usr/bin/python3",
                },
                "runtime": {
                    "stdout": "RAW STDOUT PRIVATE",
                    "stderr": "RAW STDERR PRIVATE",
                    "traceback": (
                        "Traceback (most recent call last):\n"
                        '  File "/home/alice/private.py", line 1'
                    ),
                },
            },
            "vendor": {
                "nested": {
                    "hostname": "other-private-host",
                    "user_name": "alice",
                    "runtime": {
                        "stdout": "SECOND RAW STDOUT",
                        "stderr_tail": "SECOND RAW STDERR",
                        "stdout_sha256": "e" * 64,
                    },
                    "secret": "do-not-share",
                    "accessToken": "camel-access-token",
                    "apiKey": "camel-api-key",
                    "clientSecret": "camel-client-secret",
                    "authorizationHeader": "Bearer mapping-bearer-token",
                    "working_directory": "/mnt/private/experiment",
                    "note": (
                        "hostname=inline-private-host user=alice "
                        "token=plain-token api_key=plain-api-key "
                        "accessToken=inline-access-token "
                        "apiKey=inline-api-key "
                        "clientSecret=inline-client-secret "
                        "Authorization: Bearer inline-bearer-token "
                        "Authorization Bearer whitespace-bearer-token "
                        "Bearer standalone-bearer-token "
                        "path:/home/alice/private-note "
                        "url=https://support.invalid/?access_token=query-token"
                    ),
                }
            },
        },
    }


def _canonical_source_report() -> dict[str, object]:
    path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "sample-report"
        / "report.json"
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["$schema"] == _CANONICAL_REPORT_SCHEMA
    return report


class SupportExportTests(unittest.TestCase):
    def test_export_from_bundle_is_sanitized_and_traceable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source-evidence"
            source.mkdir()
            source_path = source / "report.json"
            source_path.write_text(
                json.dumps(_source_report(), ensure_ascii=False),
                encoding="utf-8",
            )
            expected_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
            output = base / "support"

            result = export_support_bundle(source, output)

            self.assertEqual(result["source_report_id"], "report:support-test")
            self.assertEqual(result["source_report_sha256"], expected_sha256)
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {"manifest.json", "report.json", "report.txt"},
            )

            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertNotIn("internal", report["extensions"])
            self.assertEqual(report["decision"]["status"], "FAIL")
            self.assertEqual(report["tool"]["version"], "0.1.0.dev0")
            self.assertEqual(
                report["model"]["structure_fingerprint"]["value"],
                "a" * 64,
            )
            self.assertEqual(report["findings"][0]["rule_id"], "MXPF-016-RUNTIME")
            self.assertEqual(
                report["extensions"]["vendor"]["nested"]["runtime"]["stdout_sha256"],
                "e" * 64,
            )
            self.assertEqual(
                report["extensions"]["support_export"]["source_report_sha256"]["value"],
                expected_sha256,
            )
            self.assertEqual(
                report["extensions"]["support_export"][
                    "project_schema_validation"
                ],
                "NOT_APPLICABLE",
            )
            self.assertEqual(report["$schema"], _EXTERNAL_REPORT_SCHEMA)
            self.assertEqual(
                [item["path"] for item in report["evidence"]["artifacts"]],
                ["report.json", "report.txt", "manifest.json"],
            )

            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["complete"])
            self.assertEqual(manifest["source_report_id"], "report:support-test")
            self.assertEqual(manifest["source_report_sha256"], expected_sha256)
            self.assertEqual(
                manifest["project_schema_validation"],
                "NOT_APPLICABLE",
            )
            self.assertEqual(
                {item["path"] for item in manifest["files"]},
                {"report.json", "report.txt"},
            )

            exported_text = "\n".join(
                path.read_text(encoding="utf-8")
                for path in output.iterdir()
                if path.is_file()
            )
            for private_value in (
                "alice",
                "hunter2",
                "do-not-share",
                "secret-c500-host",
                "other-private-host",
                "inline-private-host",
                "plain-token",
                "plain-api-key",
                "query-token",
                "camel-access-token",
                "camel-api-key",
                "camel-client-secret",
                "mapping-bearer-token",
                "inline-access-token",
                "inline-api-key",
                "inline-client-secret",
                "inline-bearer-token",
                "whitespace-bearer-token",
                "standalone-bearer-token",
                "private-note",
                "/home/",
                "/mnt/",
                "/usr/bin/",
                "RAW STDOUT PRIVATE",
                "RAW STDERR PRIVATE",
                "SECOND RAW STDOUT",
                "SECOND RAW STDERR",
                "Traceback (most recent call last)",
            ):
                self.assertNotIn(private_value, exported_text)

    def test_existing_destination_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "report.json"
            source.write_text(json.dumps(_source_report()), encoding="utf-8")
            output = base / "support"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                export_support_bundle(source, output)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_existing_broken_destination_symlink_is_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "report.json"
            source.write_text(json.dumps(_source_report()), encoding="utf-8")
            output = base / "support"
            symlink_target = base / "missing-private-target"
            output.symlink_to(symlink_target, target_is_directory=True)

            with self.assertRaises(FileExistsError):
                export_support_bundle(source, output)

            self.assertTrue(output.is_symlink())
            self.assertFalse(symlink_target.exists())

    def test_destination_created_at_publication_is_not_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "report.json"
            source.write_text(json.dumps(_source_report()), encoding="utf-8")
            output = base / "support"
            rename_noreplace = support_module._rename_noreplace

            def create_empty_destination_then_publish(
                temporary: Path,
                destination: Path,
            ) -> None:
                destination.mkdir()
                rename_noreplace(temporary, destination)

            with (
                patch(
                    "metax_model_preflight.reporting.support._rename_noreplace",
                    side_effect=create_empty_destination_then_publish,
                ),
                self.assertRaises(FileExistsError),
            ):
                export_support_bundle(source, output)

            self.assertTrue(output.is_dir())
            self.assertEqual(list(output.iterdir()), [])
            self.assertFalse(
                any(path.name.startswith(".support.tmp-") for path in base.iterdir())
            )

    def test_unavailable_atomic_no_clobber_primitive_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "report.json"
            source.write_text(json.dumps(_source_report()), encoding="utf-8")
            output = base / "support"

            with (
                patch(
                    "metax_model_preflight.reporting.support._rename_noreplace",
                    side_effect=support_module.AtomicNoClobberUnavailableError(
                        "renameat2 unavailable"
                    ),
                ),
                self.assertRaisesRegex(
                    support_module.AtomicNoClobberUnavailableError,
                    "renameat2 unavailable",
                ),
            ):
                export_support_bundle(source, output)

            self.assertFalse(output.exists())
            self.assertFalse(
                any(path.name.startswith(".support.tmp-") for path in base.iterdir())
            )

    def test_non_linux_publication_has_no_overwriting_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            temporary = base / "completed-temporary"
            temporary.mkdir()
            output = base / "support"

            with (
                patch.object(support_module.sys, "platform", "not-linux"),
                self.assertRaisesRegex(
                    support_module.AtomicNoClobberUnavailableError,
                    "requires Linux",
                ),
            ):
                support_module._rename_noreplace(temporary, output)

            self.assertTrue(temporary.is_dir())
            self.assertFalse(output.exists())

    def test_post_publication_fsync_failure_reports_published_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "report.json"
            source.write_text(json.dumps(_source_report()), encoding="utf-8")
            output = base / "support"
            fsync_directory = support_module._fsync_directory

            def fail_only_for_parent(path: Path) -> None:
                if path == base:
                    raise OSError("synthetic parent fsync failure")
                fsync_directory(path)

            with (
                patch(
                    "metax_model_preflight.reporting.support._fsync_directory",
                    side_effect=fail_only_for_parent,
                ),
                self.assertRaisesRegex(
                    support_module.PublishedBundleDurabilityError,
                    "was atomically published",
                ),
            ):
                export_support_bundle(source, output)

            self.assertEqual(
                {path.name for path in output.iterdir()},
                {"manifest.json", "report.json", "report.txt"},
            )

    def test_canonical_report_is_validated_before_and_after_sanitization(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "report.json"
            source.write_text(
                json.dumps(_canonical_source_report(), ensure_ascii=False),
                encoding="utf-8",
            )
            output = base / "support"
            validate = support_module._validate_project_report

            with patch(
                "metax_model_preflight.reporting.support._validate_project_report",
                wraps=validate,
            ) as validation:
                export_support_bundle(source, output)

            self.assertEqual(validation.call_count, 2)
            self.assertEqual(
                [call.kwargs["phase"] for call in validation.call_args_list],
                ["source report", "sanitized support report"],
            )
            exported = json.loads(
                (output / "report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(exported["$schema"], _CANONICAL_REPORT_SCHEMA)
            self.assertEqual(
                exported["extensions"]["support_export"][
                    "project_schema_validation"
                ],
                "VALID",
            )

    def test_invalid_canonical_source_is_rejected_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "report.json"
            report = _canonical_source_report()
            del report["tool"]
            source.write_text(json.dumps(report), encoding="utf-8")
            output = base / "support"

            with self.assertRaisesRegex(
                ValueError,
                "source report does not match the canonical project report Schema",
            ):
                export_support_bundle(source, output)

            self.assertFalse(output.exists())

    def test_invalid_sanitized_canonical_report_is_not_published(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "report.json"
            source.write_text(
                json.dumps(_canonical_source_report(), ensure_ascii=False),
                encoding="utf-8",
            )
            output = base / "support"
            prepare_report = support_module._prepare_report

            def invalidate_sanitized_report(*args, **kwargs):
                report = prepare_report(*args, **kwargs)
                del report["tool"]
                return report

            with (
                patch(
                    "metax_model_preflight.reporting.support._prepare_report",
                    side_effect=invalidate_sanitized_report,
                ),
                self.assertRaisesRegex(
                    ValueError,
                    "sanitized support report does not match "
                    "the canonical project report Schema",
                ),
            ):
                export_support_bundle(source, output)

            self.assertFalse(output.exists())

    def test_unsupported_project_schema_is_not_treated_as_external(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "report.json"
            report = _source_report()
            report["$schema"] = (
                "urn:metax:model-preflight:schema:lint-report:1.0.0"
            )
            source.write_text(json.dumps(report), encoding="utf-8")
            output = base / "support"

            with self.assertRaisesRegex(
                ValueError,
                "accepts only the canonical project doctor report Schema",
            ):
                export_support_bundle(source, output)

            self.assertFalse(output.exists())

    def test_malformed_source_report_id_cannot_bypass_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "report.json"
            report = _source_report()
            report["report_id"] = (
                "/home/alice/private-report\n"
                "hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            )
            source.write_text(json.dumps(report), encoding="utf-8")
            output = base / "support"

            result = export_support_bundle(source, output)

            self.assertNotIn("alice", str(result["source_report_id"]))
            self.assertNotIn("hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ", str(result))
            exported = "\n".join(
                path.read_text(encoding="utf-8") for path in output.iterdir()
            )
            self.assertNotIn("/home/alice", exported)
            self.assertNotIn("hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ", exported)

    def test_failed_write_never_publishes_partial_destination(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "report.json"
            source.write_text(json.dumps(_source_report()), encoding="utf-8")
            output = base / "support"

            with (
                patch(
                    "metax_model_preflight.reporting.support._write_file",
                    side_effect=OSError("synthetic write failure"),
                ),
                self.assertRaises(OSError),
            ):
                export_support_bundle(source, output)

            self.assertFalse(output.exists())
            self.assertFalse(
                any(path.name.startswith(".support.tmp-") for path in base.iterdir())
            )


if __name__ == "__main__":
    unittest.main()
