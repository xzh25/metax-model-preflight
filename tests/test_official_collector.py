from __future__ import annotations

import hashlib
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from metax_model_preflight.metax.environment import (
    _same_vllm_metax_version,
    collect_environment,
)
from metax_model_preflight.metax.official_collector import (
    run_official_collector,
)
from metax_model_preflight.reporting.schema_adapter import _public_environment


class OfficialCollectorAdapterTests(unittest.TestCase):
    @staticmethod
    def _completed_collector(**facts: object) -> dict[str, object]:
        return {
            "collector": "vllm_collect_env",
            "status": "COMPLETED",
            "executed": True,
            "executable": "/opt/conda/bin/vllm_collect_env",
            "executable_sha256": "a" * 64,
            "returncode": 0,
            "duration_ms": 10,
            "stdout_bytes": 100,
            "stdout_sha256": "b" * 64,
            "stderr_bytes": 0,
            "stderr_sha256": "c" * 64,
            "facts": facts,
        }

    def test_fake_collector_runs_in_subprocess_and_returns_safe_summary(self) -> None:
        output = """\
OS                           : Ubuntu 22.04.5 LTS (x86_64)
Maca driver version          : 3.8.30
MACA SDK version             : 3.5.3.20
PyTorch version              : 2.8.0+metax
Python version               : 3.10.10 (64-bit runtime)
vLLM Version                 : 0.17.0
vLLM-metax Version           : 0.17.0+metax
Is CUDA available            : True
GPU models and configuration :
  GPU 0: MetaX C500
  GPU 1: MetaX C500
PASSWORD=should-not-escape
"""
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "vllm_collect_env"
            executable.write_text(
                "#!/usr/bin/env python3\n"
                f"print({output!r}, end='')\n",
                encoding="utf-8",
            )
            executable.chmod(0o700)

            result = run_official_collector(executable=executable)

        self.assertEqual(result["status"], "COMPLETED")
        self.assertTrue(result["executed"])
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(result["stdout_bytes"], len(output.encode()))
        self.assertEqual(
            result["stdout_sha256"],
            hashlib.sha256(output.encode()).hexdigest(),
        )
        self.assertEqual(result["facts"]["driver_version"], "3.8.30")
        self.assertEqual(result["facts"]["maca_version"], "3.5.3.20")
        self.assertEqual(result["facts"]["vllm_version"], "0.17.0")
        self.assertEqual(result["facts"]["gpu_models"], ["MetaX C500"])
        self.assertNotIn("stdout", result)
        self.assertNotIn("stderr", result)
        self.assertNotIn("should-not-escape", repr(result))

    def test_vllm_metax_version_compares_release_and_git_identity(self) -> None:
        local = "0.17.0+gd10261.d20260409.maca3.5.3.20.torch2.8"
        official = "0.17.0+gd10261.d20260409 (git sha: d10261, date: 20260409)"

        self.assertTrue(_same_vllm_metax_version(local, official))
        self.assertFalse(
            _same_vllm_metax_version(
                local,
                "0.17.0+gabcdef.d20260409 (git sha: abcdef0, date: 20260409)",
            )
        )
        self.assertFalse(_same_vllm_metax_version("0.17.0", "0.17.0+vendor"))

    @patch(
        "metax_model_preflight.metax.official_collector.shutil.which",
        return_value=None,
    )
    @patch("metax_model_preflight.metax.official_collector.subprocess.Popen")
    def test_missing_collector_is_unavailable_without_starting_process(
        self,
        popen,
        _which,
    ) -> None:
        result = run_official_collector()

        popen.assert_not_called()
        self.assertEqual(result["status"], "UNAVAILABLE")
        self.assertFalse(result["executed"])
        self.assertEqual(result["facts"], {})

    @patch("metax_model_preflight.metax.official_collector.os.killpg")
    @patch("metax_model_preflight.metax.official_collector.subprocess.Popen")
    def test_timeout_terminates_the_collector_process_group(
        self,
        popen,
        killpg,
    ) -> None:
        process = popen.return_value
        process.pid = 4321
        process.communicate.side_effect = [
            subprocess.TimeoutExpired(["vllm_collect_env"], 1),
            ("partial output", ""),
        ]

        result = run_official_collector(
            executable="/fake/vllm_collect_env",
            timeout_seconds=1,
        )

        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        killpg.assert_called_once_with(4321, signal.SIGTERM)
        self.assertEqual(result["status"], "TIMED_OUT")
        self.assertEqual(result["returncode"], 124)
        self.assertEqual(result["error_type"], "TimeoutExpired")

    @patch("metax_model_preflight.metax.environment.run_official_collector")
    @patch(
        "metax_model_preflight.metax.environment._read_maca_version",
        return_value={"version": None, "source": None},
    )
    @patch(
        "metax_model_preflight.metax.environment._distribution_version",
        return_value=None,
    )
    @patch(
        "metax_model_preflight.metax.environment.shutil.which",
        return_value=None,
    )
    def test_completed_collector_fills_only_missing_normalized_facts(
        self,
        _which: MagicMock,
        _version: MagicMock,
        _maca: MagicMock,
        official: MagicMock,
    ) -> None:
        official.return_value = self._completed_collector(
            torch_version="2.8.0+metax",
            vllm_version="0.17.0",
            vllm_metax_version="0.17.0+metax",
            driver_version="3.8.30",
            maca_version="3.5.3.20",
            gpu_models=["MetaX C500"],
        )
        with patch.dict(
            "os.environ",
            {"METAX_PREFLIGHT_ENABLE_GPU": "1"},
            clear=True,
        ):
            environment = collect_environment(probe_hardware=True)

        self.assertEqual(environment["software"]["vllm"], "0.17.0")
        self.assertEqual(environment["hardware"]["driver_version"], "3.8.30")
        self.assertEqual(environment["hardware"]["maca_version"], "3.5.3.20")
        self.assertEqual(environment["hardware"]["gpu_models"], ["MetaX C500"])
        self.assertEqual(
            environment["official_collector"]["verification"][
                "software.vllm"
            ]["state"],
            "FILLED_FROM_OFFICIAL",
        )

        public = _public_environment(environment, probe_status="UNKNOWN")
        vllm = next(
            item
            for item in public["software_components"]
            if item["name"] == "vllm"
        )
        collector = next(
            item
            for item in public["software_components"]
            if item["name"] == "vllm_collect_env"
        )
        self.assertEqual(vllm["source"], "vllm_collect_env")
        self.assertEqual(collector["probe_status"], "PASS")
        self.assertIn("status=COMPLETED", collector["source"])
        self.assertIn(f"stdout_sha256={'b' * 64}", collector["source"])

    @patch("metax_model_preflight.metax.environment.run_official_collector")
    @patch(
        "metax_model_preflight.metax.environment._read_maca_version",
        return_value={"version": "3.5.3.20", "source": "/opt/maca/Version.txt"},
    )
    @patch(
        "metax_model_preflight.metax.environment._distribution_version",
        return_value="0.17.0",
    )
    @patch(
        "metax_model_preflight.metax.environment.shutil.which",
        return_value=None,
    )
    def test_source_mismatch_never_overwrites_local_fact_or_claims_probe_pass(
        self,
        _which: MagicMock,
        _version: MagicMock,
        _maca: MagicMock,
        official: MagicMock,
    ) -> None:
        official.return_value = self._completed_collector(
            torch_version="0.17.0",
            vllm_version="0.18.0",
            vllm_metax_version="0.17.0",
            driver_version=None,
            maca_version="3.5.3.20",
            gpu_models=[],
        )
        with patch.dict(
            "os.environ",
            {"METAX_PREFLIGHT_ENABLE_GPU": "1"},
            clear=True,
        ):
            environment = collect_environment(probe_hardware=True)

        self.assertEqual(environment["software"]["vllm"], "0.17.0")
        self.assertEqual(
            environment["official_collector"]["verification"][
                "software.vllm"
            ]["state"],
            "MISMATCH",
        )
        public = _public_environment(environment, probe_status="UNKNOWN")
        collector = next(
            item
            for item in public["software_components"]
            if item["name"] == "vllm_collect_env"
        )
        self.assertEqual(collector["probe_status"], "UNKNOWN")

    def test_unrecognized_empty_output_cannot_claim_collector_probe_pass(self) -> None:
        environment = {
            "system": {"python": "3.10.10"},
            "software": {},
            "maca": {},
            "hardware": {},
            "official_collector": {
                **self._completed_collector(),
                "facts": {
                    "os": None,
                    "torch_version": None,
                    "gpu_models": [],
                },
                "verification": {},
            },
        }

        public = _public_environment(environment, probe_status="UNKNOWN")
        collector = next(
            item
            for item in public["software_components"]
            if item["name"] == "vllm_collect_env"
        )

        self.assertEqual(collector["probe_status"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
