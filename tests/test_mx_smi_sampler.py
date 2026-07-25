from __future__ import annotations

import subprocess
import unittest
from unittest.mock import patch

from metax_model_preflight.mx_smi_sampler import (
    GPU_GATE,
    MxSmiSamplerError,
    parse_mx_smi_summary,
    sample_mx_smi,
)

DUAL_C500_SUMMARY = """
+-----------------------------------------------------------------------------+
| 0  MetaX C500 | 0% Default                                                 |
|                826 / 65536 MiB                                              |
| 1  MetaX C500 | 37.5% Default                                              |
|                2048 MiB / 65536 MiB                                        |
+-----------------------------------------------------------------------------+
"""


class MxSmiSamplerTests(unittest.TestCase):
    def test_parses_two_device_memory_and_utilization(self) -> None:
        self.assertEqual(
            parse_mx_smi_summary(DUAL_C500_SUMMARY),
            {
                "memory_used_mib": [826, 2048],
                "gpu_utilization_percent": [0, 37.5],
            },
        )

    def test_same_line_variant_remains_supported(self) -> None:
        summary = """
| 0 MetaX C500 | 826 / 65536 MiB | 0% Default |
| 1 MetaX C500 | 2048 / 65536 MiB | 37.5% Default |
"""

        self.assertEqual(
            parse_mx_smi_summary(summary),
            {
                "memory_used_mib": [826, 2048],
                "gpu_utilization_percent": [0, 37.5],
            },
        )

    @patch("metax_model_preflight.mx_smi_sampler.subprocess.run")
    def test_gate_is_checked_before_subprocess(self, run) -> None:
        with self.assertRaises(PermissionError):
            sample_mx_smi(environment={})

        run.assert_not_called()

    @patch("metax_model_preflight.mx_smi_sampler.subprocess.run")
    def test_success_returns_only_protocol_json_fields(self, run) -> None:
        run.return_value = subprocess.CompletedProcess(
            ["mx-smi"],
            0,
            stdout=DUAL_C500_SUMMARY,
            stderr="raw stderr must not be returned",
        )

        result = sample_mx_smi(environment={GPU_GATE: "1"})

        self.assertEqual(
            set(result),
            {"memory_used_mib", "gpu_utilization_percent"},
        )
        self.assertNotIn("raw", str(result))
        run.assert_called_once()

    @patch("metax_model_preflight.mx_smi_sampler.subprocess.run")
    def test_command_failure_does_not_expose_raw_output(self, run) -> None:
        run.return_value = subprocess.CompletedProcess(
            ["mx-smi"],
            9,
            stdout="private stdout",
            stderr="private stderr",
        )

        with self.assertRaises(MxSmiSamplerError) as raised:
            sample_mx_smi(environment={GPU_GATE: "1"})

        message = str(raised.exception)
        self.assertIn("code 9", message)
        self.assertNotIn("private", message)

    def test_unrecognized_or_incomplete_summary_fails(self) -> None:
        for value in (
            "unrecognized output",
            "| 0 MetaX C500 | 826 / 65536 MiB | no utilization |",
            (
                "| 0 MetaX C500 | 1% |\n"
                "| 1 MetaX C500 | 2% |\n"
                "| 826 / 65536 MiB |"
            ),
            "| 0 MetaX C500 | 70000 / 65536 MiB | 1% |",
        ):
            with self.subTest(value=value), self.assertRaises(MxSmiSamplerError):
                parse_mx_smi_summary(value)


if __name__ == "__main__":
    unittest.main()
