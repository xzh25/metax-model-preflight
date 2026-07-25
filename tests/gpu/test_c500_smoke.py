"""Opt-in C500 runtime smoke test.

Collection stays CPU-safe: accelerator packages are imported only by the isolated
runtime worker launched through the repository's explicitly gated GPU wrapper.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GPU_WRAPPER = PROJECT_ROOT / "scripts" / "run_gpu_validation.sh"
GPU_ENABLED = os.environ.get("METAX_PREFLIGHT_ENABLE_GPU") == "1"
GPU_MODEL = os.environ.get("METAX_PREFLIGHT_GPU_MODEL", "").strip()

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not GPU_ENABLED,
        reason="set METAX_PREFLIGHT_ENABLE_GPU=1 to unlock C500 tests",
    ),
    pytest.mark.skipif(
        not GPU_MODEL,
        reason="set METAX_PREFLIGHT_GPU_MODEL to a prepared local path or cached model ID",
    ),
]


def test_c500_minimal_runtime_passes(tmp_path: Path) -> None:
    output_dir = tmp_path / "c500-smoke-evidence"
    tensor_parallel_size = os.environ.get("METAX_PREFLIGHT_GPU_TP_SIZE", "1")
    runtime_timeout = os.environ.get("METAX_PREFLIGHT_GPU_TIMEOUT", "1800")
    capability_path = os.environ.get("METAX_PREFLIGHT_GPU_CAPABILITIES", "").strip()

    command = [
        str(GPU_WRAPPER),
        GPU_MODEL,
        "--tensor-parallel-size",
        tensor_parallel_size,
        "--runtime-timeout",
        runtime_timeout,
    ]
    if capability_path:
        command.extend(["--capabilities", capability_path])

    environment = os.environ.copy()
    environment["METAX_PREFLIGHT_OUTPUT_DIR"] = str(output_dir)
    environment.setdefault("METAX_PREFLIGHT_PYTHON", sys.executable)

    try:
        subprocess_timeout = int(runtime_timeout) + 120
    except ValueError:
        pytest.fail("METAX_PREFLIGHT_GPU_TIMEOUT must be an integer")

    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=subprocess_timeout,
        check=False,
    )
    assert completed.returncode == 0, (
        f"GPU wrapper exited {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )

    report = json.loads((output_dir / "report.json").read_text(encoding="utf-8"))
    assert report["decision"]["status"] == "PASS"
    assert report["decision"]["final_decision"] == "OBSERVED_RUNTIME_PASS"
    assert report["decision"]["deployable"] is None
    runtime = report["stages"]["runtime"]
    assert runtime["status"] == "PASS"
    phase_statuses = {check["name"]: check["status"] for check in runtime["checks"]}
    assert phase_statuses == {
        "runtime.initialization": "PASS",
        "runtime.weight_load": "PASS",
        "runtime.prefill": "PASS",
        "runtime.decode": "PASS",
    }
