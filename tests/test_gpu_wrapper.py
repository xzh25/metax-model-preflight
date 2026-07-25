from __future__ import annotations

import os
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GPU_WRAPPER = PROJECT_ROOT / "scripts" / "run_gpu_validation.sh"


def test_gpu_wrapper_stays_locked_without_explicit_gate(tmp_path: Path) -> None:
    for label, gate_value in (("unset", None), ("zero", "0"), ("text", "true")):
        output_dir = tmp_path / label / "must-not-be-created"
        environment = os.environ.copy()
        if gate_value is None:
            environment.pop("METAX_PREFLIGHT_ENABLE_GPU", None)
        else:
            environment["METAX_PREFLIGHT_ENABLE_GPU"] = gate_value
        environment["METAX_PREFLIGHT_OUTPUT_DIR"] = str(output_dir)
        # A nonexistent interpreter proves the gate runs before Python lookup/import.
        environment["METAX_PREFLIGHT_PYTHON"] = str(
            tmp_path / label / "must-not-run-python"
        )

        completed = subprocess.run(
            [str(GPU_WRAPPER), str(tmp_path / label / "must-not-touch-model")],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

        assert completed.returncode == 77, label
        assert "GPU validation is locked." in completed.stderr
        assert not output_dir.exists()
