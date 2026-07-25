"""Collect environment facts without importing torch, vLLM, or mcoplib."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..util import env_subset, redact, sha256_json

PACKAGE_NAMES = {
    "torch": ("torch",),
    "vllm": ("vllm",),
    "vllm_metax": ("vllm-metax", "vllm_metax"),
    "mcoplib": ("mcoplib", "mcop-lib"),
    "safetensors": ("safetensors",),
    "huggingface_hub": ("huggingface-hub", "huggingface_hub"),
    "transformers": ("transformers",),
}

SAFE_ENV_NAMES = (
    "MACA_PATH",
    "MACA_HOME",
    "CUDA_VISIBLE_DEVICES",
    "VLLM_TARGET_DEVICE",
    "VLLM_METAX_USE_MCOPLIB",
    "METAX_PREFLIGHT_ENABLE_GPU",
)


def _distribution_version(candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _run(command: list[str], *, timeout: float = 8.0) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "LC_ALL": "C"},
        )
    except FileNotFoundError:
        return {"command": command, "returncode": 127, "stdout": "", "stderr": "not found"}
    except subprocess.TimeoutExpired as exc:
        return {
            "command": command,
            "returncode": 124,
            "stdout": exc.stdout or "",
            "stderr": f"timed out after {timeout}s",
        }
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout[-64_000:],
        "stderr": completed.stderr[-16_000:],
    }


def _read_maca_version() -> dict[str, str | None]:
    candidates: list[Path] = []
    for name in ("MACA_PATH", "MACA_HOME"):
        if os.environ.get(name):
            candidates.append(Path(os.environ[name]) / "Version.txt")
    candidates.extend((Path("/opt/maca/Version.txt"), Path("/opt/maca/version.txt")))
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        match = re.search(r"(?:Version\s*:\s*)?([0-9]+(?:\.[0-9A-Za-z_-]+)+)", text)
        return {"version": match.group(1) if match else text, "source": str(path)}
    return {"version": None, "source": None}


def _parse_mx_smi(text: str) -> dict[str, Any]:
    driver = re.search(r"Kernel Mode Driver Version:\s*([^\s|]+)", text)
    maca = re.search(r"MACA Version:\s*([^\s|]+)", text)
    attached = re.search(r"Attached GPUs\s*:\s*(\d+)", text)
    names = sorted(set(re.findall(r"\bMetaX\s+[A-Z]*C\d+\b", text)))
    totals = [
        int(value)
        for value in re.findall(r"\d+\s*/\s*(\d+)\s+MiB", text)
    ]
    return {
        "driver_version": driver.group(1) if driver else None,
        "maca_version": maca.group(1) if maca else None,
        "attached_gpu_count": int(attached.group(1)) if attached else len(totals),
        "gpu_models": names,
        "gpu_memory_total_mib": totals,
    }


def collect_environment(*, probe_hardware: bool = False) -> dict[str, Any]:
    """Collect CPU-safe facts.

    ``probe_hardware=False`` is a hard boundary: mx-smi is not executed and no
    accelerator Python package is imported.
    """

    packages = {
        label: _distribution_version(candidates)
        for label, candidates in PACKAGE_NAMES.items()
    }
    maca = _read_maca_version()
    hardware: dict[str, Any] = {
        "probe_requested": probe_hardware,
        "probe_executed": False,
        "mx_smi_path": shutil.which("mx-smi"),
        "attached_gpu_count": None,
        "gpu_models": [],
        "gpu_memory_total_mib": [],
        "driver_version": None,
        "maca_version": maca["version"],
    }
    probe: dict[str, Any] | None = None
    if probe_hardware:
        if hardware["mx_smi_path"]:
            probe = _run([str(hardware["mx_smi_path"])], timeout=10)
            hardware["probe_executed"] = True
            if probe["returncode"] == 0:
                hardware.update(_parse_mx_smi(str(probe["stdout"])))
        else:
            probe = {
                "command": ["mx-smi"],
                "returncode": 127,
                "stdout": "",
                "stderr": "mx-smi not found",
            }

    result: dict[str, Any] = {
        "system": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
        },
        "software": packages,
        "maca": maca,
        "hardware": hardware,
        "environment_variables": redact(env_subset(SAFE_ENV_NAMES)),
        "hardware_probe": redact(probe) if probe else None,
    }
    stable = {
        "software": packages,
        "maca_version": maca["version"],
        "driver_version": hardware.get("driver_version"),
        "gpu_models": hardware.get("gpu_models"),
        "gpu_memory_total_mib": hardware.get("gpu_memory_total_mib"),
    }
    result["fingerprint"] = sha256_json(stable)
    return result

