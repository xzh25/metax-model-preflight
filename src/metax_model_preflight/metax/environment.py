"""Collect environment facts without importing torch, vLLM, or mcoplib."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..util import env_subset, redact, sha256_json
from .official_collector import run_official_collector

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

OFFICIAL_COLLECTOR_GATE = "METAX_PREFLIGHT_ENABLE_GPU"


def _same_observation(local: Any, official: Any) -> bool:
    if isinstance(local, list) and isinstance(official, list):
        return {
            str(item).strip().casefold() for item in local
        } == {
            str(item).strip().casefold() for item in official
        }
    return str(local).strip() == str(official).strip()


def _same_vllm_metax_version(local: Any, official: Any) -> bool:
    """Compare release/Git identity while other build facts stay separate."""

    def identity(value: Any) -> tuple[str, str] | None:
        text = str(value).strip()
        release = re.match(r"^(\d+(?:\.\d+){2,})", text)
        git_sha = re.search(
            r"(?:\+g|git\s+sha\s*:\s*)([0-9a-f]{6,40})",
            text,
            flags=re.IGNORECASE,
        )
        if release is None or git_sha is None:
            return None
        return release.group(1), git_sha.group(1).lower()

    local_identity = identity(local)
    official_identity = identity(official)
    if local_identity is not None and official_identity is not None:
        return local_identity == official_identity
    return _same_observation(local, official)


def _reconcile_observation(
    *,
    local: Any,
    official: Any,
    apply_official: Any,
    equivalent: Callable[[Any, Any], bool] = _same_observation,
) -> dict[str, Any]:
    local_missing = local is None or local == "" or local == []
    official_missing = official is None or official == "" or official == []
    if official_missing:
        state = "UNAVAILABLE" if local_missing else "LOCAL_ONLY"
    elif local_missing:
        apply_official(official)
        state = "FILLED_FROM_OFFICIAL"
    elif equivalent(local, official):
        state = "MATCH"
    else:
        state = "MISMATCH"
    return {
        "state": state,
        "local": local,
        "official": official,
    }


def _reconcile_official_collector(
    collector: dict[str, Any],
    *,
    packages: dict[str, str | None],
    maca: dict[str, str | None],
    hardware: dict[str, Any],
) -> None:
    """Cross-check the official facts and fill only facts missing locally."""

    if collector.get("status") != "COMPLETED":
        collector["verification"] = {}
        return
    facts = collector.get("facts")
    if not isinstance(facts, dict):
        collector["verification"] = {}
        return

    verification: dict[str, dict[str, Any]] = {}
    software_fields = {
        "torch": "torch_version",
        "vllm": "vllm_version",
        "vllm_metax": "vllm_metax_version",
    }
    for local_name, official_name in software_fields.items():
        verification[f"software.{local_name}"] = _reconcile_observation(
            local=packages.get(local_name),
            official=facts.get(official_name),
            apply_official=lambda value, name=local_name: packages.__setitem__(
                name, str(value)
            ),
            equivalent=(
                _same_vllm_metax_version
                if local_name == "vllm_metax"
                else _same_observation
            ),
        )

    verification["hardware.driver_version"] = _reconcile_observation(
        local=hardware.get("driver_version"),
        official=facts.get("driver_version"),
        apply_official=lambda value: hardware.__setitem__(
            "driver_version", str(value)
        ),
    )
    local_maca = hardware.get("maca_version") or maca.get("version")

    def apply_maca(value: Any) -> None:
        version = str(value)
        hardware["maca_version"] = version
        if not maca.get("version"):
            maca["version"] = version
            maca["source"] = "vllm_collect_env"

    verification["hardware.maca_version"] = _reconcile_observation(
        local=local_maca,
        official=facts.get("maca_version"),
        apply_official=apply_maca,
    )
    verification["hardware.gpu_models"] = _reconcile_observation(
        local=hardware.get("gpu_models") or [],
        official=facts.get("gpu_models") or [],
        apply_official=lambda value: hardware.__setitem__(
            "gpu_models", [str(item) for item in value]
        ),
    )
    collector["verification"] = verification


def _distribution_version(candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def installed_package_versions() -> dict[str, str | None]:
    """Read installed distribution versions without importing their packages."""

    return {
        label: _distribution_version(candidates)
        for label, candidates in PACKAGE_NAMES.items()
    }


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

    packages = installed_package_versions()
    maca = _read_maca_version()
    hardware: dict[str, Any] = {
        "probe_requested": probe_hardware,
        "probe_executed": False,
        "mx_smi_path": shutil.which("mx-smi") if probe_hardware else None,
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
    if probe_hardware and os.environ.get(OFFICIAL_COLLECTOR_GATE) == "1":
        # vllm_collect_env imports torch/vLLM and invokes mx-smi internally.
        # Keep that work in a child process and only cross this boundary when
        # both the hardware request and the existing remote GPU gate are set.
        official_collector = run_official_collector()
        _reconcile_official_collector(
            official_collector,
            packages=packages,
            maca=maca,
            hardware=hardware,
        )
        result["official_collector"] = official_collector
    stable = {
        "software": packages,
        "maca_version": maca["version"],
        "driver_version": hardware.get("driver_version"),
        "gpu_models": hardware.get("gpu_models"),
        "gpu_memory_total_mib": hardware.get("gpu_memory_total_mib"),
    }
    result["fingerprint"] = sha256_json(stable)
    return result
