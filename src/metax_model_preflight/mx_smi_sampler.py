"""Gate-protected ``mx-smi`` sampler for the A/B benchmark protocol."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any

GPU_GATE = "METAX_PREFLIGHT_ENABLE_GPU"

_MEMORY = re.compile(
    r"(?P<used>\d+(?:\.\d+)?)\s*(?:MiB)?\s*/\s*"
    r"(?P<total>\d+(?:\.\d+)?)\s*MiB",
    re.IGNORECASE,
)
_UTILIZATION = re.compile(r"(?P<util>\d+(?:\.\d+)?)\s*%")


class MxSmiSamplerError(RuntimeError):
    """A safe sampler failure that never embeds raw command output."""


def _json_number(value: float) -> int | float:
    return int(value) if value.is_integer() else value


def parse_mx_smi_summary(text: str) -> dict[str, list[int | float]]:
    """Parse ordered per-device memory and utilization from summary rows.

    Memory totals are parsed and validated even though the benchmark sampler
    protocol only consumes used memory and utilization.
    """

    used_values: list[int | float] = []
    utilization_values: list[int | float] = []
    for line in text.splitlines():
        memory = _MEMORY.search(line)
        if memory is not None:
            used = float(memory.group("used"))
            total = float(memory.group("total"))
            if total <= 0 or used < 0 or used > total:
                raise MxSmiSamplerError(
                    "mx-smi summary contains invalid memory values"
                )
            used_values.append(_json_number(used))

        utilization = _UTILIZATION.search(line)
        if utilization is not None:
            percent = float(utilization.group("util"))
            if percent < 0 or percent > 100:
                raise MxSmiSamplerError(
                    "mx-smi summary contains invalid utilization values"
                )
            utilization_values.append(_json_number(percent))

    if not used_values or not utilization_values:
        raise MxSmiSamplerError(
            "mx-smi summary format was not recognized"
        )
    if len(used_values) != len(utilization_values):
        raise MxSmiSamplerError(
            "mx-smi summary device memory/utilization counts do not match"
        )
    return {
        "memory_used_mib": used_values,
        "gpu_utilization_percent": utilization_values,
    }


def sample_mx_smi(
    *,
    executable: str = "mx-smi",
    timeout_seconds: float = 5.0,
    environment: Mapping[str, str] | None = None,
) -> dict[str, list[int | float]]:
    """Run one gated sample and return only the benchmark JSON payload."""

    selected_environment = dict(environment or os.environ)
    if selected_environment.get(GPU_GATE) != "1":
        raise PermissionError(
            f"mx-smi sampling is locked because {GPU_GATE}=1 is not set"
        )
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    try:
        completed = subprocess.run(
            [executable],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env={**selected_environment, "LC_ALL": "C"},
        )
    except FileNotFoundError as exc:
        raise MxSmiSamplerError("mx-smi executable was not found") from exc
    except subprocess.TimeoutExpired as exc:
        raise MxSmiSamplerError("mx-smi sampling timed out") from exc
    if completed.returncode != 0:
        raise MxSmiSamplerError(
            f"mx-smi sampling exited with code {completed.returncode}"
        )
    return parse_mx_smi_summary(completed.stdout)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Emit one gate-protected mx-smi sample as benchmark JSON"
    )
    parser.add_argument("--mx-smi", default="mx-smi", dest="executable")
    parser.add_argument("--timeout", type=float, default=5.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        payload: dict[str, Any] = sample_mx_smi(
            executable=args.executable,
            timeout_seconds=args.timeout,
        )
    except PermissionError as exc:
        print(f"mx-smi sampler: {exc}", file=sys.stderr)
        return 77
    except (MxSmiSamplerError, ValueError) as exc:
        print(f"mx-smi sampler: {exc}", file=sys.stderr)
        return 65
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
