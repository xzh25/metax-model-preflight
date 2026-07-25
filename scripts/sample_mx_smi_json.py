#!/usr/bin/env python3
"""Source-checkout wrapper for the gate-protected mx-smi JSON sampler."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    source_root = project_root / "src"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    from metax_model_preflight.mx_smi_sampler import main as sampler_main

    return sampler_main()


if __name__ == "__main__":
    raise SystemExit(main())
