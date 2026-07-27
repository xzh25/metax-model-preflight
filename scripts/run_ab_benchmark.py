#!/usr/bin/env python3
"""Dry-run-by-default entry point for the remote C500 A/B benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare CPU-safe Route B lint with a direct eager vLLM startup. "
            "The default is a no-write dry run."
        )
    )
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--python", default=sys.executable, dest="python_executable")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--target-vllm-version",
        help=(
            "exact vLLM version whose packaged static contract lint should use; "
            "normally match the direct arm's installed vLLM"
        ),
    )
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=1800.0, metavar="SECONDS")
    parser.add_argument(
        "--sampler-command-json",
        help=(
            "JSON argv array for an external sampler; each call must print one "
            "JSON object as documented in docs/ab-benchmark.md"
        ),
    )
    parser.add_argument("--sampler-interval", type=float, default=1.0)
    parser.add_argument(
        "--order",
        choices=("preflight-first", "direct-first"),
        default="preflight-first",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help=(
            "actually launch both arms; also requires "
            "METAX_PREFLIGHT_ENABLE_GPU=1"
        ),
    )
    return parser


def _sampler_command(value: str | None) -> list[str] | None:
    if value is None:
        return None
    try:
        parsed: Any = json.loads(value)
    except ValueError as exc:
        raise ValueError("--sampler-command-json must be valid JSON") from exc
    if not isinstance(parsed, list) or not parsed or not all(
        isinstance(item, str) and item for item in parsed
    ):
        raise ValueError("--sampler-command-json must be a non-empty argv array")
    return parsed


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.tensor_parallel_size < 1:
        raise SystemExit("--tensor-parallel-size must be at least 1")
    if args.max_model_len < 2:
        raise SystemExit("--max-model-len must be at least 2")
    if args.timeout <= 0 or args.sampler_interval <= 0:
        raise SystemExit("timeout and sampler interval must be positive")

    # Keep the script runnable from a source checkout without installing it.
    project_root = Path(__file__).resolve().parents[1]
    source_root = project_root / "src"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    from metax_model_preflight.benchmark import (  # noqa: PLC0415
        build_default_arms,
        run_ab_benchmark,
    )

    output = args.output.expanduser()
    artifact_root = output.parent / f"{output.stem}-artifacts"
    arms = build_default_arms(
        python_executable=args.python_executable,
        model=args.model,
        artifact_root=artifact_root,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        target_vllm_version=args.target_vllm_version,
        preflight_first=args.order == "preflight-first",
    )
    try:
        sampler = _sampler_command(args.sampler_command_json)
        report = run_ab_benchmark(
            case_id=args.case_id,
            arms=arms,
            output_path=output,
            timeout_seconds=args.timeout,
            sampler_command=sampler,
            sampler_interval_seconds=args.sampler_interval,
            execute=args.execute,
            configuration={
                "model": args.model,
                "tensor_parallel_size": args.tensor_parallel_size,
                "max_model_len": args.max_model_len,
                "target_vllm_version": args.target_vllm_version,
                "direct_path": "vLLM LLM(..., enforce_eager=True)",
                "preflight_path": "Route B lint --format json (CPU-safe)",
            },
        )
    except (OSError, PermissionError, ValueError) as exc:
        print(f"benchmark: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 77 if isinstance(exc, PermissionError) else 64

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if not args.execute:
        print(
            "Dry run only. No command was launched and no output file was written.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
