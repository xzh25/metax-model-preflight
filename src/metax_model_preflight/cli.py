"""Command-line entry point for ``metax-model-preflight``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .errors import PreflightError
from .evaluation import evaluate_cases
from .linting import LintOptions, render_lint_text, run_lint
from .metax.capabilities import load_capabilities
from .metax.environment import collect_environment
from .models import Status
from .pipeline import DoctorOptions, new_report_id, run_doctor
from .reporting.support import export_support_bundle
from .reporting.text import render_text_report
from .reporting.validity import check_report_validity

EXIT_CODES = {
    Status.PASS: 0,
    Status.FAIL: 2,
    Status.UNKNOWN: 3,
}
LINT_EXIT_CODES = {
    Status.PASS: 0,
    Status.FAIL: 1,
    Status.UNKNOWN: 3,
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metax-model-preflight",
        description="MetaX GPTQ/AWQ checkpoint lint and support evidence",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser(
        "doctor",
        help="run the advanced evidence workflow (static, environment, optional runtime)",
    )
    doctor.add_argument("model", help="model directory, org/repo, or Hugging Face URL")
    doctor.add_argument("--revision", help="Hugging Face revision to pin")
    doctor.add_argument(
        "--allow-download",
        action="store_true",
        help="allow huggingface_hub to download a missing snapshot",
    )
    doctor.add_argument(
        "--capabilities",
        type=Path,
        help="reviewed MetaX capability manifest (JSON)",
    )
    doctor.add_argument(
        "--output-dir",
        type=Path,
        help="evidence directory (default: evidence/<run-id>)",
    )
    doctor.add_argument(
        "--probe-hardware",
        action="store_true",
        help="execute mx-smi; omitted in the default CPU-safe mode",
    )
    doctor.add_argument(
        "--run-runtime",
        action="store_true",
        help="run isolated C500 init/load/prefill/decode (requires explicit env gate)",
    )
    doctor.add_argument("--tensor-parallel-size", type=int, default=1)
    doctor.add_argument("--max-model-len", type=int, default=256)
    doctor.add_argument("--runtime-timeout", type=int, default=1800, metavar="SECONDS")
    doctor.add_argument(
        "--json",
        action="store_true",
        help="print the final JSON report instead of the text view",
    )

    lint = commands.add_parser(
        "lint",
        help="run CPU-safe GPTQ/AWQ checkpoint static lint only",
    )
    lint.add_argument("model", help="model directory, org/repo, or Hugging Face URL")
    lint.add_argument("--revision", help="Hugging Face revision to pin")
    lint.add_argument(
        "--allow-download",
        action="store_true",
        help="allow huggingface_hub to download a missing snapshot",
    )
    lint.add_argument("--tensor-parallel-size", type=int, default=1)
    lint.add_argument(
        "--target-vllm-version",
        help=(
            "exact target vLLM version; otherwise installed distribution metadata "
            "is observed without importing vLLM"
        ),
    )
    lint.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="stdout format (default: text)",
    )

    env = commands.add_parser("env", help="collect CPU-safe MetaX environment facts")
    env.add_argument(
        "--probe-hardware",
        action="store_true",
        help="execute mx-smi (never implied)",
    )

    capability = commands.add_parser(
        "capabilities", help="validate and display a capability manifest"
    )
    capability.add_argument("path", type=Path)

    check = commands.add_parser(
        "check-report",
        help="check whether a prior report is VALID, STALE, or UNKNOWN",
    )
    check.add_argument("report", type=Path)
    check.add_argument("--model", type=Path, help="override the stored local model path")
    check.add_argument("--capabilities", type=Path)
    check.add_argument("--probe-hardware", action="store_true")

    evaluate = commands.add_parser(
        "evaluate-cases",
        help="measure the committed failure-recall and false-block case slice",
    )
    evaluate.add_argument(
        "--cases-dir",
        type=Path,
        default=Path("cases"),
        help="regression case root (default: ./cases)",
    )
    evaluate.add_argument(
        "--artifacts-dir",
        type=Path,
        help="root containing the externally retained case artifacts",
    )
    evaluate.add_argument(
        "--build-revision",
        help="require known-good reports to come from this Git revision",
    )

    support = commands.add_parser(
        "export-support",
        help="derive a shareable, sanitized bundle from an existing evidence report",
    )
    support.add_argument(
        "source",
        type=Path,
        help="source report.json or evidence directory",
    )
    support.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="new destination directory; an existing path is never overwritten",
    )
    return parser


def _doctor(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.tensor_parallel_size < 1:
        parser.error("--tensor-parallel-size must be at least 1")
    if args.max_model_len < 2:
        parser.error("--max-model-len must be at least 2")
    if args.runtime_timeout < 1:
        parser.error("--runtime-timeout must be positive")
    if args.run_runtime and not args.probe_hardware:
        parser.error("--run-runtime requires --probe-hardware")
    run_id = new_report_id()
    output_dir = args.output_dir or Path("evidence") / run_id
    result = run_doctor(
        DoctorOptions(
            model=args.model,
            output_dir=output_dir,
            revision=args.revision,
            allow_download=args.allow_download,
            capability_path=args.capabilities,
            probe_hardware=args.probe_hardware,
            run_runtime=args.run_runtime,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            runtime_timeout_seconds=args.runtime_timeout,
        )
    )
    if args.json:
        print(
            json.dumps(
                result.report,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
    else:
        print(render_text_report(result.report), end="")
        print(f"Evidence bundle: {result.evidence['directory']}")
    return EXIT_CODES[result.status]


def _lint(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.tensor_parallel_size < 1:
        parser.error("--tensor-parallel-size must be at least 1")
    result = run_lint(
        LintOptions(
            model=args.model,
            revision=args.revision,
            allow_download=args.allow_download,
            tensor_parallel_size=args.tensor_parallel_size,
            target_vllm_version=args.target_vllm_version,
        )
    )
    if args.format == "json":
        print(
            json.dumps(
                result.report,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
    else:
        print(render_lint_text(result.report), end="")
    return LINT_EXIT_CODES[result.status]


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            return _doctor(args, parser)
        if args.command == "lint":
            return _lint(args, parser)
        if args.command == "env":
            print(
                json.dumps(
                    collect_environment(probe_hardware=args.probe_hardware),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return 0
        if args.command == "capabilities":
            profile = load_capabilities(args.path)
            print(
                json.dumps(
                    profile.public_dict(),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return 0
        if args.command == "check-report":
            result = check_report_validity(
                args.report,
                model_root=args.model,
                capability_path=args.capabilities,
                probe_hardware=args.probe_hardware,
            )
            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return {"VALID": 0, "STALE": 2, "UNKNOWN": 3}[result["status"]]
        if args.command == "evaluate-cases":
            result = evaluate_cases(
                args.cases_dir,
                artifact_root=args.artifacts_dir,
                expected_build_revision=args.build_revision,
            )
            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return 0 if result["meets_thresholds"] else 2
        if args.command == "export-support":
            result = export_support_bundle(args.source, args.output_dir)
            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return 0
    except (PreflightError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"metax-model-preflight: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 64
    except Exception as exc:
        print(
            f"metax-model-preflight: internal error: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 70
    return 64


if __name__ == "__main__":
    raise SystemExit(main())
