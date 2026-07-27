"""C500-only worker for one prefill and one decode step.

This module is intentionally absent from all CPU import paths.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import time
import traceback
from contextlib import suppress
from importlib import metadata
from pathlib import Path
from typing import Any

from .protocol import REQUIRED_RUNTIME_PHASES, runtime_evidence_passes


def _write(path: Path, payload: dict[str, Any]) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_path, path)
        temporary_path.unlink()
        temporary_path = None
        with suppress(OSError):
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink()


def _distribution_versions() -> dict[str, Any]:
    distributions: dict[str, Any] = {}
    for distribution_name in ("vllm", "vllm-metax"):
        try:
            version = metadata.version(distribution_name)
        except metadata.PackageNotFoundError:
            distributions[distribution_name] = {
                "version": None,
                "available": False,
                "error": "distribution metadata was not found",
            }
        except Exception as exc:
            distributions[distribution_name] = {
                "version": None,
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        else:
            distributions[distribution_name] = {
                "version": version,
                "available": True,
                "error": None,
            }
    return {
        "source": "importlib.metadata",
        "distributions": distributions,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=256)
    return parser


def main() -> int:
    args = _parser().parse_args()
    payload: dict[str, Any] = {
        "status": "UNKNOWN",
        "last_completed_phase": "worker_started",
        "timings_ms": {},
        "runtime_versions": _distribution_versions(),
        "phases": {
            name: {"status": "UNKNOWN", "duration_ms": None}
            for name in REQUIRED_RUNTIME_PHASES
        },
        "worker": {
            "workload_completed": False,
            "completion_recorded": False,
            "cleanup": {
                "attempted": False,
                "completed": False,
                "method": "drop_python_references_then_process_exit",
            },
        },
    }
    if os.environ.get("METAX_PREFLIGHT_ENABLE_GPU") != "1":
        payload["error"] = "GPU runtime gate is not enabled"
        _write(args.result, payload)
        return 64

    llm: Any = None
    outputs: Any = None
    token_ids: Any = None
    try:
        started = time.monotonic()
        from vllm import LLM, SamplingParams

        payload["timings_ms"]["imports"] = int((time.monotonic() - started) * 1000)
        payload["last_completed_phase"] = "imports"

        started = time.monotonic()
        llm = LLM(
            model=args.model,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            trust_remote_code=False,
            enforce_eager=True,
        )
        init_and_load_ms = int((time.monotonic() - started) * 1000)
        payload["timings_ms"]["init_and_load"] = init_and_load_ms
        payload["phases"]["initialization"] = {
            "status": "PASS",
            "duration_ms": None,
            "combined_timing": "init_and_load",
        }
        payload["phases"]["weight_load"] = {
            "status": "PASS",
            "duration_ms": None,
            "combined_timing": "init_and_load",
        }
        payload["last_completed_phase"] = "init_and_load"

        # Two generated tokens force a prompt prefill and at least one subsequent
        # decode iteration while keeping the validation workload minimal.
        params = SamplingParams(temperature=0.0, max_tokens=2)
        started = time.monotonic()
        outputs = llm.generate(["MetaX preflight."], params, use_tqdm=False)
        payload["timings_ms"]["prefill_and_decode"] = int(
            (time.monotonic() - started) * 1000
        )
        payload["last_completed_phase"] = "prefill_and_decode"
        token_ids = list(outputs[0].outputs[0].token_ids)
        if token_ids:
            payload["phases"]["prefill"] = {
                "status": "PASS",
                "duration_ms": None,
                "combined_timing": "prefill_and_decode",
            }
        if len(token_ids) < 2:
            raise RuntimeError(
                f"minimal generation returned {len(token_ids)} token(s), expected at least 2"
            )
        payload["phases"]["decode"] = {
            "status": "PASS",
            "duration_ms": None,
            "combined_timing": "prefill_and_decode",
        }
        payload["generated_token_count"] = len(token_ids)
        payload["worker"]["workload_completed"] = True
    except BaseException as exc:
        payload["error_type"] = type(exc).__name__
        payload["error"] = str(exc)
        payload["traceback"] = traceback.format_exc(limit=40)
    finally:
        cleanup = payload["worker"]["cleanup"]
        cleanup["attempted"] = True
        try:
            # The subprocess boundary is the authoritative accelerator cleanup
            # boundary.  Before returning, drop all worker-owned references and
            # force Python finalizers; the parent separately records clean exit.
            token_ids = None
            outputs = None
            llm = None
            cleanup["gc_collected_objects"] = gc.collect()
            cleanup["completed"] = True
            if payload["worker"]["workload_completed"]:
                payload["last_completed_phase"] = "cleanup"
        except BaseException as exc:
            cleanup["error_type"] = type(exc).__name__
            cleanup["error"] = str(exc)
            if "error" not in payload:
                payload["error_type"] = type(exc).__name__
                payload["error"] = f"worker cleanup failed: {exc}"
        payload["worker"]["completion_recorded"] = True

    # Set a candidate PASS only after cleanup, then validate the full worker
    # protocol.  Any missing phase or lifecycle marker is conservatively UNKNOWN.
    payload["status"] = "PASS"
    if not runtime_evidence_passes(payload, require_runner=False):
        payload["status"] = "UNKNOWN"
    _write(args.result, payload)
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
