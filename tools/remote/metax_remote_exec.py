#!/usr/bin/env python3
"""Safely preview or run one command on a MetaX remote host."""

from __future__ import annotations

import argparse

from remote_transport import (
    add_transport_arguments,
    build_ssh_argv,
    enforce_phase,
    guarded_main,
    remote_command_from_tokens,
    resolve_connection,
    resolve_settings,
    run_or_preview,
)


def _main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Preview or execute a remote command. CPU phase is the default; "
            "network access is disabled unless --execute is present."
        )
    )
    add_transport_arguments(parser, default_timeout=120)
    parser.add_argument(
        "--phase",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Execution phase (default: cpu).",
    )
    parser.add_argument(
        "--unlock-gpu",
        action="store_true",
        help="Explicitly unlock GPU-phase commands; requires --phase gpu.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Remote command after '--'; use '-' to read it from stdin (default: pwd).",
    )
    args = parser.parse_args()

    remote_command = remote_command_from_tokens(args.command)
    enforce_phase(remote_command, args.phase, args.unlock_gpu)
    connection = resolve_connection(args)
    settings = resolve_settings(args)
    argv = build_ssh_argv(connection, settings, remote_command)
    return run_or_preview(
        argv,
        connection=connection,
        settings=settings,
        operation=f"remote command ({args.phase} phase)",
    )


if __name__ == "__main__":
    raise SystemExit(guarded_main(_main))

