#!/usr/bin/env python3
"""Safely preview or copy paths from a MetaX remote host."""

from __future__ import annotations

import argparse
from pathlib import Path

from remote_transport import (
    ConfigurationError,
    add_transport_arguments,
    build_scp_argv,
    guarded_main,
    resolve_connection,
    resolve_settings,
    run_or_preview,
)


def _remote_operand(target: str, remote_path: str) -> str:
    if not remote_path or any(character in remote_path for character in "\r\n\0"):
        raise ConfigurationError("remote path is empty or contains a control character")
    return f"{target}:{remote_path}"


def _main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Preview or copy remote paths to a local directory. "
            "No network operation occurs without --execute."
        )
    )
    add_transport_arguments(parser, default_timeout=600)
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Copy directories recursively.",
    )
    parser.add_argument(
        "--preserve",
        action="store_true",
        help="Preserve source modification times and modes.",
    )
    parser.add_argument(
        "--legacy-scp",
        action="store_true",
        help="Use the legacy SCP protocol (-O); prefer the default SFTP transport.",
    )
    parser.add_argument("remote", nargs="+", help="Path on the remote host.")
    parser.add_argument("local_dir", help="Existing or new local destination directory.")
    args = parser.parse_intermixed_args()

    connection = resolve_connection(args)
    settings = resolve_settings(args)
    local_directory = Path(args.local_dir).expanduser().resolve()
    if local_directory.exists() and not local_directory.is_dir():
        raise ConfigurationError(
            f"local destination exists but is not a directory: {local_directory}"
        )
    if settings.execute:
        try:
            local_directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ConfigurationError(
                f"cannot create local destination {local_directory}: {exc}"
            ) from exc

    sources = [_remote_operand(connection.target, path) for path in args.remote]
    argv = build_scp_argv(
        connection,
        settings,
        [*sources, str(local_directory)],
        legacy=args.legacy_scp,
        preserve=args.preserve,
        recursive=args.recursive,
    )
    return run_or_preview(
        argv,
        connection=connection,
        settings=settings,
        operation="copy from remote",
    )


if __name__ == "__main__":
    raise SystemExit(guarded_main(_main))
