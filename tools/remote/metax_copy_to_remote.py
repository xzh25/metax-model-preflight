#!/usr/bin/env python3
"""Safely preview or copy local paths to a MetaX remote host."""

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


def _remote_directory_operand(target: str, remote_directory: str) -> str:
    if not remote_directory or any(
        character in remote_directory for character in "\r\n\0"
    ):
        raise ConfigurationError("remote directory is empty or contains a control character")
    suffix = "/" if remote_directory == "/" else f"{remote_directory.rstrip('/')}/"
    return f"{target}:{suffix}"


def _main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Preview or copy local paths to the remote host. "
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
    parser.add_argument("local", nargs="+", help="Existing local file or directory.")
    parser.add_argument("remote_dir", help="Destination directory on the remote host.")
    args = parser.parse_intermixed_args()

    local_paths: list[str] = []
    for raw_path in args.local:
        path = Path(raw_path).expanduser().resolve()
        if not path.exists():
            raise ConfigurationError(f"local source does not exist: {path}")
        if path.is_dir() and not args.recursive:
            raise ConfigurationError(
                f"local source is a directory; add --recursive: {path}"
            )
        local_paths.append(str(path))

    connection = resolve_connection(args)
    settings = resolve_settings(args)
    destination = _remote_directory_operand(connection.target, args.remote_dir)
    argv = build_scp_argv(
        connection,
        settings,
        [*local_paths, destination],
        legacy=args.legacy_scp,
        preserve=args.preserve,
        recursive=args.recursive,
    )
    return run_or_preview(
        argv,
        connection=connection,
        settings=settings,
        operation="copy to remote",
    )


if __name__ == "__main__":
    raise SystemExit(guarded_main(_main))
