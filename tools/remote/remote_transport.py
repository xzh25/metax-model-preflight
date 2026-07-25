#!/usr/bin/env python3
"""Shared, conservative SSH/SCP transport helpers.

The public scripts in this directory are intentionally dry-run by default.
Authentication passwords are read by an SSH_ASKPASS helper and are never put
in argv, the process environment, or preview output.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


SECRET_FILE_ENV = "METAX_PREFLIGHT_SECRET_FILE"
SSH_COMMAND_ENV = "METAX_PREFLIGHT_SSH_COMMAND"
KNOWN_HOSTS_ENV = "METAX_PREFLIGHT_KNOWN_HOSTS_FILE"
_ASKPASS_SECRET_ENV = "METAX_PREFLIGHT_ASKPASS_SECRET_FILE"
_ASKPASS_PATH = Path(__file__).with_name("metax_ssh_askpass.py")

_PROTECTED_SSH_OPTIONS = {
    "batchmode",
    "connecttimeout",
    "controlmaster",
    "controlpath",
    "controlpersist",
    "dynamicforward",
    "globalknownhostsfile",
    "include",
    "knownhostscommand",
    "localforward",
    "numberofpasswordprompts",
    "remotecommand",
    "remoteforward",
    "serveralivecountmax",
    "serveraliveinterval",
    "stdioforward",
    "stricthostkeychecking",
    "tunnel",
    "tunneldevice",
    "userknownhostsfile",
}
_SSH_OPTIONS_WITH_VALUES = {"-i", "-J", "-l", "-o", "-p"}
_SSH_FLAGS = {"-4", "-6", "-C", "-q"}
_GPU_COMMAND_PATTERNS = (
    (
        re.compile(r"(?<![\w-])(?:mx-smi|mxc-smi|mx-smi-cli)(?![\w-])", re.I),
        "MetaX GPU management command",
    ),
    (
        re.compile(r"\btorch\s*\.\s*cuda\b", re.I),
        "torch.cuda access",
    ),
    (
        re.compile(r"(?:^|[;&|]\s*|\s)vllm\s+serve(?:\s|$)", re.I),
        "vLLM model server startup",
    ),
    (
        re.compile(r"\bpython(?:3(?:\.\d+)?)?\s+-m\s+vllm(?:\s|\.|$)", re.I),
        "vLLM module execution",
    ),
    (
        re.compile(r"\b(?:from|import)\s+vllm\b", re.I),
        "vLLM import/model loading",
    ),
    (
        re.compile(r"\b__import__\s*\(\s*['\"]vllm(?:[.'\"])", re.I),
        "dynamic vLLM import/model loading",
    ),
)


class ConfigurationError(ValueError):
    """A user-correctable local configuration error."""


@dataclass(frozen=True)
class SecretBundle:
    """Values loaded from one protected secret file."""

    path: Path | None = None
    ssh_command: str | None = None
    password: str | None = None


@dataclass(frozen=True)
class Connection:
    """Normalized connection declaration usable by both ssh and scp."""

    ssh_executable: str
    target: str
    options: tuple[str, ...]
    password_secret_file: Path | None

    @property
    def uses_password(self) -> bool:
        return self.password_secret_file is not None


@dataclass(frozen=True)
class TransportSettings:
    """Connection policy shared by remote execution and copies."""

    known_hosts_file: Path
    connect_timeout: int
    command_timeout: float
    execute: bool


def _error(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


def _clean_env(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def _positive_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def add_transport_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_timeout: float,
) -> None:
    """Add the common connection and safety arguments to a parser."""

    parser.add_argument(
        "--secret-file",
        metavar="PATH",
        help=(
            f"Protected credential file; overrides ${SECRET_FILE_ENV}. "
            "The file must not be accessible by group/other users."
        ),
    )
    parser.add_argument(
        "--ssh-command",
        metavar="COMMAND",
        help=(
            f"Base SSH command such as 'ssh -p 2222 root@host'; overrides "
            f"${SSH_COMMAND_ENV} and any command in --secret-file."
        ),
    )
    parser.add_argument(
        "--known-hosts-file",
        metavar="PATH",
        help=(
            f"Host-key database; overrides ${KNOWN_HOSTS_ENV}. "
            "Default: ~/.ssh/known_hosts."
        ),
    )
    parser.add_argument(
        "--connect-timeout",
        type=_positive_int,
        default=15,
        metavar="SECONDS",
        help="SSH connection timeout (default: 15).",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=default_timeout,
        metavar="SECONDS",
        help=f"Overall command timeout (default: {default_timeout:g}).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform the network operation. Without this flag, only preview argv.",
    )


def _check_secret_permissions(path: Path) -> None:
    try:
        metadata = path.stat()
    except FileNotFoundError as exc:
        raise ConfigurationError(f"secret file does not exist: {path}") from exc
    except OSError as exc:
        raise ConfigurationError(f"cannot stat secret file {path}: {exc}") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise ConfigurationError(f"secret file is not a regular file: {path}")
    if stat.S_IMODE(metadata.st_mode) & 0o077:
        raise ConfigurationError(
            f"secret file permissions are too open: {path}; run chmod 600 on it"
        )
    if metadata.st_size > 64 * 1024:
        raise ConfigurationError(f"secret file is unexpectedly large: {path}")


def _is_ssh_line(value: str) -> bool:
    first_word = value.split(None, 1)[0] if value.split(None, 1) else ""
    if Path(first_word).name != "ssh":
        return False
    try:
        words = shlex.split(value)
    except ValueError as exc:
        raise ConfigurationError(f"invalid shell quoting in secret file: {exc}") from exc
    return bool(words) and Path(words[0]).name == "ssh"


def _has_forwarding_option(command: str) -> bool:
    try:
        words = shlex.split(command)
    except ValueError:
        return True
    return any(
        word in {"-D", "-L", "-R"} or word.startswith(("-D", "-L", "-R"))
        for word in words[1:]
    )


def load_secret_file(raw_path: str | os.PathLike[str] | None) -> SecretBundle:
    """Load explicit or legacy secret-file syntax without logging its values."""

    if raw_path is None:
        return SecretBundle()
    path = Path(raw_path).expanduser().resolve()
    _check_secret_permissions(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ConfigurationError(f"secret file is not valid UTF-8: {path}") from exc
    except OSError as exc:
        raise ConfigurationError(f"cannot read secret file {path}: {exc}") from exc

    explicit_commands: list[str] = []
    legacy_commands: list[str] = []
    explicit_passwords: list[str] = []
    legacy_passwords: list[str] = []

    for raw_line in lines:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if raw_line.startswith("SSH_COMMAND="):
            value = raw_line[len("SSH_COMMAND=") :].strip()
            if not value:
                raise ConfigurationError("SSH_COMMAND in secret file is empty")
            explicit_commands.append(value)
            continue
        if raw_line.startswith("PASSWORD="):
            value = raw_line[len("PASSWORD=") :]
            if not value:
                raise ConfigurationError("PASSWORD in secret file is empty")
            explicit_passwords.append(value)
            continue

        value = raw_line.strip()
        if _is_ssh_line(value):
            legacy_commands.append(value)
        else:
            legacy_passwords.append(value)

    if len(explicit_commands) > 1:
        raise ConfigurationError("secret file contains more than one SSH_COMMAND")
    if explicit_commands and legacy_commands:
        raise ConfigurationError(
            "secret file mixes SSH_COMMAND= with legacy ssh command lines"
        )
    if len(explicit_passwords) > 1:
        raise ConfigurationError("secret file contains more than one PASSWORD")
    if explicit_passwords and legacy_passwords:
        raise ConfigurationError("secret file mixes PASSWORD= with a legacy password line")
    if len(legacy_passwords) > 1:
        raise ConfigurationError("secret file contains more than one legacy password line")

    ssh_command = explicit_commands[0] if explicit_commands else None
    if ssh_command is None and legacy_commands:
        non_forwarding = [
            command
            for command in legacy_commands
            if not _has_forwarding_option(command)
        ]
        if len(non_forwarding) != 1:
            raise ConfigurationError(
                "secret file must contain exactly one non-forwarding ssh command"
            )
        ssh_command = non_forwarding[0]

    password = explicit_passwords[0] if explicit_passwords else None
    if password is None and legacy_passwords:
        password = legacy_passwords[0]

    if ssh_command is None and password is None:
        raise ConfigurationError(f"secret file has no usable values: {path}")
    return SecretBundle(path=path, ssh_command=ssh_command, password=password)


def _protected_option(value: str) -> bool:
    key = value.lstrip().split("=", 1)[0].split(None, 1)[0].casefold()
    return key in _PROTECTED_SSH_OPTIONS


def _normalize_ssh_command(command: str) -> tuple[str, tuple[str, ...], str]:
    try:
        words = shlex.split(command)
    except ValueError as exc:
        raise ConfigurationError(f"invalid --ssh-command quoting: {exc}") from exc
    if not words:
        raise ConfigurationError("--ssh-command is empty")
    if Path(words[0]).name != "ssh":
        raise ConfigurationError("--ssh-command must start with the OpenSSH ssh program")

    executable = words[0]
    normalized: list[str] = []
    target: str | None = None
    index = 1
    while index < len(words):
        token = words[index]
        if token == "--":
            if target is not None:
                raise ConfigurationError(
                    "--ssh-command contains unexpected data after its target"
                )
            index += 1
            if index >= len(words):
                raise ConfigurationError("--ssh-command has '--' but no target")
            target = words[index]
            index += 1
            continue
        if not token.startswith("-") or token == "-":
            if target is not None:
                raise ConfigurationError(
                    "--ssh-command must contain connection options and one target only; "
                    "put the remote command after '--' in metax_remote_exec.py"
                )
            target = token
            index += 1
            continue
        if token == "-F" or token.startswith("-F"):
            raise ConfigurationError(
                "-F is managed by this tool and cannot appear in --ssh-command"
            )
        if token in _SSH_FLAGS or re.fullmatch(r"-v{1,3}", token):
            normalized.append(token)
            index += 1
            continue

        option = token[:2]
        if option not in _SSH_OPTIONS_WITH_VALUES:
            raise ConfigurationError(
                f"unsupported SSH option in connection declaration: {token}"
            )
        if token == option:
            index += 1
            if index >= len(words):
                raise ConfigurationError(f"SSH option {option} requires a value")
            value = words[index]
        else:
            value = token[2:]
        if not value:
            raise ConfigurationError(f"SSH option {option} has an empty value")

        if option == "-o":
            if _protected_option(value):
                raise ConfigurationError(
                    f"SSH option is managed by this tool and cannot be overridden: {value}"
                )
            normalized.extend(("-o", value))
        elif option == "-p":
            normalized.extend(("-o", f"Port={value}"))
        elif option == "-l":
            normalized.extend(("-o", f"User={value}"))
        else:
            normalized.extend((option, value))
        index += 1

    if target is None:
        raise ConfigurationError("--ssh-command does not contain a host target")
    if target.startswith("-") or any(character in target for character in "\r\n\0"):
        raise ConfigurationError(f"invalid SSH target: {target!r}")
    return executable, tuple(normalized), target


def resolve_connection(args: argparse.Namespace) -> Connection:
    """Resolve CLI, environment, and secret-file values with explicit precedence."""

    secret_path = args.secret_file or _clean_env(SECRET_FILE_ENV)
    bundle = load_secret_file(secret_path)
    ssh_command = (
        args.ssh_command
        or _clean_env(SSH_COMMAND_ENV)
        or bundle.ssh_command
    )
    if ssh_command is None:
        raise ConfigurationError(
            "no SSH connection declared; use --ssh-command, "
            f"${SSH_COMMAND_ENV}, or SSH_COMMAND= in --secret-file"
        )
    executable, options, target = _normalize_ssh_command(ssh_command)
    password_file = bundle.path if bundle.password is not None else None
    return Connection(
        ssh_executable=executable,
        target=target,
        options=options,
        password_secret_file=password_file,
    )


def resolve_settings(args: argparse.Namespace) -> TransportSettings:
    raw_known_hosts = (
        args.known_hosts_file
        or _clean_env(KNOWN_HOSTS_ENV)
        or "~/.ssh/known_hosts"
    )
    known_hosts = Path(raw_known_hosts).expanduser().resolve()
    if any(character in str(known_hosts) for character in "\r\n\0"):
        raise ConfigurationError("known-hosts path contains an invalid character")
    return TransportSettings(
        known_hosts_file=known_hosts,
        connect_timeout=args.connect_timeout,
        command_timeout=args.timeout,
        execute=args.execute,
    )


def _connection_options(
    connection: Connection,
    settings: TransportSettings,
) -> list[str]:
    return [
        "-F",
        "/dev/null",
        "-o",
        f"ConnectTimeout={settings.connect_timeout}",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=2",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"UserKnownHostsFile={settings.known_hosts_file}",
        "-o",
        "GlobalKnownHostsFile=/dev/null",
        "-o",
        f"BatchMode={'no' if connection.uses_password else 'yes'}",
        "-o",
        "NumberOfPasswordPrompts=1",
        *connection.options,
    ]


def build_ssh_argv(
    connection: Connection,
    settings: TransportSettings,
    remote_command: str,
) -> list[str]:
    return [
        connection.ssh_executable,
        *_connection_options(connection, settings),
        connection.target,
        remote_command,
    ]


def build_scp_argv(
    connection: Connection,
    settings: TransportSettings,
    operands: Sequence[str],
    *,
    legacy: bool,
    preserve: bool,
    recursive: bool,
) -> list[str]:
    flags: list[str] = []
    if legacy:
        flags.append("-O")
    if preserve:
        flags.append("-p")
    if recursive:
        flags.append("-r")
    return [
        "scp",
        "-S",
        connection.ssh_executable,
        *_connection_options(connection, settings),
        *flags,
        *operands,
    ]


def _subprocess_environment(connection: Connection) -> dict[str, str]:
    environment = os.environ.copy()
    for name in (
        "SSH_ASKPASS",
        "SSH_ASKPASS_REQUIRE",
        _ASKPASS_SECRET_ENV,
    ):
        environment.pop(name, None)
    if connection.uses_password:
        if not _ASKPASS_PATH.is_file() or not os.access(_ASKPASS_PATH, os.X_OK):
            raise ConfigurationError(
                f"SSH askpass helper is missing or not executable: {_ASKPASS_PATH}"
            )
        environment.update(
            {
                "DISPLAY": "metax-model-preflight-askpass:0",
                "SSH_ASKPASS": str(_ASKPASS_PATH),
                "SSH_ASKPASS_REQUIRE": "force",
                _ASKPASS_SECRET_ENV: str(connection.password_secret_file),
            }
        )
    return environment


def run_or_preview(
    argv: Sequence[str],
    *,
    connection: Connection,
    settings: TransportSettings,
    operation: str,
) -> int:
    """Preview argv or run it with a hard timeout and process-group cleanup."""

    print(
        f"{'EXECUTE' if settings.execute else 'DRY-RUN'} "
        f"{operation}: {shlex.join(argv)}",
        flush=True,
    )
    if not settings.execute:
        return 0
    if shutil.which(argv[0]) is None:
        _error(f"required executable is not available: {argv[0]}")
        return 127
    if Path(argv[0]).name == "scp" and shutil.which(connection.ssh_executable) is None:
        _error(
            "SSH executable declared for scp is not available: "
            f"{connection.ssh_executable}"
        )
        return 127
    try:
        environment = _subprocess_environment(connection)
    except ConfigurationError as exc:
        _error(str(exc))
        return 2

    try:
        process = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            env=environment,
            start_new_session=True,
        )
    except OSError as exc:
        _error(f"cannot start {operation}: {exc}")
        return 127

    try:
        return_code = process.wait(timeout=settings.command_timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        _error(
            f"{operation} timed out after {settings.command_timeout:g} seconds "
            "and was terminated"
        )
        return 124

    if return_code != 0:
        if return_code < 0:
            _error(f"{operation} was terminated by signal {-return_code}")
        else:
            _error(f"{operation} exited with status {return_code}")
    return return_code


def remote_command_from_tokens(tokens: Sequence[str]) -> str:
    command_tokens = list(tokens)
    if command_tokens and command_tokens[0] == "--":
        command_tokens.pop(0)
    if command_tokens == ["-"]:
        command = sys.stdin.read().strip()
    elif not command_tokens:
        command = "pwd"
    elif len(command_tokens) == 1:
        command = command_tokens[0]
    else:
        command = shlex.join(command_tokens)
    if not command:
        raise ConfigurationError("remote command is empty")
    if "\0" in command:
        raise ConfigurationError("remote command contains a NUL byte")
    return command


def enforce_phase(command: str, phase: str, unlock_gpu: bool) -> None:
    """Keep the CPU phase GPU-cold and require an explicit GPU unlock."""

    if phase == "gpu":
        if not unlock_gpu:
            raise ConfigurationError(
                "GPU phase is locked; add --unlock-gpu only after the user confirms "
                "that the C500 GPUs are available"
            )
        return
    if unlock_gpu:
        raise ConfigurationError("--unlock-gpu requires --phase gpu")
    for pattern, description in _GPU_COMMAND_PATTERNS:
        if pattern.search(command):
            raise ConfigurationError(
                f"CPU phase rejected {description}; wait for GPU availability, then "
                "use --phase gpu --unlock-gpu"
            )


def guarded_main(function: Callable[[], int]) -> int:
    """Convert local configuration errors into stable CLI diagnostics."""

    try:
        return function()
    except ConfigurationError as exc:
        _error(str(exc))
        return 2


def password_for_askpass(raw_path: str | None) -> str:
    """Read the password for the private askpass entrypoint."""

    if raw_path is None:
        raise ConfigurationError("askpass secret path is missing")
    bundle = load_secret_file(raw_path)
    if bundle.password is None:
        raise ConfigurationError("secret file contains no password")
    return bundle.password
