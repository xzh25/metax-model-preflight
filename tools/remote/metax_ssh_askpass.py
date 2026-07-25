#!/usr/bin/env python3
"""Private SSH_ASKPASS entrypoint; do not invoke directly."""

from __future__ import annotations

import os
import sys

from remote_transport import (
    ConfigurationError,
    _ASKPASS_SECRET_ENV,
    password_for_askpass,
)


def main() -> int:
    try:
        password = password_for_askpass(os.environ.get(_ASKPASS_SECRET_ENV))
    except ConfigurationError:
        # Avoid echoing credential locations or file contents through SSH output.
        print("MetaX preflight askpass could not read the protected secret", file=sys.stderr)
        return 1
    sys.stdout.write(password)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

