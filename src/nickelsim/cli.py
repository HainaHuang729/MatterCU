"""Deprecated CLI shim redirecting legacy `nickelsim` CLI invocations to `mattercu`."""

from __future__ import annotations

import warnings

from mattercu.cli import main as _mattercu_main


def main(argv: list[str] | None = None) -> int:
    """Delegate legacy `nickelsim` CLI calls to `mattercu.cli.main` with DeprecationWarning."""
    warnings.warn(
        "The 'nickelsim' CLI is deprecated and will be removed in v1.0.0. Use 'mattercu' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _mattercu_main(argv=argv, prog="nickelsim")


if __name__ == "__main__":
    import sys

    sys.exit(main())
