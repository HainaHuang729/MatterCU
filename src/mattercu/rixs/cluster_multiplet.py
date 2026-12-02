"""Backward-compatibility re-export shim for `mattercu.quantum.cluster_multiplet` (Issue #7)."""

from __future__ import annotations

import importlib
from typing import Any

_TARGET_MODULE = "mattercu.quantum.cluster_multiplet"


def __getattr__(name: str) -> Any:
    mod = importlib.import_module(_TARGET_MODULE)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return dir(importlib.import_module(_TARGET_MODULE))
