"""Backward-compatibility shim redirecting legacy `nickelsim` imports to `mattercu`."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import types
from typing import Any
import warnings

import mattercu as _mattercu

warnings.warn(
    "The 'nickelsim' package has been renamed to 'mattercu' (MatterCU). "
    "Please migrate imports from 'nickelsim' to 'mattercu'; the 'nickelsim' compatibility shim "
    "will be removed in v1.0.0.",
    DeprecationWarning,
    stacklevel=2,
)

_SKIP_COPY_KEYS = frozenset(
    {
        "__name__",
        "__package__",
        "__path__",
        "__spec__",
        "__loader__",
        "__cached__",
        "__file__",
        "__doc__",
    }
)


class _AliasModule(types.ModuleType):
    """Module proxy exposing `mattercu.*` symbols under a `nickelsim.*` module entry."""

    def __init__(self, fullname: str, target_mod: types.ModuleType) -> None:
        super().__init__(fullname, getattr(target_mod, "__doc__", None))
        object.__setattr__(self, "_target_mod", target_mod)
        for k, v in target_mod.__dict__.items():
            if k not in _SKIP_COPY_KEYS:
                object.__setattr__(self, k, v)
        if hasattr(target_mod, "__path__"):
            object.__setattr__(self, "__path__", list(getattr(target_mod, "__path__")))
        if hasattr(target_mod, "__file__"):
            object.__setattr__(self, "__file__", getattr(target_mod, "__file__"))

    def __getattr__(self, name: str) -> Any:
        target = object.__getattribute__(self, "_target_mod")
        return getattr(target, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("__") and name.endswith("__"):
            object.__setattr__(self, name, value)
        else:
            target = object.__getattribute__(self, "_target_mod")
            setattr(target, name, value)
            object.__setattr__(self, name, value)

    def __dir__(self) -> list[str]:
        target = object.__getattribute__(self, "_target_mod")
        return dir(target)


class _NickelSimAliasLoader(importlib.abc.Loader):
    """Loader delegating `nickelsim.<submod>` to `mattercu.<submod>`."""

    def __init__(self, target_name: str) -> None:
        self.target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        target_mod = importlib.import_module(self.target_name)
        return _AliasModule(spec.name, target_mod)

    def exec_module(self, module: types.ModuleType) -> None:
        return None


class _NickelSimAliasFinder(importlib.abc.MetaPathFinder):
    """MetaPathFinder aliasing `nickelsim.*` (except `nickelsim.cli`) to `mattercu.*`."""

    _nickelsim_mattercu_alias_finder = True

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith("nickelsim.") or fullname == "nickelsim.cli":
            return None
        target_name = "mattercu." + fullname[len("nickelsim.") :]
        target_spec = importlib.util.find_spec(target_name)
        if target_spec is None:
            return None
        return importlib.util.spec_from_loader(
            fullname,
            _NickelSimAliasLoader(target_name),
            is_package=target_spec.submodule_search_locations is not None,
        )


if not any(getattr(f, "_nickelsim_mattercu_alias_finder", False) for f in sys.meta_path):
    sys.meta_path.insert(0, _NickelSimAliasFinder())

__version__ = _mattercu.__version__
__all__ = list(_mattercu.__all__)


def __getattr__(name: str) -> Any:
    if name in _mattercu.__all__ or hasattr(_mattercu, name):
        val = getattr(_mattercu, name)
        globals()[name] = val
        return val
    try:
        mod = importlib.import_module(f"nickelsim.{name}")
        globals()[name] = mod
        return mod
    except ModuleNotFoundError as exc:
        raise AttributeError(f"module 'nickelsim' has no attribute '{name}'") from exc


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
