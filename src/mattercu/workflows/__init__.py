"""High-level simulation and recoverable prediction workflows."""

from importlib import import_module

_MODULES = {"Simulation": "simulation", "SimulationResult": "simulation", "run_from_yaml": "simulation",
            "TaskStore": "checkpoint", "build_predictor": "hpc", "run_manifest": "hpc"}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(f".{_MODULES[name]}", __name__), name)
    globals()[name] = value
    return value
