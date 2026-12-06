"""Lazy public interface for the Minimal Predictive Physics Fingerprint study."""

from importlib import import_module

_EXPORTS = {
    **dict.fromkeys(
        (
            "secno_specimen_catalog",
            "secno_lineage_manifest",
            "audit_source_data_directory",
            "default_input_tiers",
            "enforce_tier_anti_leakage",
            "load_secno_ccby_xas",
            "load_secno_ccby_rixs_fig1f",
            "load_secno_ccby_dispersions",
        ),
        "dataset",
    ),
    **dict.fromkeys(("default_nested_hierarchy", "MPFForwardModel"), "hierarchy"),
    **dict.fromkeys(("analyze_identifiability", "fit_hierarchical_mpf_posterior"), "identifiability"),
    **dict.fromkeys(("run_mpf_cross_experiment_study", "PREDECLARED_ACCURACY_THRESHOLDS"), "evaluation"),
}
_MODULES = ("dataset", "hierarchy", "identifiability", "evaluation")
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    elif name in _MODULES:
        value = import_module("." + name, __name__)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__, _MODULES))
