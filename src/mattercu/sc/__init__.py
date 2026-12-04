"""Layer 5 superconductivity datasets, literature comparators and physics fingerprints."""

from __future__ import annotations

import importlib
from typing import Any


_LAZY_MAP = {
    **dict.fromkeys(
        (
            "TcMeasurement",
            "DatasetSourceManifest",
            "MaterialConditionRecord",
            "FrozenSplitProtocol",
            "DatabaseAuditEntry",
            "DescriptorSpec",
            "FeatureRecord",
            "BenchmarkComparisonRecord",
            "FingerprintBatchResult",
        ),
        "mattercu.contracts.sc",
    ),
    **dict.fromkeys(
        (
            "default_source_manifests",
            "verify_source_manifests",
            "import_external_manifest",
            "pilot_condition_dataset",
            "build_frozen_split_protocol",
            "validate_split_protocol",
        ),
        "mattercu.sc.dataset",
    ),
    **dict.fromkeys(
        (
            "external_database_audit_matrix",
            "literature_baseline_catalog",
            "evaluate_pavarini_baseline",
            "evaluate_kowalski_baseline",
            "evaluate_imada_baseline",
        ),
        "mattercu.sc.audit",
    ),
    **dict.fromkeys(
        (
            "CATALOG_VERSION",
            "DESIGN_CAPACITY_BLUEPRINT",
            "FingerprintRegistry",
            "default_fingerprint_registry",
        ),
        "mattercu.sc.catalog",
    ),
    **dict.fromkeys(
        (
            "FingerprintFactory",
            "export_feature_table_csv",
            "build_fingerprint_slurm_manifest",
            "run_fingerprint_array_worker",
        ),
        "mattercu.sc.factory",
    ),
    "run_matched_accuracy_benchmarks": "mattercu.sc.benchmarks",
}
__all__ = list(_LAZY_MAP)
_SUBMODULES = frozenset({"audit", "catalog", "dataset", "factory", "benchmarks"})


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        value = getattr(importlib.import_module(_LAZY_MAP[name]), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
