"""Replay the SECNO microscopic closure and the grouped MPF study on the bundled plotting tables."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory

os.environ.update(
    VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from mattercu.contracts.hashing import file_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.records import SplitLeakageError
from mattercu.mpf import (
    audit_source_data_directory,
    enforce_tier_anti_leakage,
    run_mpf_cross_experiment_study,
)
from mattercu.rixs.secno_closure import (
    evaluate_secno_dd_ct_ablation,
    evaluate_secno_dynamical_waterfalls,
    evaluate_secno_exchange_closure,
)

SEED = 2401
ARCHIVE = ROOT / "benchmarks/results/issue22_24_secno_mpf_summary.json"
SOURCES = (
    "src/mattercu/quantum/cuprate_bath.py",
    "src/mattercu/rixs/secno_closure.py",
    "src/mattercu/contracts/mpf.py",
    "src/mattercu/mpf/__init__.py",
    "src/mattercu/mpf/dataset.py",
    "src/mattercu/mpf/hierarchy.py",
    "src/mattercu/mpf/identifiability.py",
    "src/mattercu/mpf/evaluation.py",
)
INPUTS = (
    "data/benchmarks/secno_ccby_dispersions_fig3e.csv",
    "data/benchmarks/secno_ccby_rixs_fig1f.csv",
    "data/benchmarks/secno_ccby_xas_fig1cd.csv",
    "data/benchmarks/secno_op_fig2c.csv",
    "data/benchmarks/secno_op_scan_conditions.csv",
    "data/benchmarks/yan2026_secno_moesm3_manifest.json",
    "benchmarks/results/abinitio_smnio2_phy_summary.json",
    "benchmarks/results/abinitio_secno_op_exp_summary.json",
    "benchmarks/results/secno_open_source_data_metrics.json",
    "benchmarks/results/smnio2_u5_froz_k13_exchange.out",
    "benchmarks/results/secno_op_exp_u5_p018_exchange.out",
)


def metadata():
    return dict(
        schema_version="mattercu.issue22_24.secno_mpf.v1",
        issues=[22, 24],
        seed=SEED,
        blas_threads=1,
        harness_hash=file_hash(Path(__file__)),
        issue22_24_source_sha256={p: file_hash(ROOT / p) for p in SOURCES},
        input_sha256={p: file_hash(ROOT / p) for p in INPUTS},
        library_versions=dict(
            python=platform.python_version(), numpy=version("numpy"), scipy=version("scipy")
        ),
        scope_guardrails=dict(
            universal_minimal_model_claim="none",
            blind_tier_a_reproduction_claim="none (no_adequate_blind_model_found_under_tier_a)",
            transport_tc_prediction_claim="none (separate task)",
            full_detector_raw_data_public=False,
            missing_channels_and_inputs="full 5x5 Ni-Sm hopping matrix, d8R charge sectors, "
            "and cRPA/DMFT self-consistent screening deferred to #23 AAC",
        ),
    )


def rejection(expected, operation):
    try:
        operation()
    except expected as exc:
        return dict(rejected=True, exception=type(exc).__name__, reason=str(exc))
    raise ValueError(f"Negative control accepted (expected {expected.__name__})")


def microscopic_closure():
    waterfall = evaluate_secno_dynamical_waterfalls(ROOT)
    axis = waterfall.pop("omega_loss_ev")
    waterfall["loss_grid"] = dict(
        start_ev=axis[0], stop_ev=axis[-1], count=len(axis), step_ev=(axis[-1] - axis[0]) / (len(axis) - 1)
    )
    # Keep the shared grid definition and all 104 scan metric rows. The evaluator regenerates the curves.
    for model in waterfall["models"].values():
        for scan in model["scans"]:
            curve = scan.pop("intensity")
            if len(curve) != len(axis) or not np.isfinite(curve).all():
                raise ValueError("Invalid waterfall intensity on the common loss grid")
    return dict(
        exchange_closure=evaluate_secno_exchange_closure(ROOT),
        dd_ct_ablation=evaluate_secno_dd_ct_ablation(ROOT),
        dynamical_waterfalls=waterfall,
        negative_controls=dict(
            mode_a_empirical_scale=rejection(
                ProvenanceViolationError,
                lambda: evaluate_secno_dd_ct_ablation(ROOT, mode="ab_initio", emp_scale=0.71),
            )
        ),
    )


def mpf_study():
    study = run_mpf_cross_experiment_study(ROOT, seed=SEED)
    manifest = audit_source_data_directory(root=ROOT)
    # The mount is optional. Only the bundled workbook inventory and CSV checks enter the archive.
    del manifest["status"]
    tier_a, tier_d = study.tiers[0], study.tiers[-1]
    return dict(
        **study.to_dict(),
        source_manifest=manifest,
        negative_controls=dict(
            correlated_scan_overlap=rejection(
                SplitLeakageError,
                lambda: enforce_tier_anti_leakage(tier_d, ["fig2a"], ["fig3e_OP_SECNO"], study.lineage),
            ),
            tier_a_fitted_exchange=rejection(
                ProvenanceViolationError,
                lambda: enforce_tier_anti_leakage(tier_a, ["j1_OP_SECNO"], ["fig1f_rixs"], study.lineage),
            ),
        ),
    )


def local_verification(pytest_log):
    if pytest_log is None:
        return json.loads(ARCHIVE.read_bytes())["local_verification"]
    transcript = pytest_log.read_bytes()
    lines = transcript.decode().splitlines()
    summary = lines[-1].strip() if lines else ""
    counts = re.fullmatch(
        r"(\d+) passed(?:, (\d+) skipped)?(?:, (\d+) warnings?)? in (\d+(?:\.\d+)?)s(?: \([\d:]+\))?", summary
    )
    if counts is None:
        raise ValueError(f"Expected a passing pytest -q summary, got {summary!r}")
    passed, skipped, warnings, seconds = counts.groups()
    return dict(
        command="VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        'PYTHONPATH="$PWD/src" .venv/bin/python -m pytest -q',
        passed=int(passed),
        skipped=int(skipped or 0),
        warnings=int(warnings or 0),
        failed=0,
        elapsed_seconds=float(seconds),
        summary_line=summary,
        transcript_sha256=sha256(transcript).hexdigest(),
        measurement="Full-suite run before pinning the archive checksum.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--pytest-log", type=Path, help="Capture a fresh full-suite pytest -q transcript summary."
    )
    args = parser.parse_args()
    verification = local_verification(args.pytest_log)
    result = dict(
        metadata=metadata(),
        issue22_secno_microscopic_closure=microscopic_closure(),
        issue24_mpf_study=mpf_study(),
        local_verification=verification,
    )
    payload = (
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / args.output.name
        staging.write_bytes(payload)
        staging.replace(args.output)
    print(f"{sha256(payload).hexdigest()}  {args.output}")


if __name__ == "__main__":
    main()
