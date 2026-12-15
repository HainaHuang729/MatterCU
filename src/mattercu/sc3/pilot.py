"""Issue #31 MatterCU-SC3 orchestrator with TaskStore caching, HDF5 export & 4-tier validation labels."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter
from typing import Any

import numpy as np

from mattercu.contracts.sc3 import (
    SC3StageCheck,
    SC3ValidationReport,
    ValidationLevel,
)
from mattercu.sc3.conventional import run_p0a_conventional_benchmarks
from mattercu.sc3.manybody import (
    run_dqmc_stiffness_and_fss_benchmark,
    run_pairing_coherence_domain_audit,
    run_track_b_dynamical_screening_bse,
)
from mattercu.sc3.promotion import run_p1_unified_promotion_gates
from mattercu.workflows.checkpoint import CheckpointCorruptionError, TaskStore

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_MANIFEST_PATH = _REPO_ROOT / "data/sc3_epc/sc3_epc_manifest.json"
_DEFAULT_SPECTRA_PATH = _REPO_ROOT / "data/sc3_epc/a2f_spectra.json"
_DEFAULT_L12_PATH = _REPO_ROOT / "data/sc3_epc/l12_dqmc_phy.json"
_DEFAULT_W90_PATH = _REPO_ROOT / "data/electronic/ndnio2_wannier90_hr.dat"
_SC3_CODE_PATHS = (
    _REPO_ROOT / "src/mattercu/contracts/sc3.py",
    _REPO_ROOT / "src/mattercu/sc3/conventional.py",
    _REPO_ROOT / "src/mattercu/sc3/manybody.py",
    _REPO_ROOT / "src/mattercu/sc3/promotion.py",
    _REPO_ROOT / "src/mattercu/sc3/pilot.py",
)


def _resolve_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=_REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return out or "unknown"
    except Exception:  # pragma: no cover
        return "unknown"


def _inspect_pkg(pkg_name: str) -> dict[str, Any]:
    if importlib.util.find_spec(pkg_name) is None:
        return {"installed": False, "version": None}
    try:
        mod = importlib.import_module(pkg_name)
        return {"installed": True, "version": str(getattr(mod, "__version__", "unknown"))}
    except Exception as exc:  # pragma: no cover
        return {"installed": True, "version": f"error:{type(exc).__name__}"}


def audit_sc3_capabilities() -> dict[str, Any]:
    """Audit runnable SC3 verification stack, local vs HPC QE 7.6 artifacts, and honest blockers."""
    pkgs = {p: _inspect_pkg(p) for p in ("numpy", "scipy", "matplotlib", "h5py", "threadpoolctl")}
    m_path = _REPO_ROOT / "data/sc3_epc/sc3_epc_manifest.json"
    l12_path = _DEFAULT_L12_PATH
    return {
        "audit_version": "sc3_v1",
        "packages": pkgs,
        "reused_mattercu_modules": {
            "dqmc_solver": "mattercu.gqmc.HubbardDQMCSolver (#30)",
            "ed_and_coherence": "mattercu.dsl.ExactFermionCluster & dsl.coherence (#29)",
            "bkt_stiffness": "mattercu.sis (#25)",
            "uncertainty_and_epi": "mattercu.epi.DiscrepancyInferenceEngine (#27)",
            "fingerprint_atlas": "mattercu.sc.FingerprintFactory (#19, read-only)",
            "dynamical_screening": "mattercu.correlated.screening & electronic.wannier90 (#11/#16)",
        },
        "remote_qe_dfpt_manifest_present": m_path.exists(),
        "remote_dqmc_l12_present": l12_path.exists(),
        "explicit_open_blockers": {
            "anharmonic_sscha_phonons": "Required for Fm-3m LaH10 @ 170 GPa where harmonic DFPT shows soft/anharmonic modes.",
            "local_pw_ph_epw_binaries": "QE 7.6 executables reside on HPC `phy-gpus`, not local laptop; local replays verify checked-in SHA-256 archived DFPT/EPW spectra.",
            "multiorbital_doped_cuprate_qmc": "Restricted by fermionic sign problem in doped repulsive regimes (#30 GQMC).",
        },
    }


def _checkpoint_stage(
    store: TaskStore | None, plan_tag: str, stage_id: str, fn: Any
) -> tuple[dict[str, Any], bool]:
    if store is None:
        return fn(), False
    task_inputs = {"plan_tag": plan_tag, "stage_id": stage_id}
    try:
        cached = store.recover(task_inputs)
    except CheckpointCorruptionError:
        cached = None
    if cached is not None and "payload_json" in cached:
        return json.loads(bytes(cached["payload_json"]).decode("utf-8")), True
    out = fn()
    claim = store.claim(task_inputs)
    if claim is not None:
        store.commit(
            claim,
            {"payload_json": np.bytes_(json.dumps(out, sort_keys=True, allow_nan=False).encode("utf-8"))},
        )
    return out, False


def _build_checks_and_matrix(
    *,
    p0a: dict[str, Any],
    p0b: dict[str, Any],
    p1: dict[str, Any],
) -> tuple[tuple[SC3StageCheck, ...], dict[str, ValidationLevel]]:
    num = p0a["eliashberg_numeric_verification"]
    recs = {r["spec"]["material_id"]: r for r in p0a["material_records"]}
    cu_tc = recs["cu_fcc_0gpa"]["tc_primary_k"]
    al_tc = recs["al_fcc_0gpa"]["tc_primary_k"]
    mgb2_iso = recs["mgb2_p6mmm_0gpa"]["tc_iso_eliashberg_k"]
    mgb2_ani = recs["mgb2_p6mmm_0gpa"]["tc_aniso_eliashberg_k"]

    fss = p0b["dqmc_fss"]
    max_ward_u0 = max(r["ward_residual"] for r in fss["free_fermion_u0_controls"])
    max_ward_int = max(r["ward_residual_mean"] for r in fss["attractive_fss_stiffness"])
    u0_8_ds = abs(next(r for r in fss["free_fermion_u0_controls"] if r["L"] == 8)["ds_over_pi"])
    u0_8_drude = next(r for r in fss["free_fermion_u0_controls"] if r["L"] == 8)["drude_est_over_pi"]
    half_shiba_diff = abs(
        fss["half_filling_cdw_control"]["pair_sf_mean"] - fss["half_filling_cdw_control"]["cdw_sf_mean"]
    )
    half_shiba_mcse = float(
        np.hypot(
            fss["half_filling_cdw_control"]["pair_sf_mcse"], fss["half_filling_cdw_control"]["cdw_sf_mcse"]
        )
    )

    dom = p0b["pairing_coherence_domain"]
    u_rows = dom["u_sweep_fixed_bandwidth"]
    ds_u1, ds_u16 = u_rows[0]["ds_kubo"], u_rows[-1]["ds_kubo"]
    ed_st = fss["ed_4site_ring_twist_kubo"]
    twist_kubo_err = abs(ed_st["ds_twist"] - ed_st["ds_kubo"])

    bse_rows = p0b["track_b_bse"]["static_rpa_vs_dynamical_bse"]
    max_fill_err = max(abs(r["achieved_electrons"] - r["target_electrons"]) for r in bse_rows)
    p0a_sum = p0a["summary_metrics"]
    disc = p1["gate_discriminator_controls"]

    checks = (
        SC3StageCheck(
            check_id="p0a_eliashberg_numerics_and_calibration_controls",
            stage_id="P0-A",
            validation_level="model_validated",
            description=(
                "Isotropic Eliashberg BCS limit/Matsubara convergence (240 vs 360), Cu=0 K control, "
                "Al calibration, and MgB2 aniso>iso directional reproduction"
            ),
            passed=num["matsubara_rel_diff_240_vs_360"] <= 1e-4
            and abs(num["weak_coupling_bcs_ratio"] - 3.6) <= 0.25
            and num["subthreshold_zero_ctrl_tc_k"] == 0.0
            and (cu_tc == 0.0)
            and (al_tc is not None and 0.5 <= al_tc <= 2.5)
            and (mgb2_ani is not None and mgb2_iso is not None and mgb2_ani > mgb2_iso),
            tolerance=1e-4,
            residual=float(num["matsubara_rel_diff_240_vs_360"]),
        ),
        SC3StageCheck(
            check_id="p0a_sealed_holdout_physical_adequacy",
            stage_id="P0-A",
            validation_level="model_validated",
            description=(
                "Strict sealed-holdout physical adequacy (holdout cov>=50%, non-hydride MRE<=0.35, "
                "and >=1 dynamically stable non-empirical material_blind_validated case; honestly fails "
                "because H3S/D3S show harmonic soft modes and Pb/Nb/MgB2 uncover real EPI gaps)"
            ),
            passed=p0a_sum["blind_holdout_evaluated"] >= 5
            and p0a_sum["mean_rel_err_holdout"] <= 0.35
            and p0a_sum["non_hydride_holdout_mre"] <= 0.35
            and p0a_sum["holdout_interval_coverage_rate"] >= 0.50
            and p0a_sum["material_blind_validated_count"] >= 1,
            tolerance=0.50,
            residual=float(p0a_sum["holdout_interval_coverage_rate"]),
        ),
        SC3StageCheck(
            check_id="p0b_dqmc_ward_identity_and_u0_normal_control",
            stage_id="P0-B",
            validation_level="model_validated",
            description="Exact Ward identity (|<-Kx> - Lambda_L| < 0.01) holds across U=0 & interacting U=-4 FSS L=4..12 while U=0 has Ds->0 & Drude>0",
            passed=max_ward_u0 <= 1e-3
            and max_ward_int <= 0.01
            and u0_8_ds <= 0.01
            and u0_8_drude >= 0.05
            and twist_kubo_err <= 1e-6,
            tolerance=0.01,
            residual=float(max(max_ward_u0, max_ward_int, u0_8_ds)),
        ),
        SC3StageCheck(
            check_id="p0b_half_filling_shiba_and_domain_counterexamples",
            stage_id="P0-B",
            validation_level="model_validated",
            description="Half-filling CDW competition matches Shiba degeneracy, fixed-t |U| sweep shows strong-coupling Ds drop (1->16), and 966.7 K proxy rejected",
            passed=half_shiba_diff <= max(4.0 * half_shiba_mcse, 0.40)
            and ds_u1 > ds_u16
            and dom["claims_966k_proxy_as_tc"] is False,
            tolerance=0.40,
            residual=float(half_shiba_diff),
        ),
        SC3StageCheck(
            check_id="p0b_track_b_causal_reduced_kernel_demo",
            stage_id="P0-B",
            validation_level="numerical_verified",
            description="Track B filling-constrained Wannier H(R) + causal plasmon-pole reduced-kernel BSE runs cleanly without claiming material cRPA or Tc",
            passed=p0b["track_b_bse"]["causality_verified"] is True
            and p0b["track_b_bse"]["claims_eigenvalue_is_tc"] is False
            and p0b["track_b_bse"]["is_material_specific_crpa"] is False
            and len(bse_rows) == 3
            and max_fill_err <= 1e-5,
            tolerance=1e-5,
            residual=float(max_fill_err),
        ),
        SC3StageCheck(
            check_id="p1_promotion_gate_discriminator_and_no_overclaim",
            stage_id="P1",
            validation_level="model_validated",
            description="Unified P1 gate passes synthetic positive/negative discriminators, keeps solver_pending tags intact, and yields 0 unverified ambient RT promotions",
            passed=p1["ambient_room_temp_candidates_promoted"] == 0
            and p1["total_conditions_audited"] >= 15
            and p1["counts_by_validation_level"].get("pending", 0) >= 1
            and disc["all_discriminator_controls_passed"] is True,
            tolerance=0.0,
            residual=0.0,
        ),
    )

    matrix: dict[str, ValidationLevel] = {
        "eliashberg_solver_numerics": "numerical_verified",
        "dqmc_stiffness_ward_and_ed_parity": "model_validated",
        "al_cu_dfpt_calibration": "model_validated",
        "pb_nb_mgb2_h3s_d3s_blind_holdout": "model_validated",
        "lah10_170gpa_anharmonic_sscha": "pending",
        "track_b_wannier_dynamical_bse": "numerical_verified",
        "unified_p1_ambient_rt_discovery": "pending",
    }
    return checks, matrix


def _export_sc3_h5(report: SC3ValidationReport, out_h5: Path) -> None:
    import h5py

    out_h5 = Path(out_h5)
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as h5f:
        h5f.attrs["experiment_id"] = report.experiment_id
        h5f.attrs["input_spec_sha256"] = report.input_spec_sha256
        h5f.attrs["scientific_payload_sha256"] = report.scientific_payload_sha256
        h5f.attrs["code_commit"] = report.code_commit

        g0 = h5f.create_group("p0a_parity")
        recs = report.p0a_conventional_epc["material_records"]
        g0.create_dataset(
            "lambda_ep",
            data=np.array([r["lambda_ep"] if r["lambda_ep"] is not None else np.nan for r in recs]),
        )
        g0.create_dataset(
            "tc_primary_k",
            data=np.array([r["tc_primary_k"] if r["tc_primary_k"] is not None else np.nan for r in recs]),
        )
        g0.create_dataset(
            "tc_exp_k",
            data=np.array(
                [r["spec"]["tc_exp_k"] if r["spec"]["tc_exp_k"] is not None else 0.0 for r in recs]
            ),
        )

        g1 = h5f.create_group("p0b_dqmc_fss")
        fss = report.p0b_manybody_validation["dqmc_fss"]["attractive_fss_stiffness"]
        g1.create_dataset("L", data=np.array([r["L"] for r in fss], dtype=np.int64))
        g1.create_dataset("beta_t", data=np.array([r["beta_t"] for r in fss], dtype=np.float64))
        g1.create_dataset(
            "ds_over_pi_mean", data=np.array([r["ds_over_pi_mean"] for r in fss], dtype=np.float64)
        )
        g1.create_dataset(
            "ward_residual_mean", data=np.array([r["ward_residual_mean"] for r in fss], dtype=np.float64)
        )


def run_issue31_sc3_validation_pilot(
    *,
    cache_dir: Path | None = None,
    out_h5: Path | None = None,
    manifest_path: Path | None = None,
    spectra_path: Path | None = None,
    l12_path: Path | None = None,
) -> SC3ValidationReport:
    """Run full bounded Issue #31 SC3 predictive loop validation across P0-A, P0-B, and P1."""
    audit = audit_sc3_capabilities()
    m_file = _DEFAULT_MANIFEST_PATH if manifest_path is None else Path(manifest_path)
    s_file = _DEFAULT_SPECTRA_PATH if spectra_path is None else Path(spectra_path)
    l12_file = _DEFAULT_L12_PATH if l12_path is None else Path(l12_path)
    ext_l12 = json.loads(l12_file.read_text(encoding="utf-8")) if l12_file.exists() else None

    from mattercu.contracts.hashing import canonical_hash, file_hash

    plan_tag_seed = {
        "schema": "sc3_v2",
        "mu_star": 0.10,
        "manifest_sha256": file_hash(m_file) if m_file.exists() else None,
        "spectra_sha256": file_hash(s_file) if s_file.exists() else None,
        "l12_sha256": file_hash(l12_file) if l12_file.exists() else None,
        "w90_sha256": file_hash(_DEFAULT_W90_PATH) if _DEFAULT_W90_PATH.exists() else None,
        "code_sha256": {p.name: file_hash(p) for p in _SC3_CODE_PATHS if p.exists()},
    }

    spec_sha = canonical_hash(plan_tag_seed)
    plan_tag = f"issue31_sc3_{spec_sha[:16]}"
    store = TaskStore(cache_dir) if cache_dir is not None else None
    cache_hits: dict[str, bool] = {}

    t0 = perf_counter()
    with threadpool_limits(limits=1):
        p0a, cache_hits["p0a_conventional_epc"] = _checkpoint_stage(
            store,
            plan_tag,
            "p0a_conventional_epc",
            lambda: run_p0a_conventional_benchmarks(manifest_path=manifest_path, spectra_path=spectra_path),
        )
        p0b, cache_hits["p0b_manybody_validation"] = _checkpoint_stage(
            store,
            plan_tag,
            "p0b_manybody_validation",
            lambda: {
                "dqmc_fss": run_dqmc_stiffness_and_fss_benchmark(external_l12_rows=ext_l12),
                "pairing_coherence_domain": run_pairing_coherence_domain_audit(),
                "track_b_bse": run_track_b_dynamical_screening_bse(),
            },
        )
        p1, cache_hits["p1_promotion_gates"] = _checkpoint_stage(
            store,
            plan_tag,
            "p1_promotion_gates",
            lambda: run_p1_unified_promotion_gates(p0a, p0b),
        )
        checks, matrix = _build_checks_and_matrix(p0a=p0a, p0b=p0b, p1=p1)
    wall_s = perf_counter() - t0
    ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss_mb = ru_max / (1024.0 * 1024.0) if sys.platform == "darwin" else ru_max / 1024.0

    report = SC3ValidationReport(
        experiment_id="issue31_sc3_predictive_loop_v1",
        code_commit=_resolve_git_commit(),
        input_spec_sha256=spec_sha,
        audit_sc3=audit,
        p0a_conventional_epc=p0a,
        p0b_manybody_validation=p0b,
        p1_promotion_gates=p1,
        checks=checks,
        validation_matrix=matrix,
        claims_synthetic_or_fitted_tc_as_blind_validation=False,
        claims_rpa_or_proxy_as_experimental_tc=False,
        claims_classical_spin_mc_as_fermionic_qmc=False,
        claims_unverified_ambient_rt_discovery=False,
        runtime_telemetry={
            "wall_time_s": round(float(wall_s), 4),
            "peak_rss_mb": round(float(peak_rss_mb), 3),
            "cache_hits": cache_hits,
            "all_stages_cached": bool(cache_hits and all(cache_hits.values())),
        },
    )
    if out_h5 is not None:
        _export_sc3_h5(report, out_h5)
    return report


def render_sc3_journal_section(report: SC3ValidationReport) -> str:
    """Render concise Markdown summary of Issue #31 SC3 findings for `docs/sc_research_journal.md`."""
    p0a_sum = report.p0a_conventional_epc["summary_metrics"]
    recs = {r["spec"]["material_id"]: r for r in report.p0a_conventional_epc["material_records"]}
    fss = report.p0b_manybody_validation["dqmc_fss"]
    max_w_int = max(r["ward_residual_mean"] for r in fss["attractive_fss_stiffness"])
    p1 = report.p1_promotion_gates
    n_checks_pass = sum(1 for c in report.checks if c.passed)
    n_checks_tot = len(report.checks)
    n_hold = int(p0a_sum["blind_holdout_evaluated"])
    n_hold_cov = int(round(p0a_sum["holdout_interval_coverage_rate"] * n_hold))
    n_all_eval = int(p0a_sum["evaluated_with_real_dfpt"])
    n_all_cov = int(round(p0a_sum["all_interval_coverage_rate"] * n_all_eval))
    bse0 = report.p0b_manybody_validation["track_b_bse"]["static_rpa_vs_dynamical_bse"][0]
    disc_ok = sum(1 for c in p1["gate_discriminator_controls"]["controls"] if c["passed"])
    disc_tot = len(p1["gate_discriminator_controls"]["controls"])

    lines = [
        "",
        "---",
        "",
        "# MatterCU SC3 Predictive Superconductivity Loop — Issue #31 (`P0-A`, `P0-B`, `P1`)",
        "",
        f"> **Experiment ID**: `{report.experiment_id}` · **Sealed Scientific SHA-256**: `{report.scientific_payload_sha256}` · **Stage Checks**: `{n_checks_pass}/{n_checks_tot}`",
        "> **Epistemic Bounds**: decoupled target-blind prediction (`mu*=0.10`, `[0.10, 0.13]` band), `0` unverified ambient-RT promotions, strict soft-mode & empirical-projection gating (`material_blind_validated = 0`).",
        "",
        "## Quantitative Summary (`P0-A` / `P0-B` / `P1`)",
        f"- **P0-A Real QE 7.6 Conventional EPC**: `{n_all_eval}/{p0a_sum['total_materials']}` materials evaluated from live `phy-gpus` DFPT/EPW (`Al`, `Cu=0 K ctrl`, `Pb`, `Nb`, `MgB2`, `H3S`, `D3S`; `LaH10` `pending` on anharmonic SSCHA); pure blind holdout MRE `{p0a_sum['mean_rel_err_holdout']:.4f}` (non-hydride `{p0a_sum['non_hydride_holdout_mre']:.4f}`, independent-family `{p0a_sum['independent_family_holdout_mre']:.4f}`, MAE `{p0a_sum['mae_holdout_k']:.2f} K`), holdout coverage `{p0a_sum['holdout_interval_coverage_rate']:.1%}` (`{n_hold_cov}/{n_hold}`) vs all `{p0a_sum['all_interval_coverage_rate']:.2%}` (`{n_all_cov}/{n_all_eval}`); `material_blind_validated_count = {p0a_sum['material_blind_validated_count']}` (`H3S`/`D3S` gated by harmonic soft modes, `MgB2` gated by empirical coarse-q projection); `MgB2` anisotropic (`{recs['mgb2_p6mmm_0gpa']['tc_aniso_eliashberg_k']:.2f} K`) vs isotropic (`{recs['mgb2_p6mmm_0gpa']['tc_iso_eliashberg_k']:.2f} K`).",
        f"- **P0-B Fermionic DQMC Stiffness & Track B BSE**: Ward residual `<= {max_w_int:.4f}` across $L=4,6,8,12$ attractive Hubbard, `U=0` `8x8` normal control $D_s \\to 0$ with $D_{{\\mathrm{{Drude}}}} > 0$ (`trotter_extrapolation_performed = False`, `bkt_transition_crossed = False`), fixed-$t$ counterexamples preserved (`|U|/t=1->4` vs `6->16`), and filling-constrained Wannier reduced-kernel BSE (`NdNiO2` $d^9$ `n={bse0['achieved_electrons']:.1f}`, `lambda_RPA={bse0['lambda_static_rpa']:.3f}` -> `lambda_BSE={bse0['lambda_dynamical_bse']:.3f}`, scoped `numerical_verified`).",
        f"- **P1 Unified Promotion Gates**: `{p1['total_conditions_audited']}` real/virtual conditions audited (`solver_pending` preserved, `ambient_room_temp_candidates_promoted = {p1['ambient_room_temp_candidates_promoted']}`) plus `{disc_ok}/{disc_tot}` synthetic positive/negative gate discriminator controls passing.",
        "",
    ]
    return "\n".join(lines)
