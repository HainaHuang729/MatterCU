"""Comprehensive tests for Track A1: RIXS magnon explicit feature selection & heuristic initializer."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import voigt_profile

from mattercu.constants import KB_MEV_PER_K, VALID_DATA_CATEGORIES
from mattercu.inference.heuristic_selector import assert_group_disjoint, min_normalized_feature_distance
from mattercu.inference.magnon_fit import MagnonScan, fit_magnon_spectra
from mattercu.inference.magnon_init import (
    DATASET_FEATURE_NAMES,
    REGIME_FEATURE_NAMES,
    SINGLE_SCAN_FEATURE_NAMES,
    VALID_SPECTRAL_REGIMES,
    MagnonHeuristicArtifact,
    estimate_magnon_initial_params,
    extract_magnon_dataset_features,
    extract_single_scan_features,
    get_default_magnon_artifact,
    infer_subtracted_flag,
)
from mattercu.rixs.scan.audit_fit import _fit_joint_model, fit_joint_model_safe_fallback
from mattercu.rixs.scan.audit_io import load_audit_spectra
from mattercu.rixs.scan.audit_models import LoadedSpectrum
from mattercu.rixs.secno_closure import _FWHM, _resolution_convolution, _thermal_response
from mattercu.spectroscopy.square_magnon import hubbard_magnons, square_magnons

REPO_ROOT = Path(__file__).resolve().parents[1]
SECNO_FIG2C = REPO_ROOT / "data" / "benchmarks" / "secno_op_fig2c.csv"
UNPAIRED_CSV = REPO_ROOT / "examples" / "rixs_unpaired.csv"
SUMMARY_JSON = REPO_ROOT / "benchmarks" / "results" / "heuristic_a1_magnon_init_summary.json"

_Q_TEST = np.array([[0.12, 0.0], [0.25, 0.0], [0.42, 0.0], [0.15, 0.15], [0.25, 0.25]])


def _make_scans(
    j1: float,
    j2: float,
    gamma: float,
    *,
    zc: float = 1.18,
    res_fwhm: float = 60.0,
    temp_k: float = 30.0,
    subtracted: bool = True,
    el_ratio: float = 0.0,
    el_hwhm: float = 0.0,
    noise: float = 0.015,
    x_lo: float = -100.0,
    seed: int = 1234,
) -> list[MagnonScan]:
    # data_category = synthetic
    rng = np.random.default_rng(seed)
    poles = square_magnons(_Q_TEST, j1, j2, zc=zc).omega0_mev
    x_hi = max(380.0, 1.9 * float(poles.max()) + 1.5 * gamma)
    x = np.linspace(x_lo, x_hi, 72)
    width = res_fwhm / _FWHM
    kbt = KB_MEV_PER_K * temp_k
    scans: list[MagnonScan] = []
    for i, (qi, w0) in enumerate(zip(_Q_TEST, poles)):
        sig = _resolution_convolution(
            x,
            lambda w, ww=float(w0): _thermal_response(w, ww, gamma, 1.0, kbt, True),
            width,
            float(w0),
            gamma,
        )
        y = (1.0 + 0.05 * i) * sig / max(float(sig.max()), 1e-12)
        if not subtracted:
            v = voigt_profile(x, width, el_hwhm) / max(float(voigt_profile(0.0, width, el_hwhm)), 1e-30)
            y = y + el_ratio * v + 0.25 + 1.5e-4 * x + 1.5e-6 * x * x
        if noise > 0:
            y = y + rng.normal(0.0, noise, size=len(x))
        scans.append(MagnonScan(tuple(float(v) for v in qi), x, y, res_fwhm, temp_k, sigma=(noise if noise > 0 else None)))
    return scans


def test_feature_pool_bounds_and_exact_intensity_scale_invariance() -> None:
    assert len(DATASET_FEATURE_NAMES) <= 16
    assert len(SINGLE_SCAN_FEATURE_NAMES) <= 16
    assert set(REGIME_FEATURE_NAMES) <= set(DATASET_FEATURE_NAMES)

    scans = _make_scans(85.0, -18.0, 42.0, subtracted=False, el_ratio=6.0, el_hwhm=3.0, seed=11)
    scaled_tiny = [replace(s, intensity=s.intensity * 1e-7, sigma=(s.sigma * 1e-7 if s.sigma else None)) for s in scans]
    scaled_huge = [replace(s, intensity=s.intensity * 1e5, sigma=(s.sigma * 1e5 if s.sigma else None)) for s in scans]

    f0, a0, _ = extract_magnon_dataset_features(scans, zc=1.18)
    ft, at, _ = extract_magnon_dataset_features(scaled_tiny, zc=1.18)
    fh, ah, _ = extract_magnon_dataset_features(scaled_huge, zc=1.18)

    assert len(f0) == len(DATASET_FEATURE_NAMES)
    assert all(np.isfinite(v) for v in f0.values())
    for k in DATASET_FEATURE_NAMES:
        assert_allclose(ft[k], f0[k], atol=1e-10, rtol=1e-10)
        assert_allclose(fh[k], f0[k], atol=1e-10, rtol=1e-10)
    for k in a0:
        assert_allclose(at[k], a0[k], atol=1e-10, rtol=1e-10)
        assert_allclose(ah[k], a0[k], atol=1e-10, rtol=1e-10)

    g0 = estimate_magnon_initial_params(scans, model="j1j2", zc=1.18)
    gt = estimate_magnon_initial_params(scaled_tiny, model="j1j2", zc=1.18)
    assert_allclose(g0.j1_mev, gt.j1_mev, atol=1e-9)
    assert_allclose(g0.j2_mev, gt.j2_mev, atol=1e-9)
    assert_allclose(g0.gamma_mev, gt.gamma_mev, atol=1e-9)
    assert g0.regime == gt.regime


def test_frozen_artifact_structure_pruning_limits_and_serialization() -> None:
    art = get_default_magnon_artifact()
    assert art.data_category == "unverified_prediction"
    assert art.data_category in VALID_DATA_CATEGORIES
    assert art.training_provenance["data_category"] == "synthetic"
    assert art.regime_tree.max_depth <= 3

    rules = art.regime_tree.export_rules()
    assert len(rules) >= 3
    assert all(r.startswith("IF ") and "THEN regime =" in r for r in rules)

    for mod in (
        art.j1_model,
        art.j2_ratio_model,
        art.gamma_model,
        art.free_omega0_model,
        art.free_gamma_model,
    ):
        assert 1 <= len(mod.feature_names) <= 6
        assert mod.data_category in VALID_DATA_CATEGORIES

    reloaded = MagnonHeuristicArtifact.from_dict(art.to_dict())
    assert reloaded.regime_tree.export_rules() == rules
    assert reloaded.j1_model.feature_names == art.j1_model.feature_names
    assert_allclose(reloaded.gamma_model.coef_, art.gamma_model.coef_, atol=1e-12)


def test_regime_classification_speed_and_edge_cases() -> None:
    clean_sub = _make_scans(95.0, -22.0, 28.0, subtracted=True, res_fwhm=45.0, seed=21)
    overdamp_sub = _make_scans(70.0, -10.0, 155.0, subtracted=True, res_fwhm=65.0, seed=22)
    elastic_heavy = _make_scans(135.0, -45.0, 50.0, subtracted=False, el_ratio=12.0, el_hwhm=3.0, res_fwhm=40.0, seed=23)

    assert infer_subtracted_flag(clean_sub) is True
    assert infer_subtracted_flag(elastic_heavy) is False

    g_clean = estimate_magnon_initial_params(clean_sub, model="j1j2", zc=1.18)
    g_over = estimate_magnon_initial_params(overdamp_sub, model="j1j2", zc=1.18)
    g_el = estimate_magnon_initial_params(elastic_heavy, model="j1j2", zc=1.18)

    assert g_clean.regime == "underdamped_clean"
    assert g_over.regime == "overdamped_broad"
    assert g_el.regime == "elastic_contaminated"
    for g in (g_clean, g_over, g_el):
        assert g.regime in VALID_SPECTRAL_REGIMES
        assert g.data_category == "unverified_prediction"
        assert g.is_heuristic_only is True
        assert g.j1_mev is not None and g.j1_mev > 0
        assert g.j2_mev is not None and np.isfinite(g.j2_mev)
        assert g.gamma_mev > 0
        assert len(g.omega0_mev) == len(_Q_TEST)
        assert set(g.selected_features) >= {"j1_mev", "j2_over_j1", "gamma_mev", "regime"}

    # Physical directional checks: negative J2 detected and overdamped gamma >> clean gamma
    assert g_clean.j2_mev < 0.0
    assert g_el.j2_mev < 0.0
    assert g_over.gamma_mev > 2.0 * g_clean.gamma_mev

    # Warm latency check (< 5 ms median per 5-scan dataset)
    times_ms = [estimate_magnon_initial_params(clean_sub, model="j1j2", zc=1.18).inference_time_ms for _ in range(15)]
    assert float(np.median(times_ms)) < 5.0

    # Zero/flat scan guard never produces NaN/Inf
    zero_scan = replace(clean_sub[0], intensity=np.zeros_like(clean_sub[0].intensity))
    sf_z, sa_z = extract_single_scan_features(zero_scan)
    assert all(np.isfinite(v) for v in sf_z.values())
    assert all(np.isfinite(v) for v in sa_z.values())


def test_fit_magnon_spectra_initial_auto_all_models_and_validation() -> None:
    # 1. j1j2 unsubtracted with Voigt elastic (elastic_hwhm_mev="fit") and lattice damping
    scans_el = _make_scans(90.0, -16.0, 32.0, subtracted=False, el_ratio=8.0, el_hwhm=4.0, res_fwhm=55.0, noise=0.0, seed=31)
    fit_el = fit_magnon_spectra(
        scans_el,
        model="j1j2",
        initial="auto",
        zc=1.18,
        background_order=2,
        elastic_hwhm_mev="fit",
    )
    assert not fit_el.issues
    assert_allclose(fit_el.parameters["j1_mev"], 90.0, atol=1e-3)
    assert_allclose(fit_el.parameters["j2_mev"], -16.0, atol=1e-3)
    assert_allclose(fit_el.parameters["gamma_mev"], 32.0, atol=1e-3)
    assert_allclose(fit_el.parameters["elastic_hwhm_mev"], 4.0, atol=1e-3)

    # 2. free mode with repeated q, per_q damping, and explicit bounds
    scans_sub = _make_scans(80.0, -10.0, 30.0, subtracted=True, noise=0.0, seed=32)[:2]
    true_poles = square_magnons(_Q_TEST[:2], 80.0, -10.0, zc=1.18).omega0_mev
    scans_rep = [*scans_sub, replace(scans_sub[0], intensity=0.35 * scans_sub[0].intensity)]
    fit_free = fit_magnon_spectra(
        scans_rep,
        model="free",
        initial="auto",
        damping="per_q",
        background_order=-1,
        elastic_hwhm_mev=None,
        omega_bounds_mev=(20.0, 400.0),
        gamma_bounds_mev=(2.0, 200.0),
    )
    assert not fit_free.issues
    assert_allclose(fit_free.omega0_mev, [true_poles[0], true_poles[1], true_poles[0]], atol=1e-3)
    assert_allclose(fit_free.gamma_mev, [30.0, 30.0, 30.0], atol=1e-3)

    # 3. hubbard mode with initial="auto"
    modes = hubbard_magnons(_Q_TEST, 240.0, 8.2)
    x = np.linspace(-100.0, 450.0, 80)
    w = 60.0 / _FWHM
    kbt = KB_MEV_PER_K * 30.0
    hub_scans = []
    for qi, w0 in zip(_Q_TEST, modes.omega0_mev):
        sig = _resolution_convolution(
            x, lambda e, ww=float(w0): _thermal_response(e, ww, 30.0, 1.0, kbt, True), w, float(w0), 30.0
        )
        hub_scans.append(MagnonScan(tuple(float(v) for v in qi), x, sig / sig.max(), 60.0, 30.0, sigma=0.01))
    fit_hub = fit_magnon_spectra(hub_scans, model="hubbard", initial="auto", background_order=-1, elastic_hwhm_mev=None)
    assert not fit_hub.issues
    assert_allclose(fit_hub.parameters["t_mev"], 240.0, rtol=1e-3)
    assert_allclose(fit_hub.parameters["u_over_t"], 8.2, rtol=1e-3)

    # 4. Input validation guardrails remain strict
    with pytest.raises(ValueError, match="Unsupported string initial"):
        fit_magnon_spectra(scans_sub, model="j1j2", initial="bogus", background_order=-1, elastic_hwhm_mev=None)
    with pytest.raises(ValueError, match="multiple momenta"):
        fit_magnon_spectra(scans_sub[:1], model="j1j2", initial="auto", background_order=-1, elastic_hwhm_mev=None)


def test_audit_fit_heuristic_escapes_strong_elastic_local_minimum_trap() -> None:
    """Hard high-res cuprate strong-elastic regime where (60, 0, 40) stalls in a dead-zone trap."""
    scans = _make_scans(
        155.0,
        -69.75,
        89.6,
        zc=1.18,
        res_fwhm=40.0,
        subtracted=False,
        el_ratio=15.0,
        el_hwhm=0.0,
        noise=0.03,
        seed=77,
    )
    spectra = [LoadedSpectrum(f"trap_{i}", s, float(s.q_rlu[0]), float(s.q_rlu[1]), 0.0) for i, s in enumerate(scans)]

    fit_const = _fit_joint_model(
        spectra,
        fit_name="const_trap",
        model_kind="j1j2",
        initial_params={"j1_mev": 60.0, "j2_mev": 0.0, "gamma_mev": 40.0},
        zc=1.18,
        background_order=2,
        elastic_hwhm_mev=0.0,
        max_nfev=60,
    )
    fit_heur = _fit_joint_model(
        spectra,
        fit_name="heur_escape",
        model_kind="j1j2",
        initial_params={},
        zc=1.18,
        background_order=2,
        elastic_hwhm_mev=0.0,
        max_nfev=60,
        use_heuristic_init=True,
    )
    fit_safe, diag = fit_joint_model_safe_fallback(
        spectra,
        fit_name="safe",
        model_kind="j1j2",
        baseline_initial_params={"j1_mev": 60.0, "j2_mev": 0.0, "gamma_mev": 40.0},
        zc=1.18,
        background_order=2,
        elastic_hwhm_mev=0.0,
        max_nfev=60,
    )

    assert fit_heur.converged is True
    assert abs(fit_heur.params["j1_mev"] - 155.0) < 4.0
    assert abs(fit_heur.params["j2_mev"] - (-69.75)) < 4.0
    assert fit_heur.rss < 0.2 * fit_const.rss  # Escaped dead-zone local minimum by > 5x RSS
    assert diag["selected_source"] == "heuristic"
    assert diag["heuristic_guess"]["data_category"] == "unverified_prediction"
    assert fit_safe.rss <= min(fit_heur.rss, fit_const.rss) + 1e-9


def test_unsubtracted_x_ge_0_example_and_secno_blind_zero_touch() -> None:
    # 1. Unsubtracted example CSV starting at x=0.0
    assert UNPAIRED_CSV.is_file()
    ds_unp = load_audit_spectra(UNPAIRED_CSV)
    g_unp = estimate_magnon_initial_params([sp.scan for sp in ds_unp.spectra], model="j1j2", zc=1.18)
    assert g_unp.data_category == "unverified_prediction"
    assert g_unp.j1_mev is not None and 20.0 < g_unp.j1_mev < 180.0
    assert g_unp.regime in VALID_SPECTRAL_REGIMES

    # 2. Zero-touch SECNO published experimental blind benchmark
    assert SECNO_FIG2C.is_file()
    ds_secno = load_audit_spectra(SECNO_FIG2C)
    g_secno = estimate_magnon_initial_params([sp.scan for sp in ds_secno.spectra], model="j1j2", zc=1.18, subtracted=True)
    assert g_secno.data_category == "unverified_prediction"
    assert g_secno.regime == "overdamped_broad"
    assert g_secno.j1_mev is not None and 30.0 <= g_secno.j1_mev <= 70.0
    assert g_secno.j2_mev is not None and g_secno.j2_mev < 0.0
    assert 50.0 <= g_secno.gamma_mev <= 160.0

    fit_secno = _fit_joint_model(
        ds_secno.spectra,
        fit_name="secno_heur",
        model_kind="j1j2",
        initial_params={},
        zc=1.18,
        background_order=-1,
        elastic_hwhm_mev=None,
        use_heuristic_init=True,
    )
    assert fit_secno.converged is True
    assert abs(fit_secno.params["j1_mev"] - 49.16) < 0.5
    assert abs(fit_secno.params["j2_mev"] - (-1.20)) < 0.5
    assert abs(fit_secno.params["gamma_mev"] - 91.0) < 1.0


def test_frozen_benchmark_summary_anti_leakage_and_provenance_audit() -> None:
    assert SUMMARY_JSON.is_file(), f"Missing frozen benchmark summary at {SUMMARY_JSON}"
    payload = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    # Anti-leakage gates
    al = payload["anti_leakage"]
    assert al["groups_disjoint"] is True
    assert al["secno_touched_during_training"] is False
    assert al["min_normalized_param_distance"] > 0.08
    assert al["min_normalized_feature_distance"] > 0.08
    assert_group_disjoint(["trA_00", "trA_01"], ["hoB_00", "hoB_01"])
    assert min_normalized_feature_distance(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[2.0, 2.0]])) > 0.08

    # Feature selection pruning caps
    fs = payload["feature_selection"]
    assert len(fs["dataset_candidate_features"]) <= 16
    assert len(fs["single_scan_candidate_features"]) <= 16
    assert fs["regime_tree_max_depth"] <= 3
    assert fs["frozen_artifact_verified_identical"] is True
    for target, info in fs["pruned_models"].items():
        assert 1 <= len(info["selected_features"]) <= 6, f"Too many features for {target}"

    # Provenance categories strictly valid everywhere
    assert payload["data_category"] in VALID_DATA_CATEGORIES
    assert payload["synthetic_holdout_benchmark"]["data_category"] == "synthetic"
    assert payload["synthetic_holdout_benchmark"]["zeroshot_pre_fit"]["data_category"] == "unverified_prediction"
    assert payload["secno_published_blind_benchmark"]["data_category"] == "published_experiment"
    assert payload["secno_published_blind_benchmark"]["heuristic_pre_fit_guess"]["data_category"] == "unverified_prediction"

    # Paired benchmark dominance checks (heuristic/safe-fallback strictly >= baselines in escape rate)
    j1j2 = payload["synthetic_holdout_benchmark"]["j1j2_paired"]
    assert j1j2["heuristic_single"]["local_minimum_escape_rate"] > j1j2["const_default"]["local_minimum_escape_rate"]
    assert j1j2["safe_fallback"]["local_minimum_escape_rate"] >= j1j2["heuristic_single"]["local_minimum_escape_rate"]
    assert j1j2["safe_fallback"]["local_minimum_escape_rate"] >= 0.90
    assert j1j2["heuristic_single"]["median_nfev"] < j1j2["const_default"]["median_nfev"]
    assert j1j2["heuristic_single"]["median_inference_ms"] < 5.0

    secno = payload["secno_published_blind_benchmark"]
    assert secno["j1j2_paired"]["heuristic_single"]["in_global_basin"] is True
    assert secno["j1j2_paired"]["heuristic_single"]["nfev"] < secno["j1j2_paired"]["const_default"]["nfev"]
    assert secno["heuristic_pre_fit_guess"]["median_inference_ms"] < 5.0


def test_cli_rixs_scan_fit_and_audit_init_mode(tmp_path: Path) -> None:
    from mattercu.cli import main

    fit_out = tmp_path / "fit_safe"
    rc_fit = main(
        [
            "rixs-scan",
            "fit",
            str(UNPAIRED_CSV),
            "--out",
            str(fit_out),
            "--init-mode",
            "safe_heuristic",
        ]
    )
    assert rc_fit == 0
    fit_meta = json.loads((fit_out / "run.json").read_text(encoding="utf-8"))
    assert fit_meta["init_mode"] == "safe_heuristic"
    assert (fit_out / "fits.csv").is_file()

    audit_out = tmp_path / "audit_safe"
    rc_audit = main(
        [
            "rixs-scan",
            "audit",
            str(SECNO_FIG2C),
            "--out",
            str(audit_out),
            "--profile-points",
            "5",
            "--top-k",
            "3",
            "--init-mode",
            "safe_heuristic",
        ]
    )
    assert rc_audit == 0
    audit_summary = json.loads((audit_out / "audit_summary.json").read_text(encoding="utf-8"))
    assert abs(audit_summary["baseline_fit"]["params"]["j1_mev"] - 49.16) < 0.6
    assert abs(audit_summary["baseline_fit"]["params"]["j2_mev"] - (-1.20)) < 0.6
