"""Tests for the RIXS Physics Conclusion Audit Engine (`mattercu rixs-scan audit`)."""

from __future__ import annotations

from collections.abc import Sequence
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
import pytest

from mattercu.inference.magnon_fit import MagnonScan
from mattercu.rixs.scan.audit import (
    AuditDataset,
    HygieneReport,
    LoadedSpectrum,
    audit_magnon_dataset,
    dispersion_j1j2,
    dispersion_j1j2jperp,
    load_audit_spectra,
    recommend_discriminating_points,
)
from mattercu.rixs.scan.cli.audit import (
    add_audit_parser,
    add_fast_plan_parser,
    render_audit_html,
    run_audit,
    run_fast_plan,
)
from mattercu.rixs.scan.fast_planner import (
    build_fast_schedule,
    load_fast_scan_candidates,
)
from mattercu.rixs.scan.scan_design import scan_geometry
from mattercu.rixs.secno_closure import compute_dynamical_magnetic_rixs

REPO_ROOT = Path(__file__).resolve().parents[1]
SECNO_FIG2C = REPO_ROOT / "data" / "benchmarks" / "secno_op_fig2c.csv"


def _make_synthetic_dataset(
    q_hkl_list: list[tuple[float, float, float]],
    poles_mev: np.ndarray,
    *,
    gamma_mev: float = 35.0,
    sigma: float | None = 0.012,
    resolution_mev: float = 60.0,
    temperature_k: float = 30.0,
    two_theta_deg: float | Sequence[float] = 150.0,
    incident_ev: float = 847.5,
    seed: int = 2026,
    has_explicit_l: bool = True,
) -> AuditDataset:
    """Generate synthetic background-subtracted magnetic RIXS spectra with exact DHO forward model."""
    rng = np.random.default_rng(seed)
    if isinstance(two_theta_deg, (int, float, np.floating)):
        tth_list = [float(two_theta_deg)] * len(q_hkl_list)
        nom_tth = float(two_theta_deg)
    else:
        tth_list = [float(t) for t in two_theta_deg]
        assert len(tth_list) == len(q_hkl_list)
        nom_tth = float(np.median(tth_list))
    spectra: list[LoadedSpectrum] = []
    for idx, (q_hkl, w0, tth_i) in enumerate(zip(q_hkl_list, poles_mev, tth_list)):
        x = np.linspace(-90.0, 380.0, 75)
        sig_clean = compute_dynamical_magnetic_rixs(
            x / 1000.0,
            float(w0),
            float(gamma_mev),
            temperature_k=temperature_k,
            instrument_fwhm_ev=resolution_mev / 1000.0,
        )["convolved_intensity"]
        y = sig_clean / float(np.max(sig_clean))
        if sigma is not None:
            y = y + rng.normal(0.0, sigma, size=x.shape)
            s_arr = np.full_like(x, float(sigma))
        else:
            s_arr = None
        scan = MagnonScan(
            q_rlu=tuple(float(v) for v in q_hkl),
            loss_mev=x,
            intensity=y,
            resolution_fwhm_mev=resolution_mev,
            temperature_k=temperature_k,
            sigma=s_arr,
        )
        spectra.append(
            LoadedSpectrum(
                scan_id=f"syn_{idx}",
                scan=scan,
                h=float(q_hkl[0]),
                k=float(q_hkl[1]),
                l_rlu=float(q_hkl[2]),
                two_theta_deg=tth_i,
                incident_ev=incident_ev,
                polarization="pi",
            )
        )
    hygiene = HygieneReport(
        raw_scan_count=len(spectra),
        clean_scan_count=len(spectra),
        has_uncertainties=sigma is not None,
        has_explicit_l=has_explicit_l,
        inferred_subtracted=True,
        energy_unit_converted_from_ev=False,
    )
    return AuditDataset(
        spectra=spectra,
        all_spectra=list(spectra),
        hygiene=hygiene,
        metadata={
            "temperature_k": temperature_k,
            "resolution_mev": resolution_mev,
            "incident_ev": incident_ev,
            "two_theta_deg": nom_tth,
            "polarization": "pi",
        },
    )


def test_synthetic_true_j2_zero_supports_null_model():
    """Known-truth J2=0 dataset must support the null model without falsely claiming large J2."""
    q_list = [
        (0.10, 0.0, 0.42),
        (0.22, 0.0, 0.39),
        (0.35, 0.0, 0.31),
        (0.42, 0.0, 0.24),
        (0.15, 0.15, 0.39),
        (0.25, 0.25, 0.31),
    ]
    poles = dispersion_j1j2(np.array([[h, k] for h, k, _ in q_list]), 75.0, 0.0, zc=1.18)
    ds = _make_synthetic_dataset(q_list, poles, gamma_mev=35.0, sigma=0.015, seed=101)

    res = audit_magnon_dataset(ds, model="j1j2", zc=1.18, subtracted=True, profile_points=11)

    assert res.has_uncertainties is True
    assert res.null_model_supported is True
    assert abs(res.baseline_fit.params["j1_mev"] - 75.0) < 3.0
    assert abs(res.baseline_fit.params["j2_mev"]) < 3.5
    assert res.sign_flip_detected is False
    assert res.degeneracy_detected is False
    assert res.verdict == "ROBUST"
    assert res.baseline_fit.reduced_chi2 is not None
    assert 0.5 < res.baseline_fit.reduced_chi2 < 1.8
    assert res.holdout.mean_pole_mae_mev is not None
    assert res.holdout.mean_pole_mae_mev < 6.0


def test_synthetic_sparse_3point_degeneracy_and_recommended_point_upgrade():
    """Sparse 3-point J1=85, J2=-12 dataset flags degeneracy, recommends high-H (H,0) point, and upgrades after adding it."""
    q_sparse = [
        (0.12, 0.0, 0.42),
        (0.18, 0.18, 0.38),
        (0.25, 0.25, 0.31),
    ]
    poles_sparse = dispersion_j1j2(np.array([[h, k] for h, k, _ in q_sparse]), 85.0, -12.0, zc=1.18)
    ds_sparse = _make_synthetic_dataset(q_sparse, poles_sparse, gamma_mev=30.0, sigma=0.035, seed=202)

    res_before = audit_magnon_dataset(
        ds_sparse,
        model="j1j2",
        zc=1.18,
        subtracted=True,
        incident_ev=847.5,
        two_theta_deg=150.0,
        a_ang=3.86,
        c_ang=3.27,
        min_grazing_deg=10.0,
        profile_points=13,
    )

    assert res_before.degeneracy_detected is True
    assert res_before.verdict == "DEGENERATE_OR_UNIDENTIFIABLE"
    assert len(res_before.recommendations) >= 1

    top = res_before.recommendations[0]
    # Must recommend a high-leverage (H, 0) point near zone boundary with safe grazing >= 10 deg.
    assert top.h >= 0.35
    assert abs(top.k) < 1e-6
    assert top.grazing_out_deg >= 10.0
    assert top.grazing_in_deg >= 10.0
    assert top.separation_mev >= 10.0

    # Add ONE new synthetic spectrum at the exact recommended momentum point and re-audit.
    q_augmented = [*q_sparse, (top.h, top.k, top.l_rlu)]
    poles_aug = dispersion_j1j2(np.array([[h, k] for h, k, _ in q_augmented]), 85.0, -12.0, zc=1.18)
    ds_aug = _make_synthetic_dataset(q_augmented, poles_aug, gamma_mev=30.0, sigma=0.035, seed=202)

    res_after = audit_magnon_dataset(
        ds_aug,
        model="j1j2",
        zc=1.18,
        subtracted=True,
        incident_ev=847.5,
        two_theta_deg=150.0,
        a_ang=3.86,
        c_ang=3.27,
        min_grazing_deg=10.0,
        profile_points=13,
    )

    assert abs(res_after.baseline_fit.params["j1_mev"] - 85.0) < 3.5
    assert abs(res_after.baseline_fit.params["j2_mev"] - (-12.0)) < 3.0
    assert res_after.null_model_supported is False
    assert res_after.degeneracy_detected is False
    assert res_after.verdict == "ROBUST"


def test_synthetic_3d_jperp_vs_gap_degeneracy_recommends_lower_two_theta():
    """Single-2theta=150 deg 3D J_perp vs gap Delta scan flags degeneracy and recommends a lower-2theta point."""
    hk_150 = [(0.06, 0.0), (0.12, 0.0), (0.20, 0.0), (0.30, 0.0), (0.40, 0.0), (0.25, 0.25)]
    q_150 = []
    for h, k in hk_150:
        sg = scan_geometry(h, k, a_ang=3.86, c_ang=3.27, energy_ev=847.5, two_theta_deg=150.0)
        q_150.append((h, k, sg.abs_l_rlu))

    poles_3d = dispersion_j1j2jperp(np.array(q_150), 70.0, -8.0, jperp_mev=5.0, delta_mev=0.0, zc=1.18)
    ds_150 = _make_synthetic_dataset(
        q_150, poles_3d, gamma_mev=32.0, sigma=0.012, two_theta_deg=150.0, incident_ev=847.5, seed=303
    )

    res_before = audit_magnon_dataset(
        ds_150,
        model="j1j2jperp",
        zc=1.18,
        subtracted=True,
        incident_ev=847.5,
        two_theta_deg=150.0,
        a_ang=3.86,
        c_ang=3.27,
        min_grazing_deg=10.0,
        two_theta_range=(17.0, 163.0),
        profile_points=9,
    )

    assert res_before.degeneracy_detected is True
    assert res_before.verdict == "DEGENERATE_OR_UNIDENTIFIABLE"
    assert len(res_before.recommendations) >= 1

    top = res_before.recommendations[0]
    assert 45.0 <= top.two_theta_deg <= 95.0
    assert top.grazing_out_deg >= 10.0
    assert top.grazing_in_deg >= 10.0
    assert top.l_rlu < 0.30
    assert top.separation_mev >= 10.0

    # Adding the recommended lower-2theta measurement (with its actual 2theta metadata) breaks degeneracy!
    q_aug = [*q_150, (top.h, top.k, top.l_rlu)]
    tth_aug = [150.0] * len(q_150) + [top.two_theta_deg]
    poles_aug = dispersion_j1j2jperp(np.array(q_aug), 70.0, -8.0, jperp_mev=5.0, delta_mev=0.0, zc=1.18)
    ds_aug = _make_synthetic_dataset(
        q_aug, poles_aug, gamma_mev=32.0, sigma=0.012, two_theta_deg=tth_aug, incident_ev=847.5, seed=303
    )
    assert ds_aug.spectra[-1].two_theta_deg == pytest.approx(top.two_theta_deg)
    res_after = audit_magnon_dataset(
        ds_aug,
        model="j1j2jperp",
        zc=1.18,
        subtracted=True,
        incident_ev=847.5,
        two_theta_deg=150.0,
        a_ang=3.86,
        c_ang=3.27,
        min_grazing_deg=10.0,
        two_theta_range=(17.0, 163.0),
        profile_points=9,
    )

    # Pure-Delta null hypothesis must now be decisively rejected relative to pure-J_perp.
    pure_jp_rss = res_after.competing_fits["pure_jperp"].rss
    pure_dl_rss = res_after.competing_fits["pure_delta"].rss
    assert pure_dl_rss - pure_jp_rss > 10.0
    assert res_after.null_model_supported is False
    assert res_after.degeneracy_detected is False
    assert abs(res_after.competing_fits["pure_jperp"].params["jperp_mev"] - 5.0) < 1.5
    lo_jp, hi_jp = res_after.profile_band_mev
    jp_best = res_after.baseline_fit.params["jperp_mev"]
    assert lo_jp is not None and hi_jp is not None
    assert lo_jp <= jp_best <= hi_jp


def test_real_secno_benchmark_duplicates_sign_flip_and_cli_outputs(tmp_path: Path):
    """Real SECNO benchmark detects the 2 duplicates, catches J2 sign flip, and writes valid CLI artifacts."""
    assert SECNO_FIG2C.is_file(), f"Missing SECNO benchmark CSV at {SECNO_FIG2C}"
    out_dir = tmp_path / "secno_audit_out"

    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    add_audit_parser(actions)
    args = parser.parse_args(
        [
            "audit",
            str(SECNO_FIG2C),
            "--out",
            str(out_dir),
            "--model",
            "j1j2",
            "--zc",
            "1.18",
            "--incident-ev",
            "847.5",
            "--a-ang",
            "3.86",
            "--c-ang",
            "3.27",
            "--min-grazing-deg",
            "10.0",
        ]
    )
    rc = run_audit(args)
    assert rc == 0

    expected_files = {
        "audit_summary.json",
        "assumptions.csv",
        "profile.csv",
        "recommendations.csv",
        "audit_report.html",
    }
    assert expected_files <= {p.name for p in out_dir.iterdir()}

    # Validate strict JSON (no NaN/Infinity tokens).
    raw_json = (out_dir / "audit_summary.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    summary = json.loads(raw_json)

    # Must catch the exact duplicate pair (0.05, 0) & (0.32, 0) in secno_op_fig2c.csv!
    dropped = set(summary["hygiene"]["dropped_duplicate_ids"])
    assert dropped == {"h0_0.05", "h0_0.32"}
    assert summary["hygiene"]["raw_scan_count"] == 26
    assert summary["hygiene"]["clean_scan_count"] == 24
    assert summary["has_uncertainties"] is False
    assert summary["baseline_fit"]["reduced_chi2"] is None

    # Must catch the real J2 sign flip across fitting assumptions (per_q vs high_q / baseline)!
    assert summary["sign_flip_detected"] is True
    assert summary["null_model_supported"] is True
    assert summary["parameter_span"]["j2_mev"]["min"] < -5.0
    assert summary["parameter_span"]["j2_mev"]["max"] > 5.0
    assert summary["verdict"] in ("SENSITIVE_TO_ASSUMPTIONS", "DEGENERATE_OR_UNIDENTIFIABLE")
    assert summary["runtime_s"] < 25.0

    # Validate CSV tables are non-empty and well-formed.
    for csv_name in ("assumptions.csv", "profile.csv", "recommendations.csv"):
        with (out_dir / csv_name).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) >= 2, f"{csv_name} should contain multiple rows"

    # Validate self-contained zero-CDN offline HTML report with inline SVGs.
    html_text = (out_dir / "audit_report.html").read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert html_text.count("<svg") >= 3
    assert summary["verdict"] in html_text
    assert "h0_0.05" in html_text and "h0_0.32" in html_text
    assert not re.search(r"<(?:script|link)[^>]+https?://", html_text, flags=re.IGNORECASE)

    # Re-running into the same directory must refuse to overwrite previous results.
    with pytest.raises(ValueError, match="fresh output directory"):
        run_audit(args)


def test_geometry_guard_strictly_enforces_ten_degree_grazing_limit():
    """At 847.5 eV, a=3.86, c=3.27, min_grazing_deg=10.0, no recommended point may violate 10 deg grazing."""
    # 2D J1-J2 models pushing toward maximum in-plane H (where grazing exit drops below 10 deg at H>=0.48).
    recs_2d = recommend_discriminating_points(
        lambda q: dispersion_j1j2(q[:, :2], 85.0, -15.0, zc=1.18),
        lambda q: dispersion_j1j2(q[:, :2], 100.0, 0.0, zc=1.18),
        incident_ev=847.5,
        a_ang=3.86,
        c_ang=3.27,
        min_grazing_deg=10.0,
        two_theta_range=(17.0, 163.0),
        top_k=15,
    )
    # 3D J_perp vs Delta models pushing toward minimal 2theta (where grazing exit drops below 10 deg at low 2theta).
    recs_3d = recommend_discriminating_points(
        lambda q: dispersion_j1j2jperp(q, 70.0, -5.0, jperp_mev=6.0, delta_mev=0.0, zc=1.18),
        lambda q: dispersion_j1j2jperp(q, 70.0, -5.0, jperp_mev=0.0, delta_mev=60.0, zc=1.18),
        incident_ev=847.5,
        a_ang=3.86,
        c_ang=3.27,
        min_grazing_deg=10.0,
        two_theta_range=(17.0, 163.0),
        top_k=15,
    )
    assert len(recs_2d) >= 5
    assert len(recs_3d) >= 5

    for rec in [*recs_2d, *recs_3d]:
        assert 17.0 <= rec.two_theta_deg <= 163.0
        assert rec.grazing_out_deg >= 10.0 - 1e-9
        assert rec.grazing_in_deg >= 10.0 - 1e-9
        sg = scan_geometry(
            rec.h,
            rec.k,
            a_ang=3.86,
            c_ang=3.27,
            energy_ev=847.5,
            two_theta_deg=rec.two_theta_deg,
            grazing_exit=True,
        )
        assert sg.grazing_deg >= 10.0 - 1e-9
        assert np.isclose(rec.l_rlu, sg.abs_l_rlu, atol=1e-6)
        assert np.isclose(rec.alpha_deg, sg.geometry.theta_deg, atol=1e-6)


def test_brixs_tsv_loader_ev_conversion_and_hygiene_checks(tmp_path: Path):
    """Loader handles brixs-style TSV with eV loss, comment lines, NaNs, unsorted grid, and duplicates."""
    tsv_path = tmp_path / "brixs_export.tsv"
    x_mev = np.linspace(-60.0, 320.0, 40)
    y_a = compute_dynamical_magnetic_rixs(x_mev / 1000.0, 100.0, 35.0)["convolved_intensity"]
    y_a = y_a / float(np.max(y_a))
    y_b = compute_dynamical_magnetic_rixs(x_mev / 1000.0, 145.0, 35.0)["convolved_intensity"]
    y_b = y_b / float(np.max(y_b))

    lines = [
        "# Exported by brixs 1D RIXS utility",
        "spectrum\tH\tK\tenergy_loss_ev\tcounts\tcounts_err\ttemperature_k\tresolution_mev",
    ]
    # Spectrum 1: unsorted energy grid + one NaN row
    order = list(range(len(x_mev)))
    order[2], order[5] = order[5], order[2]
    for i in order:
        lines.append(f"spec_1\t0.15\t0.0\t{x_mev[i] / 1000.0:.6f}\t{y_a[i]:.6f}\t0.02\t25\t60")
    lines.append("spec_1\t0.15\t0.0\tnan\t0.1\t0.02\t25\t60")
    # Spectrum 2: exact duplicate of spec_1 at same Q (after sorting)
    for i in range(len(x_mev)):
        lines.append(f"spec_1_copy\t0.15\t0.0\t{x_mev[i] / 1000.0:.6f}\t{y_a[i]:.6f}\t0.02\t25\t60")
    # Spectrum 3: clean second momentum with one extreme negative glitch bin
    y_b_neg = y_b.copy()
    y_b_neg[0] = -0.35
    for i in range(len(x_mev)):
        lines.append(f"spec_2\t0.38\t0.0\t{x_mev[i] / 1000.0:.6f}\t{y_b_neg[i]:.6f}\t0.02\t25\t60")

    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ds = load_audit_spectra(tsv_path)
    assert ds.hygiene.energy_unit_converted_from_ev is True
    assert ds.hygiene.has_uncertainties is True
    assert ds.hygiene.nonfinite_removed_rows == 1
    assert "spec_1" in ds.hygiene.unsorted_grid_ids
    assert "spec_2" in ds.hygiene.extreme_negative_ids
    assert ds.hygiene.dropped_duplicate_ids == ["spec_1_copy"]
    assert ds.hygiene.clean_scan_count == 2
    assert np.all(np.diff(ds.spectra[0].scan.loss_mev) > 0)
    assert float(np.max(ds.spectra[0].scan.loss_mev)) == pytest.approx(320.0, abs=1e-3)


def test_unsubtracted_mattercu_example_csv_auto_detection():
    """MatterCU standard unsubtracted CSV auto-detects elastic/background mode and runs cleanly."""
    unpaired = REPO_ROOT / "examples" / "rixs_unpaired.csv"
    assert unpaired.is_file()
    ds = load_audit_spectra(unpaired)
    assert ds.hygiene.inferred_subtracted is False
    assert ds.hygiene.has_uncertainties is False
    res = audit_magnon_dataset(ds, model="j1j2", profile_points=9)
    assert res.subtracted is False
    assert res.baseline_fit.converged is True
    assert any(a.assumption == "background_order_0" for a in res.assumptions)


# ---------------------------------------------------------------------------
# Permanent regression tests for adversarial audit findings B7-B10 & I1/I2/I7/I8
# ---------------------------------------------------------------------------


def test_b7_profile_equivalence_band_includes_optimum_and_brentq_boundaries():
    """B7 counterexample: band MUST include exact optimum (-0.148) with true ~0.64 meV Delta-chi2 width."""
    q_list = [
        (0.10, 0.0, 0.42),
        (0.22, 0.0, 0.39),
        (0.35, 0.0, 0.31),
        (0.42, 0.0, 0.24),
        (0.15, 0.15, 0.39),
        (0.25, 0.25, 0.31),
    ]
    poles = dispersion_j1j2(np.array([[h, k] for h, k, _ in q_list]), 75.0, 0.0, zc=1.18)
    ds = _make_synthetic_dataset(q_list, poles, gamma_mev=35.0, sigma=0.015, seed=101)

    res = audit_magnon_dataset(ds, model="j1j2", zc=1.18, subtracted=True, profile_points=11)
    best_j2 = res.baseline_fit.params["j2_mev"]
    lo, hi = res.profile_band_mev
    width = res.profile_band_width_mev

    assert lo is not None and hi is not None and width is not None
    assert lo <= best_j2 <= hi, f"Optimum {best_j2} fell outside band [{lo}, {hi}]!"
    assert lo <= 0.0 <= hi
    assert 0.45 <= width <= 0.85, f"Expected true ~0.64 meV Delta-chi2 band width, got {width}"
    assert res.profile_band_kind == "delta_chi2_equivalence_band"

    # Both exact optimum and exact null 0.0 must be present in the profile curve.
    scan_vals = [p.scan_value_mev for p in res.profile]
    assert min(abs(v - best_j2) for v in scan_vals) < 1e-6
    assert min(abs(v - 0.0) for v in scan_vals) < 1e-6
    opt_pt = min(res.profile, key=lambda p: abs(p.scan_value_mev - best_j2))
    assert opt_pt.rss <= res.baseline_fit.rss + 1e-9

    # Unweighted mode must clearly label sensitivity_equivalence_band (never imply statistical CI).
    ds_no_sig = _make_synthetic_dataset(q_list, poles, gamma_mev=35.0, sigma=None, seed=101)
    res_no_sig = audit_magnon_dataset(ds_no_sig, model="j1j2", zc=1.18, subtracted=True, profile_points=11)
    lo_u, hi_u = res_no_sig.profile_band_mev
    assert lo_u is not None and hi_u is not None
    assert lo_u <= res_no_sig.baseline_fit.params["j2_mev"] <= hi_u
    assert res_no_sig.profile_band_kind == "sensitivity_equivalence_band"
    html_u = render_audit_html(res_no_sig, input_name="unweighted.csv")
    assert "Sensitivity Equivalence Band (Unweighted)" in html_u
    assert "Profile likelihood curve" not in html_u


def test_b8_small_damping_exact_cache_recovers_gamma_and_valid_stderr():
    """B8a counterexample: unrounded DHO cache recovers gamma=2.0 within 0.1 meV, chi2_red < 1.5, finite SEs."""
    q_list = [
        (0.10, 0.0, 0.42),
        (0.22, 0.0, 0.39),
        (0.35, 0.0, 0.31),
        (0.42, 0.0, 0.24),
        (0.15, 0.15, 0.39),
        (0.25, 0.25, 0.31),
    ]
    poles = dispersion_j1j2(np.array([[h, k] for h, k, _ in q_list]), 75.0, 0.0, zc=1.18)
    ds = _make_synthetic_dataset(q_list, poles, gamma_mev=2.0, sigma=0.01, seed=101)

    res = audit_magnon_dataset(ds, model="j1j2", zc=1.18, subtracted=True, profile_points=11)

    assert res.baseline_fit.converged is True
    assert abs(res.baseline_fit.params["gamma_mev"] - 2.0) < 0.1
    assert res.baseline_fit.reduced_chi2 is not None
    assert res.baseline_fit.reduced_chi2 < 1.5
    assert res.baseline_fit.stderr
    for name, se_val in res.baseline_fit.stderr.items():
        assert se_val is not None and np.isfinite(se_val) and se_val > 0, f"Invalid SE for {name}: {se_val}"
    assert "ILL_CONDITIONED_COVARIANCE" not in res.verdict_flags
    assert res.verdict == "ROBUST"


def test_b8_missing_component_high_reduced_chi2_returns_model_mismatch():
    """B8b counterexample: +8% unmodeled Gaussian peak at 305 meV (sigma=0.005) MUST return MODEL_MISMATCH."""
    q_list = [
        (0.10, 0.0, 0.42),
        (0.22, 0.0, 0.39),
        (0.35, 0.0, 0.31),
        (0.42, 0.0, 0.24),
        (0.15, 0.15, 0.39),
        (0.25, 0.25, 0.31),
    ]
    poles = dispersion_j1j2(np.array([[h, k] for h, k, _ in q_list]), 75.0, 0.0, zc=1.18)
    ds = _make_synthetic_dataset(q_list, poles, gamma_mev=35.0, sigma=0.005, seed=101)
    for sp in ds.spectra:
        x = sp.scan.loss_mev
        sp.scan.intensity[:] = sp.scan.intensity + 0.08 * np.exp(-0.5 * ((x - 305.0) / 18.0) ** 2)

    res = audit_magnon_dataset(ds, model="j1j2", zc=1.18, subtracted=True, profile_points=11)

    assert res.baseline_fit.reduced_chi2 is not None
    assert res.baseline_fit.reduced_chi2 > 15.0
    assert res.baseline_fit.normalized_l2 < 0.10
    assert "HIGH_REDUCED_CHI2" in res.verdict_flags
    assert res.model_mismatch_detected is True
    assert res.verdict == "MODEL_MISMATCH"


def test_b8_unweighted_poor_extrapolation_and_ill_conditioned_never_robust():
    """Unweighted poor extrapolation and rank-deficient covariance must NEVER return ROBUST."""
    q_list = [
        (0.10, 0.0, 0.42),
        (0.22, 0.0, 0.39),
        (0.35, 0.0, 0.31),
        (0.42, 0.0, 0.24),
        (0.15, 0.15, 0.39),
        (0.25, 0.25, 0.31),
    ]
    # Deliberately flat non-magnon poles that violate J1-J2 dispersion across cuts.
    fake_poles = np.array([175.0, 175.0, 175.0, 175.0, 75.0, 75.0])
    ds = _make_synthetic_dataset(q_list, fake_poles, gamma_mev=30.0, sigma=None, seed=404)

    res = audit_magnon_dataset(ds, model="j1j2", zc=1.18, subtracted=True, profile_points=9)
    assert res.verdict != "ROBUST"
    assert ("POOR_EXTRAPOLATION" in res.verdict_flags) or ("HIGH_NORMALIZED_L2" in res.verdict_flags)

    # Rank-deficient 2-scan dataset at identical momentum (H, K): J1 and J2 are collinear -> SE is None.
    q_rank_def = [(0.25, 0.0, 0.35), (0.25, 0.0, 0.35)]
    poles_rd = dispersion_j1j2(np.array([[h, k] for h, k, _ in q_rank_def]), 75.0, 0.0, zc=1.18)
    ds_rd = _make_synthetic_dataset(q_rank_def, poles_rd, gamma_mev=35.0, sigma=0.015, seed=707)
    res_rd = audit_magnon_dataset(ds_rd, model="j1j2", zc=1.18, subtracted=True, profile_points=9)
    assert "ILL_CONDITIONED_COVARIANCE" in res_rd.verdict_flags
    assert res_rd.verdict != "ROBUST"


def test_b9_scale_invariant_duplicates_preserve_small_scale_spectra(tmp_path: Path):
    """B9.1: Two distinct spectra scaled to 1e-5 must BOTH be kept; true 1e-5 duplicate is still caught."""
    csv_path = tmp_path / "small_scale.csv"
    x = np.linspace(-60.0, 320.0, 40)
    y1 = compute_dynamical_magnetic_rixs(x / 1000.0, 95.0, 30.0)["convolved_intensity"]
    y1 = (y1 / float(np.max(y1))) * 1e-5
    y2 = compute_dynamical_magnetic_rixs(x / 1000.0, 165.0, 30.0)["convolved_intensity"]
    y2 = (y2 / float(np.max(y2))) * 1e-5

    lines = ["scan_id,H,K,loss_mev,intensity"]
    for xi, yi in zip(x, y1):
        lines.append(f"s_low,{0.15},{0.0},{xi:.4f},{yi:.12e}")
    for xi, yi in zip(x, y2):
        lines.append(f"s_high,{0.40},{0.0},{xi:.4f},{yi:.12e}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ds = load_audit_spectra(csv_path)
    assert ds.hygiene.clean_scan_count == 2
    assert ds.hygiene.dropped_duplicate_ids == []

    # Now append a genuine near-duplicate of s_low at 1e-5 scale -> must still be detected!
    for xi, yi in zip(x, y1):
        lines.append(f"s_low_dup,{0.15},{0.0},{xi:.4f},{yi * (1.0 + 1e-7):.12e}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ds_dup = load_audit_spectra(csv_path)
    assert ds_dup.hygiene.clean_scan_count == 2
    assert ds_dup.hygiene.dropped_duplicate_ids == ["s_low_dup"]


def test_b9_full_condition_grouping_without_scan_id_preserves_distinct_l(tmp_path: Path):
    """B9.2: Without scan_id, same (direction, H) at L=0.2 vs L=0.4 must stay 2 distinct scans (never merged)."""
    csv_path = tmp_path / "no_scan_id_l.csv"
    x = np.linspace(-60.0, 320.0, 40)
    y_l02 = compute_dynamical_magnetic_rixs(x / 1000.0, 90.0, 30.0)["convolved_intensity"]
    y_l02 = y_l02 / float(np.max(y_l02))
    y_l04 = compute_dynamical_magnetic_rixs(x / 1000.0, 125.0, 30.0)["convolved_intensity"]
    y_l04 = y_l04 / float(np.max(y_l04))

    lines = ["direction,H,L,loss_mev,intensity"]
    for xi, yi in zip(x, y_l02):
        lines.append(f"h0,0.20,0.20,{xi:.4f},{yi:.6f}")
    for xi, yi in zip(x, y_l04):
        lines.append(f"h0,0.20,0.40,{xi:.4f},{yi:.6f}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ds = load_audit_spectra(csv_path)
    assert ds.hygiene.raw_scan_count == 2
    assert ds.hygiene.clean_scan_count == 2
    ls = sorted(sp.l_rlu for sp in ds.spectra)
    assert ls == pytest.approx([0.20, 0.40])
    assert ds.hygiene.unsorted_grid_ids == []


def test_b9_3d_goldstone_filter_preserves_half_half_zero_and_computes_l_first():
    """B9.3: In 3D j1j2jperp, (0.5, 0.5, 0.0) (omega_0=62.4 meV) must NOT be excluded, while (0,0,0) & (0.5,0.5,0.5) are."""
    w_hh0 = float(dispersion_j1j2jperp([[0.5, 0.5, 0.0]], 70.0, 0.0, jperp_mev=5.0, delta_mev=0.0, zc=1.18)[0])
    assert w_hh0 == pytest.approx(62.44, abs=0.2)

    q_3d = [
        (0.50, 0.50, 0.00),  # Must be KEPT (interlayer optical gap ~62.4 meV!)
        (0.10, 0.00, 0.42),
        (0.25, 0.00, 0.36),
        (0.40, 0.00, 0.25),
        (0.25, 0.25, 0.31),
        (0.00, 0.00, 0.00),  # True 3D Goldstone -> excluded
        (0.50, 0.50, 0.50),  # True 3D AFM Goldstone -> excluded
    ]
    poles = dispersion_j1j2jperp(np.array(q_3d), 70.0, 0.0, jperp_mev=5.0, delta_mev=0.0, zc=1.18)
    # Give valid nonzero poles for synthetic generation at the 2 Goldstone nodes (they should be excluded anyway).
    poles_gen = np.where(poles < 1.0, 20.0, poles)
    ds = _make_synthetic_dataset(q_3d, poles_gen, gamma_mev=30.0, sigma=0.015, seed=505, has_explicit_l=True)

    res = audit_magnon_dataset(ds, model="j1j2jperp", zc=1.18, subtracted=True, profile_points=9)
    assert set(res.hygiene.goldstone_excluded_ids) == {"syn_5", "syn_6"}
    assert "syn_0" not in res.hygiene.goldstone_excluded_ids
    kept_ids = {o["scan_id"] for o in res.scan_observations}
    assert "syn_0" in kept_ids

    # Also verify missing explicit L computes coupled kinematic L BEFORE Goldstone filtering:
    # (0.0, 0.0) at 2theta=150 deg has kinematic L ~ 0.43 != 0, so it is NOT a 3D Goldstone node!
    q_no_l = [
        (0.00, 0.00, 0.00),
        (0.12, 0.00, 0.00),
        (0.28, 0.00, 0.00),
        (0.40, 0.00, 0.00),
        (0.25, 0.25, 0.00),
    ]
    l_real = [
        scan_geometry(h, k, a_ang=3.86, c_ang=3.27, energy_ev=847.5, two_theta_deg=150.0).abs_l_rlu
        for h, k, _ in q_no_l
    ]
    poles_no_l = dispersion_j1j2jperp(
        np.array([[h, k, lv] for (h, k, _), lv in zip(q_no_l, l_real)]),
        70.0,
        0.0,
        jperp_mev=5.0,
        delta_mev=0.0,
        zc=1.18,
    )
    ds_no_l = _make_synthetic_dataset(q_no_l, poles_no_l, gamma_mev=30.0, sigma=0.015, seed=506, has_explicit_l=False)
    res_no_l = audit_magnon_dataset(ds_no_l, model="j1j2jperp", zc=1.18, subtracted=True, profile_points=9)
    assert res_no_l.hygiene.goldstone_excluded_ids == []
    assert any(o["scan_id"] == "syn_0" and o["L"] > 0.35 for o in res_no_l.scan_observations)


def test_b10_strict_physical_q_holdout_zero_overlap_and_html_fold_table():
    """B10 + I1: [Q1, Q2, Q2, Q3, Q3, Q4] must have ZERO momentum overlap across folds and render fold table."""
    q1 = (0.10, 0.0, 0.42)
    q2 = (0.22, 0.0, 0.39)
    q3 = (0.35, 0.0, 0.31)
    q4 = (0.44, 0.0, 0.21)
    q_rep = [q1, q2, q2, q3, q3, q4]
    poles = dispersion_j1j2(np.array([[h, k] for h, k, _ in q_rep]), 75.0, -5.0, zc=1.18)
    ds = _make_synthetic_dataset(q_rep, poles, gamma_mev=32.0, sigma=0.015, seed=606)

    res = audit_magnon_dataset(ds, model="j1j2", zc=1.18, subtracted=True, profile_points=9)
    assert res.holdout.n_folds >= 2
    assert res.holdout.n_evaluated_scans == len(q_rep)

    id_to_q = {sp.scan_id: (round(sp.h, 4), round(sp.k, 4), round(sp.l_rlu, 4)) for sp in ds.spectra}
    for fold in res.holdout.folds:
        assert fold.train_ids
        assert fold.held_out_ids
        train_qs = {id_to_q[sid] for sid in fold.train_ids}
        val_qs = {id_to_q[sid] for sid in fold.held_out_ids}
        assert train_qs.isdisjoint(val_qs), f"Momentum overlap in fold {fold.fold}: {train_qs & val_qs}"
        assert fold.valid_holdout_count == fold.n_holdout
        assert fold.pole_mae_mev is not None and np.isfinite(fold.pole_mae_mev)
        assert fold.worst_scan_id in fold.held_out_ids
        assert fold.worst_scan_error_mev is not None and np.isfinite(fold.worst_scan_error_mev)
        assert "j1_mev" in fold.train_params and "j2_mev" in fold.train_params

    # I1: HTML report must render the per-fold holdout breakdown table.
    html_text = render_audit_html(res, input_name="b10.csv")
    assert "Fold Train Parameters" in html_text
    assert "Worst Held-Out Scan" in html_text
    assert res.holdout.folds[0].worst_scan_id in html_text


def test_i2_and_i7_cli_two_theta_cap_top_k_zero_validation_and_fast_plan_handoff(tmp_path: Path):
    """I2 + I7: Default 2theta cap <= nominal, strict --top-k 0, non-finite rejection, and fast-plan handoff."""
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    add_audit_parser(actions)

    # 1. Passing --two-theta-deg 150 without --two-theta-range caps upper 2theta at 150 (never jumps to 163).
    out_cap = tmp_path / "out_cap"
    args_cap = parser.parse_args(
        ["audit", str(SECNO_FIG2C), "--out", str(out_cap), "--two-theta-deg", "150", "--profile-points", "9"]
    )
    assert run_audit(args_cap) == 0
    summary_cap = json.loads((out_cap / "audit_summary.json").read_text(encoding="utf-8"))
    assert summary_cap["kinematics"]["two_theta_range"] == [17.0, 150.0]
    assert len(summary_cap["recommendations"]) >= 1
    assert all(rec["two_theta_deg"] <= 150.0 + 1e-9 for rec in summary_cap["recommendations"])

    # I7: recommendations.csv must feed DIRECTLY into mattercu rixs-scan fast-plan!
    rec_csv = out_cap / "recommendations.csv"
    with rec_csv.open(encoding="utf-8-sig", newline="") as f:
        rec_reader = csv.DictReader(f)
        rec_cols = set(rec_reader.fieldnames or [])
        rec_rows = list(rec_reader)
    required_fast_plan_cols = {
        "scan_id",
        "H",
        "K",
        "L",
        "two_theta_deg",
        "grazing_mode",
        "polarization",
        "exposure_min",
        "info_gain",
        "required",
    }
    assert required_fast_plan_cols <= rec_cols
    assert rec_rows[0]["scan_id"] == "rec_01"

    candidates = load_fast_scan_candidates(rec_csv)
    assert len(candidates) == len(rec_rows)
    sched = build_fast_schedule(
        candidates,
        preset="TPS_41A",
        a_ang=3.86,
        c_ang=3.27,
        incident_ev=847.5,
        budget_hours=6.0,
    )
    assert len(sched.scheduled) >= 1

    # Also verify direct CLI handoff into `mattercu rixs-scan fast-plan`!
    fp_parser = argparse.ArgumentParser()
    fp_actions = fp_parser.add_subparsers(dest="action", required=True)
    add_fast_plan_parser(fp_actions)
    fp_out = tmp_path / "fast_plan_out"
    fp_args = fp_parser.parse_args(
        [
            "fast-plan",
            str(rec_csv),
            "--out",
            str(fp_out),
            "--beamline",
            "TPS_41A",
            "--a-ang",
            "3.86",
            "--c-ang",
            "3.27",
            "--incident-ev",
            "847.5",
            "--budget-hours",
            "6.0",
        ]
    )
    assert run_fast_plan(fp_args) == 0
    assert (fp_out / "schedule.csv").is_file()

    # 2. Explicit --two-theta-range 17 163 overrides cap cleanly.
    out_wide = tmp_path / "out_wide"
    args_wide = parser.parse_args(
        [
            "audit",
            str(SECNO_FIG2C),
            "--out",
            str(out_wide),
            "--two-theta-deg",
            "150",
            "--two-theta-range",
            "17",
            "163",
            "--profile-points",
            "9",
        ]
    )
    assert run_audit(args_wide) == 0
    summary_wide = json.loads((out_wide / "audit_summary.json").read_text(encoding="utf-8"))
    assert summary_wide["kinematics"]["two_theta_range"] == [17.0, 163.0]

    # 3. Strict --top-k 0 returns empty recommendations list and header-only recommendations.csv.
    out_zero = tmp_path / "out_zero"
    args_zero = parser.parse_args(
        ["audit", str(SECNO_FIG2C), "--out", str(out_zero), "--top-k", "0", "--profile-points", "9"]
    )
    assert run_audit(args_zero) == 0
    summary_zero = json.loads((out_zero / "audit_summary.json").read_text(encoding="utf-8"))
    assert summary_zero["recommendations"] == []
    with (out_zero / "recommendations.csv").open(encoding="utf-8-sig", newline="") as f:
        assert list(csv.DictReader(f)) == []

    # 4. Non-finite / invalid kinematic CLI args must raise ValueError cleanly.
    bad_arg_sets = [
        ["--incident-ev", "nan"],
        ["--incident-ev", "inf"],
        ["--incident-ev", "-10"],
        ["--a-ang", "nan"],
        ["--a-ang", "0"],
        ["--c-ang", "inf"],
        ["--min-grazing-deg", "nan"],
        ["--min-grazing-deg", "95"],
    ]
    for idx, extra_flags in enumerate(bad_arg_sets):
        args_bad = parser.parse_args(["audit", str(SECNO_FIG2C), "--out", str(tmp_path / f"bad_{idx}"), *extra_flags])
        with pytest.raises(ValueError):
            run_audit(args_bad)


def test_i8_native_headerless_two_column_brixs_loader(tmp_path: Path):
    """I8: Native headerless 2-column `#`-commented brixs Spectrum.save() files load without losing row 0."""
    x_mev = np.linspace(-60.0, 320.0, 35)
    y_ev = compute_dynamical_magnetic_rixs(x_mev / 1000.0, 115.0, 30.0)["convolved_intensity"]
    y_ev = y_ev / float(np.max(y_ev))

    # Variant A: `# attr: val` comments + whitespace-separated 2-column eV numbers
    brixs_ev = tmp_path / "brixs_native_ev.txt"
    lines_a = [
        "# Exported by brixs Spectrum.save()",
        "# H: 0.25",
        "# K: 0.0",
        "# L: 0.36",
        "# T: 22.0 K",
        "# resolution: 0.055 eV",
        "# units: eV",
    ]
    for xi, yi in zip(x_mev, y_ev):
        lines_a.append(f"{xi / 1000.0:.6f}    {yi:.6f}")
    brixs_ev.write_text("\n".join(lines_a) + "\n", encoding="utf-8")

    ds_a = load_audit_spectra(brixs_ev)
    assert ds_a.hygiene.clean_scan_count == 1
    assert ds_a.hygiene.energy_unit_converted_from_ev is True
    assert ds_a.hygiene.has_explicit_l is True
    sp_a = ds_a.spectra[0]
    assert len(sp_a.scan.loss_mev) == len(x_mev)  # First numeric row MUST NOT be swallowed as header!
    assert sp_a.h == pytest.approx(0.25)
    assert sp_a.k == pytest.approx(0.0)
    assert sp_a.l_rlu == pytest.approx(0.36)
    assert sp_a.scan.temperature_k == pytest.approx(22.0)
    assert sp_a.scan.resolution_fwhm_mev == pytest.approx(55.0)
    assert float(sp_a.scan.loss_mev[0]) == pytest.approx(-60.0, abs=1e-3)

    # Variant B: `# attr = val` comments + comma-separated 2-column meV numbers falling back to CLI defaults
    brixs_mev = tmp_path / "brixs_native_mev.dat"
    lines_b = [
        "# scan_id = ni_spec_hh",
        "# H = 0.20",
        "# K = 0.20",
        "# res = 48.0",
        "# units = meV",
    ]
    for xi, yi in zip(x_mev, y_ev):
        lines_b.append(f"{xi:.4f}, {yi:.6f}")
    brixs_mev.write_text("\n".join(lines_b) + "\n", encoding="utf-8")

    ds_b = load_audit_spectra(brixs_mev, default_temperature_k=15.0, default_l_rlu=0.41)
    assert ds_b.hygiene.clean_scan_count == 1
    assert ds_b.hygiene.energy_unit_converted_from_ev is False
    sp_b = ds_b.spectra[0]
    assert sp_b.scan_id == "ni_spec_hh"
    assert len(sp_b.scan.loss_mev) == len(x_mev)
    assert sp_b.h == pytest.approx(0.20)
    assert sp_b.k == pytest.approx(0.20)
    assert sp_b.l_rlu == pytest.approx(0.41)
    assert sp_b.scan.temperature_k == pytest.approx(15.0)
    assert sp_b.scan.resolution_fwhm_mev == pytest.approx(48.0)

