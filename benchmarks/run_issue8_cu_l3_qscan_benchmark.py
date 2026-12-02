"""Benchmark & Figure 18 generator for Issue #8: Cu L3-edge RIXS q-scan validation & inversion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mattercu.hamiltonian import SpinHamiltonian
from mattercu.rixs import (
    CuL3QScanModel,
    CuL3VirtualSpectrometerInverter,
    create_synthetic_rxis_qscan_fixture,
    load_rxis_qscan_dataset,
    load_rxis_v5_baseline_csv,
)
from mattercu.spectroscopy.kpath import KPath
from mattercu.spectroscopy.lswt import LSWTSolver


def _eval_lswt_at_h(j1: float, j2: float, h_vals: list[float]) -> np.ndarray:
    ham = SpinHamiltonian.heisenberg_square(J1=float(j1), J2=float(j2), spin=0.5, magnetic_cell="sqrt2")
    sc_m = np.asarray(ham.material.metadata["supercell_matrix"], dtype=np.float64)
    h_arr = np.asarray(h_vals, dtype=np.float64)
    qm = np.column_stack([h_arr, h_arr, np.zeros_like(h_arr)]) @ sc_m.T
    kp = KPath(q_rlu=qm, distance=h_arr, tick_positions=[float(h_arr[0])], tick_labels=["HH"], points_rlu=qm[:1])
    res = LSWTSolver(ham).solve(kp, temperature_K=32.0)
    return np.mean(res.energies_mev, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Issue #8 Cu L3 RIXS q-scan benchmark.")
    parser.add_argument("--sco-dir", type=str, default=None, help="Optional path to private SCO_LV_HH_qscan directory.")
    parser.add_argument("--slco-dir", type=str, default=None, help="Optional path to private SLCO_LH_HH_qscan directory.")
    parser.add_argument(
        "--output-json",
        type=str,
        default=str(Path(__file__).resolve().parent / "results" / "issue8_cu_l3_qscan_benchmark.json"),
    )
    parser.add_argument(
        "--output-fig",
        type=str,
        default=str(Path(__file__).resolve().parent / "results" / "fig18_issue8_cu_l3_qscan.png"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    inverter = CuL3VirtualSpectrometerInverter(resolution_fwhm_mev=104.0, temperature_k=32.0)

    if args.sco_dir and args.slco_dir:
        sco_dir = Path(args.sco_dir)
        slco_dir = Path(args.slco_dir)
        ds_sco = load_rxis_qscan_dataset(
            sco_dir / "config_SCO_LV_HH_qscan.json",
            exclude_h_values=(0.035,),
        )
        ds_slco = load_rxis_qscan_dataset(
            slco_dir / "config_SLCO_LH_HH_qscan.json",
            exclude_h_values=(0.035,),
        )
        v5_csv_sco = sco_dir / "all_temperature_selected_parameters_v5.csv"
        v5_sco_rows = load_rxis_v5_baseline_csv(v5_csv_sco) if v5_csv_sco.exists() else []
        data_origin = "local_private_rxis_dataset_aggregate_only"
        tmp_ctx = None
    else:
        tmp_ctx = tempfile.TemporaryDirectory()
        tmp_root = Path(tmp_ctx.name)
        cfg_sco, wb_sco = create_synthetic_rxis_qscan_fixture(
            tmp_root / "sco", dataset_name="SCO_LV_HH_qscan_synthetic",
            j1_true_mev=148.0, j2_true_mev=-6.0, pol_in="sigma", seed=42,
        )
        cfg_slco, wb_slco = create_synthetic_rxis_qscan_fixture(
            tmp_root / "slco", dataset_name="SLCO_LH_HH_qscan_synthetic",
            j1_true_mev=132.0, j2_true_mev=-4.0, pol_in="pi", seed=43,
        )
        ds_sco = load_rxis_qscan_dataset(cfg_sco, workbook_path=wb_sco, exclude_h_values=(0.035,))
        ds_slco = load_rxis_qscan_dataset(cfg_slco, workbook_path=wb_slco, exclude_h_values=(0.035,))
        v5_sco_rows = []
        data_origin = "synthetic_rxis_schema_fixture"

    # Mode A forward baseline (blind theoretical parameters from SrCuO2/La2CuO4 prior scale)
    mode_a_sco = CuL3QScanModel("srcuo2", j1_mev=145.0, j2_mev=-6.0).predict(
        h_values=[s.H for s in ds_sco.scans], pol_in="sigma"
    )
    mode_a_slco = CuL3QScanModel("slco", j1_mev=140.0, j2_mev=-5.0).predict(
        h_values=[s.H for s in ds_slco.scans], pol_in="pi"
    )

    # M5 Virtual-Spectrometer full decomposition (explicitly marked reproduction_or_calibration)
    inv_sco = inverter.fit_dataset(ds_sco)
    inv_slco = inverter.fit_dataset(ds_slco)

    # Cross-dataset transferability: apply SCO-calibrated (J1, J2) blindly to SLCO q-grid
    slco_pred_from_sco = _eval_lswt_at_h(inv_sco.lswt_fit_j1_mev, inv_sco.lswt_fit_j2_mev, inv_slco.h_values)
    transfer_mae_mev = float(np.mean(np.abs(slco_pred_from_sco - np.asarray(inv_slco.fitted_magnon_w0_mev))))
    transfer_max_mev = float(np.max(np.abs(slco_pred_from_sco - np.asarray(inv_slco.fitted_magnon_w0_mev))))

    sco_mode_a_mae = float(np.mean(np.abs(mode_a_sco.magnon_dispersion_mev - np.asarray(inv_sco.fitted_magnon_w0_mev))))
    slco_mode_a_mae = float(np.mean(np.abs(mode_a_slco.magnon_dispersion_mev - np.asarray(inv_slco.fitted_magnon_w0_mev))))

    v5_cmp: dict[str, float] = {}
    if v5_sco_rows:
        v5_by_h = {round(float(r["H"]), 4): float(r["magnon_w0_eV"]) * 1000.0 for r in v5_sco_rows if r.get("H") is not None and r.get("magnon_w0_eV") is not None}
        diffs = [abs(w0 - v5_by_h[round(h, 4)]) for h, w0 in zip(inv_sco.h_values, inv_sco.fitted_magnon_w0_mev) if round(h, 4) in v5_by_h]
        if diffs:
            v5_cmp = {"v5_w0_mae_mev": float(np.mean(diffs)), "v5_w0_max_mev": float(np.max(diffs)), "n_matched": len(diffs)}

    wall_s = round(time.perf_counter() - t0, 3)

    # Construct Figure 18 (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.4), dpi=180)
    plt.subplots_adjust(hspace=0.35, wspace=0.28)

    # (a) Representative q-scan decomposition at highest H (~0.315 or last scan)
    ax = axes[0, 0]
    rep = inv_sco.per_q_details[-1]
    ge = np.asarray(rep["grid_ev"])
    ax.plot(ge, rep["observed_norm"], "o", ms=2.5, color="#333333", alpha=0.65, label=f"Observed H={rep['H']:.3f}")
    ax.plot(ge, rep["fitted_total_norm"], "-", lw=1.8, color="#d62728", label="M5 Total Fit")
    ax.plot(ge, rep["fitted_magnon_norm"], "--", lw=1.5, color="#1f77b4", label="Single Magnon (DHO)")
    ax.plot(ge, rep["fitted_continuum_norm"], ":", lw=1.6, color="#ff7f0e", label="Continuum (Phenom.)")
    ax.set_xlabel("Energy Loss (eV)")
    ax.set_ylabel("Normalized Intensity")
    ax.set_title("(a) Virtual-Spectrometer Spectral Decomposition")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    ax.grid(alpha=0.25)

    # (b) Magnon dispersion w0(H) across SCO & SLCO + cross-dataset transfer
    ax = axes[0, 1]
    ax.plot(inv_sco.h_values, inv_sco.fitted_magnon_w0_mev, "o-", color="#1f77b4", label=f"SCO Inverted (J1={inv_sco.lswt_fit_j1_mev:.1f} meV)")
    ax.plot(inv_sco.h_values, mode_a_sco.magnon_dispersion_mev, "s--", color="#17becf", label="SCO Mode A Prior")
    ax.plot(inv_slco.h_values, inv_slco.fitted_magnon_w0_mev, "^-", color="#d62728", label=f"SLCO Inverted (J1={inv_slco.lswt_fit_j1_mev:.1f} meV)")
    ax.plot(inv_slco.h_values, slco_pred_from_sco, "x:", lw=1.8, color="#9467bd", label=f"SCO->SLCO Transfer (MAE={transfer_mae_mev:.1f} meV)")
    ax.set_xlabel("In-Plane Momentum H = K (r.l.u.)")
    ax.set_ylabel("Magnon Energy (meV)")
    ax.set_title("(b) Cu L3 Magnon Dispersion & Transferability")
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    ax.grid(alpha=0.25)

    # (c) Mode A Cu L3 0.8-3.1 eV dd multiplet excitations
    ax = axes[1, 0]
    ax.plot(mode_a_sco.dd_eloss_ev, mode_a_sco.dd_spectrum, lw=2.0, color="#1f77b4", label="SrCuO2 (sigma, nio6_3d9_ct)")
    ax.plot(mode_a_slco.dd_eloss_ev, mode_a_slco.dd_spectrum, "--", lw=1.8, color="#d62728", label="SLCO (pi, nio6_3d9_ct)")
    for mk in ds_sco.dd_marks_ev:
        ax.axvline(mk, color="#555555", ls=":", lw=1.2)
    ax.set_xlabel("Energy Loss (eV)")
    ax.set_ylabel("Normalized dd Intensity")
    ax.set_title("(c) Mode A Local dd/CT Multiplet Excitations (Cu L3)")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    ax.grid(alpha=0.25)

    # (d) Negative Result: High-energy continuum window residual (0.35-0.75 eV)
    ax = axes[1, 1]
    labels = ["SCO\nSingle-Magnon\nOnly", "SCO\nFull + Phenom.\nContinuum", "SLCO\nSingle-Magnon\nOnly", "SLCO\nFull + Phenom.\nContinuum"]
    vals = [
        inv_sco.single_magnon_only_high_window_rmse,
        inv_sco.continuum_full_model_high_window_rmse,
        inv_slco.single_magnon_only_high_window_rmse,
        inv_slco.continuum_full_model_high_window_rmse,
    ]
    colors = ["#e377c2", "#2ca02c", "#e377c2", "#2ca02c"]
    ax.bar(np.arange(len(labels)), vals, color=colors, width=0.55)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("0.35-0.75 eV Window RMSE")
    ax.set_title("(d) Negative Result: Unexplained Continuum Without Bimagnon")
    ax.grid(axis="y", alpha=0.25)

    out_fig = Path(args.output_fig)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "data_origin": data_origin,
        "wall_time_s": wall_s,
        "sco_mode_a": {
            "wall_time_s": mode_a_sco.wall_time_s,
            "dd_peaks_ev": mode_a_sco.dd_peaks_ev,
            "dispersion_mae_vs_inverted_mev": sco_mode_a_mae,
        },
        "slco_mode_a": {
            "wall_time_s": mode_a_slco.wall_time_s,
            "dd_peaks_ev": mode_a_slco.dd_peaks_ev,
            "dispersion_mae_vs_inverted_mev": slco_mode_a_mae,
        },
        "sco_inversion_summary": {
            "evaluation_class": inv_sco.evaluation_class,
            "lswt_fit_j1_mev": inv_sco.lswt_fit_j1_mev,
            "lswt_fit_j2_mev": inv_sco.lswt_fit_j2_mev,
            "full_model_rmse": inv_sco.full_model_rmse,
            "single_magnon_only_high_window_rmse": inv_sco.single_magnon_only_high_window_rmse,
            "continuum_full_model_high_window_rmse": inv_sco.continuum_full_model_high_window_rmse,
            "h_values": inv_sco.h_values,
            "fitted_magnon_w0_mev": inv_sco.fitted_magnon_w0_mev,
            "v5_csv_comparison": v5_cmp,
        },
        "slco_inversion_summary": {
            "evaluation_class": inv_slco.evaluation_class,
            "lswt_fit_j1_mev": inv_slco.lswt_fit_j1_mev,
            "lswt_fit_j2_mev": inv_slco.lswt_fit_j2_mev,
            "full_model_rmse": inv_slco.full_model_rmse,
            "single_magnon_only_high_window_rmse": inv_slco.single_magnon_only_high_window_rmse,
            "continuum_full_model_high_window_rmse": inv_slco.continuum_full_model_high_window_rmse,
            "h_values": inv_slco.h_values,
            "fitted_magnon_w0_mev": inv_slco.fitted_magnon_w0_mev,
        },
        "cross_dataset_transfer": {
            "sco_j1_j2_applied_to_slco_mae_mev": transfer_mae_mev,
            "sco_j1_j2_applied_to_slco_max_mev": transfer_max_mev,
        },
    }
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if tmp_ctx is not None:
        tmp_ctx.cleanup()

    print(f"Origin: {data_origin}")
    print(f"Saved JSON: {out_json}")
    print(f"Saved Figure: {out_fig}")
    print(
        f"SCO J1={inv_sco.lswt_fit_j1_mev:.2f} meV | SLCO J1={inv_slco.lswt_fit_j1_mev:.2f} meV | "
        f"Transfer MAE={transfer_mae_mev:.2f} meV | Wall={wall_s:.2f}s"
    )
    if v5_cmp:
        print(f"Private v5 baseline comparison: {v5_cmp}")


if __name__ == "__main__":
    main()
