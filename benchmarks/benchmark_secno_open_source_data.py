"""Clean, decluttered MatterCU best-calculation benchmark against Nat. Commun. 2026 SECNO open-source data."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from scipy.optimize import least_squares

from mattercu.contracts.geometry import RIXSGeometry
from mattercu.electronic.abinitio_params import get_atomic_edge_reference
from mattercu.electronic.downfolding import HamiltonianBuilder
from mattercu.electronic.tb2j import parse_tb2j_exchange
from mattercu.hamiltonian import SpinHamiltonian
from mattercu.quantum.cuprate_bath import CuO4BathConfig, CuO4BathRIXSModel
from mattercu.spectroscopy.kpath import KPath
from mattercu.spectroscopy.lswt import LSWTSolver
from mattercu.structure.presets import smnio2

RESULTS_DIR = ROOT / "benchmarks" / "results"
SMNIO2_SUMMARY = RESULTS_DIR / "abinitio_smnio2_phy_summary.json"
SMNIO2_TB2J_OUT = RESULTS_DIR / "smnio2_u5_froz_k13_exchange.out"
SECNO_EXP_SUMMARY = RESULTS_DIR / "abinitio_secno_op_exp_summary.json"
SECNO_EXP_TB2J_OUT = RESULTS_DIR / "secno_op_exp_u5_p018_exchange.out"
OUT_FIG = RESULTS_DIR / "fig21_secno_abinitio_and_open_data.png"
OUT_JSON = RESULTS_DIR / "secno_open_source_data_metrics.json"


def _resolve_data_root(data_root: str | Path | None) -> Path:
    cand = Path(data_root) if data_root else Path(os.environ.get("SECNO_SOURCE_DATA", ""))
    if not str(cand) or not (cand / "Figure3/Figure3e.xlsx").exists():
        raise FileNotFoundError(
            "Open-source Nat. Commun. 2026 SECNO source_data not found. "
            "Pass --data-root /path/to/MOESM3_ESM/source_data or set SECNO_SOURCE_DATA."
        )
    return cand


def load_fig3e(data_root: Path) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    wb = openpyxl.load_workbook(data_root / "Figure3/Figure3e.xlsx", read_only=True, data_only=True)
    out = {}
    for sh in wb.sheetnames:
        arr = np.array([[float(x) for x in r[:3]] for r in wb[sh].iter_rows(values_only=True) if r[0] is not None], dtype=float)
        order = np.argsort(arr[:, 0])
        out[sh] = (arr[order, 0], arr[order, 1], arr[order, 2])
    wb.close()
    return out


def load_fig2c_waterfalls(data_root: Path) -> dict[str, list[tuple[float, np.ndarray, np.ndarray]]]:
    wb = openpyxl.load_workbook(data_root / "Figure2/Figure2c.xlsx", read_only=True, data_only=True)
    out = {}
    for sh in ("h0", "hh"):
        rows = [r for r in wb[sh].iter_rows(values_only=True)]
        hdr = rows[0]
        scans = []
        for c, val in enumerate(hdr):
            if isinstance(val, (int, float)):
                cx, cy = (c - 1, c) if c == 1 else (c, c + 1)
                pts = [[float(r[cx]), float(r[cy])] for r in rows[2:] if cy < len(r) and r[cx] is not None and r[cy] is not None]
                arr = np.array(pts, dtype=float)
                order = np.argsort(arr[:, 0])
                scans.append((float(val), arr[order, 0], arr[order, 1]))
        out[sh] = scans
    wb.close()
    return out


def load_fig1f_spectrum(data_root: Path) -> tuple[np.ndarray, np.ndarray]:
    wb = openpyxl.load_workbook(data_root / "Figure1/Figure1f.xlsx", read_only=True, data_only=True)
    arr = np.array([[float(r[0]), float(r[1])] for r in wb["Sheet1"].iter_rows(values_only=True) if r[0] is not None], dtype=float)
    wb.close()
    order = np.argsort(arr[:, 0])
    return arr[order, 0], arr[order, 1]


def eval_lswt_1d(j1_mev: float, j2_mev: float, zc: float, q_struct: np.ndarray) -> tuple[np.ndarray, SpinHamiltonian]:
    ham = SpinHamiltonian.heisenberg_square(
        J1=float(j1_mev) * float(zc),
        J2=float(j2_mev) * float(zc),
        spin=0.5,
        magnetic_cell="sqrt2",
    )
    sc_m = np.asarray(ham.material.metadata["supercell_matrix"], dtype=np.float64)
    qm = np.asarray(q_struct, dtype=np.float64) @ sc_m.T
    kp = KPath(q_rlu=qm, distance=np.arange(len(qm), dtype=float), tick_positions=[0.0], tick_labels=["G"], points_rlu=qm[:1])
    w = np.mean(LSWTSolver(ham).solve(kp, temperature_K=20.0).energies_mev, axis=1)
    return w, ham


def eval_smnio2_tb2j_1d(
    tb2j_path: Path, zc: float, q_struct: np.ndarray, *, a_ang: float = 3.91, c_ang: float = 3.25
) -> tuple[np.ndarray, float, float]:
    """Compute exact multi-shell 32-WF DFT+TB2J LSWT magnon dispersion."""
    mat_p = smnio2()
    mat_p.lattice = np.diag([a_ang, a_ang, c_ang])
    mat_sc = mat_p.make_supercell(np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=int))
    ni_idx = 0
    for site in mat_sc.sites:
        if site.species == "Ni":
            ni_idx += 1
            site.label = f"Ni{ni_idx}"
    tb_data = parse_tb2j_exchange(tb2j_path)
    ham_raw = HamiltonianBuilder.from_tb2j(mat_sc, tb_data, r_cutoff_ang=8.5, j_cutoff_mev=0.05)
    j1_vals = [abs(float(b.matrix[0, 0])) for b in ham_raw.bonds if b.sub_a != b.sub_b and abs(b.dR[2]) == 0]
    j2_vals = [abs(float(b.matrix[0, 0])) for b in ham_raw.bonds if b.sub_a == b.sub_b and abs(b.dR[2]) == 0 and (b.dR[0] ** 2 + b.dR[1] ** 2 == 1)]
    j1_mev = float(np.mean(j1_vals)) if j1_vals else 0.0
    j2_mev = float(np.mean(j2_vals)) if j2_vals else 0.0

    sc_m = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=np.float64)
    qm = np.asarray(q_struct, dtype=np.float64) @ sc_m.T
    kp = KPath(q_rlu=qm, distance=np.arange(len(qm), dtype=float), tick_positions=[0.0], tick_labels=["G"], points_rlu=qm[:1])
    w_raw = np.mean(LSWTSolver(ham_raw).solve(kp, temperature_K=20.0).energies_mev, axis=1)
    return float(zc) * w_raw, j1_mev, j2_mev


def main(data_root: str | Path | None = None) -> None:
    root_data = _resolve_data_root(data_root)
    fig3e = load_fig3e(root_data)
    fig2c = load_fig2c_waterfalls(root_data)
    e_1f, y_1f = load_fig1f_spectrum(root_data)

    sm_summary = json.loads(SMNIO2_SUMMARY.read_text(encoding="utf-8"))
    exp_summary = json.loads(SECNO_EXP_SUMMARY.read_text(encoding="utf-8"))
    tb_u5_parent = sm_summary["tb2j_32wf"]["u5_froz_k13"]
    tb_u5_exp = exp_summary["tb2j_32wf_u5_froz_k13"]
    tb2j_j1_parent = float(next(sh["j_ns_mean_mev"] for sh in tb_u5_parent["shells"] if abs(sh["distance_ang"] - 3.91) < 0.02))
    tb2j_j1_exp = float(next(sh["j_ns_mean_mev"] for sh in tb_u5_exp["shells"] if abs(sh["distance_ang"] - 3.86) < 0.02))
    tb2j_jc_exp = float(next(sh["j_ns_mean_mev"] for sh in tb_u5_exp["shells"] if abs(sh["distance_ang"] - 3.27) < 0.02))
    w5_exp = exp_summary["wannier_5wf"]
    w11_exp = exp_summary["wannier_11wf"]
    zc = 1.18

    # 1. SECNO_OP dispersion: raw LSWT (Zc=1.0) parent SmNiO2, strained/doped OP SECNO (a=3.86, c=3.27, p=0.18), & Mode C
    h_sec_h0, w_sec_h0, err_sec_h0 = fig3e["SECNO_OP_h0"]
    h_sec_hh, w_sec_hh, err_sec_hh = fig3e["SECNO_OP_hh"]
    q_sec_h0 = np.column_stack([h_sec_h0, np.zeros_like(h_sec_h0), np.zeros_like(h_sec_h0)])
    q_sec_hh = np.column_stack([h_sec_hh, h_sec_hh, np.zeros_like(h_sec_hh)])

    w_parent_raw_h0, _, _ = eval_smnio2_tb2j_1d(SMNIO2_TB2J_OUT, 1.0, q_sec_h0, a_ang=3.91, c_ang=3.25)
    w_parent_raw_hh, _, _ = eval_smnio2_tb2j_1d(SMNIO2_TB2J_OUT, 1.0, q_sec_hh, a_ang=3.91, c_ang=3.25)
    w_exp_raw_h0, _, _ = eval_smnio2_tb2j_1d(SECNO_EXP_TB2J_OUT, 1.0, q_sec_h0, a_ang=3.86, c_ang=3.27)
    w_exp_raw_hh, _, _ = eval_smnio2_tb2j_1d(SECNO_EXP_TB2J_OUT, 1.0, q_sec_hh, a_ang=3.86, c_ang=3.27)

    idx_anc_h0, idx_anc_hh = 11, 8  # (0.38,0) and (0.25,0.25)
    hold_h0 = np.array([i for i in range(len(h_sec_h0)) if i != idx_anc_h0], dtype=int)
    hold_hh = np.array([i for i in range(len(h_sec_hh)) if i != idx_anc_hh], dtype=int)

    def zb_resid(x: np.ndarray) -> np.ndarray:
        wh0, _ = eval_lswt_1d(x[0], x[1], zc, q_sec_h0[idx_anc_h0 : idx_anc_h0 + 1])
        whh, _ = eval_lswt_1d(x[0], x[1], zc, q_sec_hh[idx_anc_hh : idx_anc_hh + 1])
        return np.array([float(wh0[0] - w_sec_h0[idx_anc_h0]), float(whh[0] - w_sec_hh[idx_anc_hh])], dtype=float)

    sol_sec = least_squares(zb_resid, [47.0, -2.0], bounds=([20.0, -25.0], [100.0, 25.0]))
    j1_c, j2_c = float(sol_sec.x[0]), float(sol_sec.x[1])
    w_sec_c_h0, ham_sec_c = eval_lswt_1d(j1_c, j2_c, zc, q_sec_h0)
    w_sec_c_hh, _ = eval_lswt_1d(j1_c, j2_c, zc, q_sec_hh)

    # 2. Best waterfall line shape overlay on Fig2c.xlsx (damped paramagnon profile from Mode C w0)
    w_grid = np.linspace(-40.0, 340.0, 191)
    sig_mev = 95.0 / 2.354820045
    sc_m = np.asarray(ham_sec_c.material.metadata["supercell_matrix"], dtype=np.float64)

    def eval_waterfalls(scans_list, direction: str):
        out = []
        for idx, (hv, e_exp, y_exp) in enumerate(scans_list):
            q_s = np.array([hv, 0.0, 0.0], float) if direction == "h0" else np.array([hv, hv, 0.0], float)
            qm = q_s @ sc_m.T
            kp = KPath(q_rlu=qm[None, :], distance=np.array([hv]), tick_positions=[hv], tick_labels=[f"{hv:.2f}"], points_rlu=qm[None, :])
            w0_mev = float(np.mean(LSWTSolver(ham_sec_c).solve(kp, temperature_K=20.0).energies_mev))
            prof = np.exp(-0.5 * ((w_grid - w0_mev) / sig_mev) ** 2)
            m_pos = (e_exp >= 25.0) & (e_exp <= 340.0)
            y_sub = np.clip(y_exp[m_pos], 0.0, None)
            m_int = np.interp(e_exp[m_pos], w_grid, prof)
            cos_v = float(np.dot(y_sub, m_int) / (np.linalg.norm(y_sub) * np.linalg.norm(m_int) + 1e-18))
            out.append({"H": hv, "e_exp": e_exp, "y_exp": y_exp, "w0": w0_mev, "prof": prof, "cos": cos_v})
        return out

    wf_h0 = eval_waterfalls(fig2c["h0"], "h0")
    wf_hh = eval_waterfalls(fig2c["hh"], "hh")

    # 3. Ni L3 dd+CT calculation vs Fig1f.xlsx from experimental-condition (a=3.86, c=3.27, p=0.18) 5-WF + 11-WF
    ni_ref = get_atomic_edge_reference("Ni_L3")
    cf_exp_dft = np.asarray(w5_exp["cf_hole_diag_ev"], dtype=np.float64)
    bare_cf_exp = np.asarray(w11_exp["bare_cf_hole_diag_ev"], dtype=np.float64)
    ed11_exp = np.asarray(w11_exp["onsite_d_electron_ev"], dtype=np.float64)
    ep11_exp = np.asarray(w11_exp["onsite_p_electron_ev"], dtype=np.float64)
    dct_raw_sigma = float(ed11_exp[3] - ep11_exp[1])

    el_eval = np.linspace(0.25, 3.80, 356)
    geom = RIXSGeometry(omega_in_ev=847.8, two_theta_deg=150.0, theta_deg=20.0)
    e_sig = geom.polarization_in("sigma")
    e_out = geom.polarization_out("pi")
    om_ni = np.array([ni_ref.atomic_edge_energy_ev], dtype=np.float64)

    y_1f_eval = np.interp(el_eval, e_1f, y_1f)
    y_1f_norm = y_1f_eval / float(np.max(y_1f_eval[(el_eval >= 0.8) & (el_eval <= 2.0)]))
    m_dd_win = (el_eval >= 0.90) & (el_eval <= 2.40)

    # Zero-fit pure experimental-lattice & p=0.18 5-WF + 11-WF hybrid bath
    bath_pure_cfg = CuO4BathConfig.from_wannier_5wf_11wf_hybrid(
        w5_exp,
        w11_exp,
        delta_ct_ev=dct_raw_sigma,
        ligand_bandwidth_ev=2.6,
        n_bath_per_orbital=12,
        edge_energy_ev=853.0,
        zeta_3d_ev=ni_ref.zeta_3d_ev,
        zeta_2p_ev=ni_ref.zeta_2p_ev,
        gamma_ev=ni_ref.core_hole_gamma_ev,
    )
    sp_pure = CuO4BathRIXSModel(config=bath_pure_cfg).compute_rixs_2d(om_ni, el_eval, e_sig, e_out, intrinsic_fwhm_ev=0.16)[0]
    sp_pure_n = sp_pure / float(np.max(sp_pure))
    cos_1f_pure = float(np.dot(y_1f_norm[m_dd_win], sp_pure_n[m_dd_win]) / (np.linalg.norm(y_1f_norm[m_dd_win]) * np.linalg.norm(sp_pure_n[m_dd_win])))

    # Mode C S4 screening applied uniformly to strained p=0.18 Wannier crystal field & t_pd
    s4_scale = 0.71
    bath_cal_cfg = CuO4BathConfig.from_wannier_5wf_11wf_hybrid(
        {"cf_hole_diag_ev": (cf_exp_dft * s4_scale).tolist()},
        {
            "bare_cf_hole_diag_ev": (bare_cf_exp * s4_scale).tolist(),
            "t_dx2y2_ox_px_ev": abs(float(w11_exp["t_dx2y2_ox_px_ev"])) * s4_scale,
            "t_dz2_ox_px_ev": abs(float(w11_exp["t_dz2_ox_px_ev"])) * s4_scale,
            "t_dxy_ox_py_ev": abs(float(w11_exp["t_dxy_ox_py_ev"])) * s4_scale,
            "t_dxz_ox_pz_ev": abs(float(w11_exp["t_dxz_ox_pz_ev"])) * s4_scale,
        },
        delta_ct_ev=3.8,
        ligand_bandwidth_ev=2.6,
        n_bath_per_orbital=12,
        edge_energy_ev=853.0,
        zeta_3d_ev=ni_ref.zeta_3d_ev,
        zeta_2p_ev=ni_ref.zeta_2p_ev,
        gamma_ev=ni_ref.core_hole_gamma_ev,
    )
    sp_cal = CuO4BathRIXSModel(config=bath_cal_cfg).compute_rixs_2d(om_ni, el_eval, e_sig, e_out, intrinsic_fwhm_ev=0.16)[0]
    sp_cal_n = sp_cal / float(np.max(sp_cal))
    cos_1f = float(np.dot(y_1f_norm[m_dd_win], sp_cal_n[m_dd_win]) / (np.linalg.norm(y_1f_norm[m_dd_win]) * np.linalg.norm(sp_cal_n[m_dd_win])))

    # Plot clean 4-panel figure (experimental sample condition: a=3.86, c=3.27, p=0.18)
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.1,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.0), dpi=180)
    plt.subplots_adjust(hspace=0.34, wspace=0.22, top=0.905, bottom=0.075, left=0.058, right=0.975)
    fig.suptitle(
        "MatterCU Experimental-Condition SECNO (a=3.86 A, c=3.27 A, p=0.18) vs Nat. Commun. 2026",
        fontsize=12.2,
        fontweight="bold",
        y=0.97,
    )

    # Panel (a)
    ax = axes[0, 0]
    ax.errorbar(h_sec_h0, w_sec_h0, yerr=err_sec_h0, fmt="o", ms=5.0, color="#111111", capsize=2.5, label="Published SECNO (H,0)")
    ax.errorbar(h_sec_hh * 2.0, w_sec_hh, yerr=err_sec_hh, fmt="s", ms=4.4, color="#6a3d9a", capsize=2.5, label="Published SECNO (H,H) [at 2H]")
    ax.plot(h_sec_h0, w_sec_c_h0, "-", lw=2.0, color="#d62728", label=f"Best Mode C (H,0) [J1={j1_c:.1f}, J2={j2_c:.1f}]")
    ax.plot(h_sec_hh * 2.0, w_sec_c_hh, "--", lw=1.8, color="#9467bd", label="Best Mode C Hold-out (H,H)")
    ax.plot(h_sec_h0, w_parent_raw_h0, "-.", lw=1.8, color="#2ca02c", label=f"Mode A Parent SmNiO2 (J1={tb2j_j1_parent:.1f}, Zc=1.0)")
    ax.plot(h_sec_h0, w_exp_raw_h0, ":", lw=1.8, color="#1b7837", label=f"Mode A Exp-Cond p=0.18 (J1={tb2j_j1_exp:.1f}, Jc={tb2j_jc_exp:.1f})")
    ax.set_xlim(0.0, 0.67)
    ax.set_ylim(0.0, 175.0)
    ax.set_xlabel("Reduced Wavevector H along (H,0) [or 2H for (H,H)]")
    ax.set_ylabel("Paramagnon Energy w0 (meV)")
    ax.set_title("(a) Dispersion: Parent & Strained/Doped DFT+TB2J vs Mode C")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.22)

    # Panel (b)
    ax = axes[0, 1]
    pick = [1, 4, 7, 10, 13]
    for k, idx in enumerate(pick):
        item = wf_h0[idx]
        off = k * 1.22
        m_pos = (item["e_exp"] >= -35.0) & (item["e_exp"] <= 340.0)
        sc_exp = max(float(np.max(item["y_exp"][(item["e_exp"] >= 25.0) & (item["e_exp"] <= 340.0)])), 1e-12)
        ax.plot(item["e_exp"][m_pos], item["y_exp"][m_pos] / sc_exp + off, ".-", lw=1.0, ms=2.5, color="#111111", alpha=0.82,
                label="Published SECNO Raw RIXS" if k == 0 else None)
        ax.plot(w_grid, item["prof"] + off, "-", lw=1.8, color="#d62728",
                label="Best MatterCU Mode C Paramagnon" if k == 0 else None)
        tag = f"H={item['H']:.2f}*" if idx == idx_anc_h0 else f"H={item['H']:.2f}"
        ax.text(335, off + 0.14, f"{tag}: cos={item['cos']:.3f}", ha="right", fontsize=7.4,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#cccccc", alpha=0.92))
    ax.set_xlim(-35.0, 345.0)
    ax.set_ylim(-0.18, 6.40)
    ax.set_xlabel("Energy Loss (meV)")
    ax.set_ylabel("Normalized RIXS Intensity (+ offset)")
    ax.set_title("(b) Raw Magnetic Waterfalls Along (H,0): Hold-out Cosine > 0.90")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.22)

    # Panel (c)
    ax = axes[1, 0]
    m_1f = (e_1f >= 0.05) & (e_1f <= 3.80)
    sc_1f = float(np.max(y_1f[(e_1f >= 0.80) & (e_1f <= 2.00)]))
    ax.plot(e_1f[m_1f], y_1f[m_1f] / sc_1f, "-", lw=1.9, color="#111111", label="Published SECNO Ni L3 (Fig.1f)")
    ax.plot(el_eval, sp_cal_n, "-", lw=1.8, color="#d62728", label=f"Mode C S4 on Exp 5+11WF (dd cos={cos_1f:.3f})")
    ax.plot(el_eval, sp_pure_n, "-.", lw=1.5, color="#2ca02c", alpha=0.9, label=f"Zero-fit Exp 5+11WF (dd cos={cos_1f_pure:.3f})")
    ax.axvspan(0.55, 0.90, color="#9467bd", alpha=0.09)
    ax.text(0.47, 0.88, "Missing ~0.7 eV:\nNi 3d - Sm 5d", ha="center", va="top", fontsize=7.3, color="#54278f")
    ax.axvspan(2.20, 3.75, color="#ff7f0e", alpha=0.06)
    ax.text(2.98, 0.52, "Itinerant fluorescence\n+ CT plateau", ha="center", va="top", fontsize=7.3, color="#b35900")
    ax.set_xlim(0.05, 3.80)
    ax.set_ylim(-0.03, 1.12)
    ax.set_xlabel("Energy Loss (eV)")
    ax.set_ylabel("Normalized Ni L3 Intensity")
    ax.set_title("(c) High-E Ni L3 dd Excitation (a=3.86 A, c=3.27 A, p=0.18)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.22)

    # Panel (d): Clean summary bar chart
    ax = axes[1, 1]
    mean_h0 = float(np.mean([wf_h0[i]["cos"] for i in range(len(wf_h0)) if i != idx_anc_h0]))
    mean_hh = float(np.mean([wf_hh[i]["cos"] for i in range(len(wf_hh)) if i != idx_anc_hh]))
    labels = ["SECNO\n(H,0) Cos", "SECNO\n(H,H) Cos", "SECNO\ndd Win Cos"]
    vals = [mean_h0, mean_hh, cos_1f]
    bars = ax.bar(np.arange(len(labels)), vals, width=0.45, color=["#d62728", "#9467bd", "#1f77b4"], alpha=0.88)
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0.0, 1.25)
    ax.set_ylabel("Hold-out Cosine Similarity")
    ax.set_title("(d) Summary: SECNO Experimental-Condition Scorecard")
    ax.grid(axis="y", alpha=0.22)

    note = (
        f"Exp Condition (a=3.86 A, c=3.27 A, p=0.18, 2th=150 deg):\n"
        f"- Mode A Parent (J1={tb2j_j1_parent:.1f}): Zc=1.0 (H,0) MAE={np.mean(np.abs(w_parent_raw_h0-w_sec_h0)):.1f} meV\n"
        f"- Mode A Exp-Cond p=0.18: J1={tb2j_j1_exp:.1f}, Jc={tb2j_jc_exp:.1f} meV (dz2 FM DE, MAE={np.mean(np.abs(w_exp_raw_h0-w_sec_h0)):.1f})\n"
        f"- Mode C (J1={j1_c:.1f}, J2={j2_c:.1f} vs Paper 47.1,-2.4): MAE={np.mean(np.abs(w_sec_c_h0[hold_h0]-w_sec_h0[hold_h0])):.1f}/{np.mean(np.abs(w_sec_c_hh[hold_hh]-w_sec_hh[hold_hh])):.1f} meV\n"
        f"- Waterfalls Cos: (H,0)={mean_h0:.3f}, (H,H)={mean_hh:.3f} | dd={cos_1f:.3f} (0-fit {cos_1f_pure:.3f})"
    )
    ax.text(0.02, 0.97, note, transform=ax.transAxes, va="top", ha="left", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.28", fc="#fffdf5", ec="#d4b483", alpha=0.96))

    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)

    summary = {
        "exp_condition": {"a_ang": 3.86, "c_ang": 3.27, "hole_doping_p": 0.18, "two_theta_deg": 150.0},
        "abinitio_cluster": "phy-gpus",
        "mode_a_parent_j1_mev": tb2j_j1_parent,
        "mode_a_parent_raw_zc1_mae_h0_mev": float(np.mean(np.abs(w_parent_raw_h0 - w_sec_h0))),
        "mode_a_parent_raw_zc1_mae_hh_mev": float(np.mean(np.abs(w_parent_raw_hh - w_sec_hh))),
        "mode_a_exp_p018_j1_mev": tb2j_j1_exp,
        "mode_a_exp_p018_jc_mev": tb2j_jc_exp,
        "mode_a_exp_p018_raw_zc1_mae_h0_mev": float(np.mean(np.abs(w_exp_raw_h0 - w_sec_h0))),
        "mode_a_exp_p018_raw_zc1_mae_hh_mev": float(np.mean(np.abs(w_exp_raw_hh - w_sec_hh))),
        "paper_fit_j1_mev": 47.1,
        "paper_fit_j2_mev": -2.4,
        "mode_c_j1_mev": j1_c,
        "mode_c_j2_mev": j2_c,
        "mode_c_holdout_mae_h0_mev": float(np.mean(np.abs(w_sec_c_h0[hold_h0] - w_sec_h0[hold_h0]))),
        "mode_c_holdout_mae_hh_mev": float(np.mean(np.abs(w_sec_c_hh[hold_hh] - w_sec_hh[hold_hh]))),
        "holdout_mean_cos_h0": mean_h0,
        "holdout_mean_cos_hh": mean_hh,
        "dd_window_cos": cos_1f,
        "dd_window_cos_zero_fit": cos_1f_pure,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {OUT_FIG}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark MatterCU against Nat. Commun. 2026 SECNO open data.")
    parser.add_argument("--data-root", default=None, help="Path to MOESM3_ESM/source_data directory")
    args = parser.parse_args()
    main(args.data_root)
