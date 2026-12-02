"""End-to-End Ab-Initio DFT -> Wannier90 -> TB2J -> NickelSim LSWT/RIXS + EDRIXS + Phonopy Benchmark.

Reproduces the CUHK CHPC first-principles validation for infinite-layer NdNiO2
and plots the 4-panel verification figure `fig11_abinitio_ndnio2_e2e.png` from
`benchmarks/results/abinitio_ndnio2_chpc_summary.json`.

Usage:
    python benchmarks/benchmark_abinitio_cluster_e2e.py --prepare /path/to/workdir
    python benchmarks/benchmark_abinitio_cluster_e2e.py --plot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import nickelsim as ns
from nickelsim.electronic import (
    AbInitioPipeline,
    AbInitioWorkflowConfig,
    generate_wannier90_win,
)


def prepare_ndnio2_cluster_decks(
    base_dir: str | Path,
    pseudopotentials: dict[str, str] | None = None,
    hubbard_u_ev: float = 5.0,
) -> dict[str, Path]:
    """Generate the three staged CHPC ab-initio input decks for NdNiO2.

    1. `afm_tb2j`: G-type AFM sqrt(2)xsqrt(2)x1 cell (PBE+U, 32 WFs Ni:d;Nd:d;O:p -> TB2J).
    2. `nm_cf`: Non-magnetic primitive cell (PBE, 5-WF projected Ni:d -> crystal field & EDRIXS).
    3. `phonopy`: Non-magnetic (2,2,1) supercells (QE forces -> Phonopy harmonic phonons).
    """
    root = Path(base_dir)
    root.mkdir(parents=True, exist_ok=True)
    pseudo = pseudopotentials or {
        "Ni": "Ni.pbe-spn-kjpaw_psl.1.0.0.UPF",
        "Nd": "Nd.pbe-spdn-kjpaw_psl.1.0.0.UPF",
        "O": "O.pbe-n-kjpaw_psl.1.0.0.UPF",
    }

    mat_prim = ns.structure.ndnio2()
    sc = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=int)
    mat_afm = mat_prim.make_supercell(sc)
    ni_count = 0
    for s in mat_afm.sites:
        if s.species == "Ni":
            ni_count += 1
            s.label = f"Ni{ni_count}"

    cfg_afm = AbInitioWorkflowConfig(
        prefix="ndnio2_afm",
        pseudopotentials=pseudo,
        num_wann=32,
        num_bands=90,
        projections=["Ni:d", "Nd:d", "O:p"],
        ecutwfc_ry=60.0,
        ecutrho_ry=480.0,
        scf_kgrid=(6, 6, 6),
        nscf_kgrid=(4, 4, 4),
        hubbard_u={"Ni-3d": hubbard_u_ev},
        spin_polarized=True,
        starting_magnetization={"Ni1": 0.6, "Ni2": -0.6, "Nd": 0.0, "O": 0.0},
        exclude_bands="1-20",
        dis_win_min=5.7,
        dis_win_max=23.5,
        dis_froz_min=5.7,
        dis_froz_max=15.2,
        tb2j_rcut_ang=8.0,
    )
    afm_dir = root / "afm_tb2j"
    AbInitioPipeline(mat_afm, cfg_afm).prepare_workdir(afm_dir)

    cfg_nm = AbInitioWorkflowConfig(
        prefix="ndnio2_nm",
        pseudopotentials=pseudo,
        num_wann=5,
        num_bands=36,
        projections=["Ni:d"],
        ecutwfc_ry=60.0,
        ecutrho_ry=480.0,
        scf_kgrid=(8, 8, 6),
        nscf_kgrid=(6, 6, 6),
        hubbard_u=None,
        spin_polarized=False,
        exclude_bands="1-10",
        dis_win_min=10.5,
        dis_win_max=18.5,
        run_phonopy=True,
        phonopy_supercell=(2, 2, 1),
        phonopy_displacement_ang=0.015,
    )
    nm_dir = root / "nm_cf_and_phonopy"
    AbInitioPipeline(mat_prim, cfg_nm).prepare_workdir(nm_dir)
    # Use num_iter=0 projected Wannier functions to preserve exact C4v orbital symmetry
    (nm_dir / "04_wannier90" / "ndnio2_nm.win").write_text(
        generate_wannier90_win(
            mat_prim,
            seedname="ndnio2_nm",
            num_wann=5,
            num_bands=26,
            projections=["Ni:d"],
            mp_grid=(6, 6, 6),
            dis_win_min=10.5,
            dis_win_max=18.5,
            exclude_bands="1-10",
            num_iter=0,
            dis_num_iter=1000,
        ),
        encoding="utf-8",
    )
    return {"afm_dir": afm_dir, "nm_dir": nm_dir}


def plot_abinitio_summary(summary_path: str | Path | None = None, out_path: str | Path | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_dir = Path(__file__).resolve().parent / "results"
    s_path = Path(summary_path) if summary_path else (results_dir / "abinitio_ndnio2_chpc_summary.json")
    data: dict[str, Any] = json.loads(s_path.read_text(encoding="utf-8"))
    png_path = Path(out_path) if out_path else (results_dir / "fig11_abinitio_ndnio2_e2e.png")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), dpi=200)
    plt.rcParams.update({"font.size": 10})

    # Panel (a): Non-magnetic PBE Wannier90 Ni-3d orbital-projected DOS
    ax = axes[0, 0]
    nm = data["nm_5wf_crystal_field_and_edrixs"]
    e_rel = np.asarray(nm["dos_energies_ev"], dtype=float)
    pdos = np.asarray(nm["dos_pdos"], dtype=float)
    dos_tot = np.asarray(nm["dos_total"], dtype=float)
    labels_clean = [r"$d_{z^2}$", r"$d_{xz}, d_{yz}$", None, r"$d_{x^2-y^2}$", r"$d_{xy}$"]
    colors = ["#2b6cb0", "#718096", "#718096", "#c53030", "#2f855a"]
    ax.plot(e_rel, dos_tot, color="#1a202c", lw=1.4, ls="--", alpha=0.7, label="Total Ni 3d")
    for idx in range(5):
        y_vals = pdos[1] + pdos[2] if idx == 1 else pdos[idx]
        if labels_clean[idx] is None:
            continue
        ax.plot(e_rel, y_vals, color=colors[idx], lw=1.8, label=labels_clean[idx])
    ax.axvline(0.0, color="#4a5568", ls=":", lw=1.1)
    ax.set_title(r"(a) QE PBE $\rightarrow$ Wannier90 Ni $3d$ PDOS ($\mathrm{NdNiO}_2$)")
    ax.set_xlabel(r"$E - E_F$ (eV)")
    ax.set_ylabel("PDOS (states / eV / f.u.)")
    ax.set_xlim(-4.5, 1.8)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel (b): TB2J -> NickelSim LSWT magnon dispersion + VirtualSpectrometer RIXS map
    ax = axes[0, 1]
    tb = data["tb2j_afm_32wf"]
    q_h = np.asarray(tb["rixs_mag_q_h"], dtype=float)
    w_mag = np.asarray(tb["rixs_mag_w_mev"], dtype=float)
    imap = np.asarray(tb["rixs_mag_intensity"], dtype=float)
    im = ax.pcolormesh(
        q_h,
        w_mag,
        imap.T,
        shading="auto",
        cmap="magma",
    )
    # Overlay exact LSWT magnon dispersion along H=(0..0.5, 0, 0) from first segment of lswt_energies_mev
    d_all = np.asarray(tb["lswt_distances"], dtype=float)
    w_all = np.asarray(tb["lswt_energies_mev"], dtype=float)
    # First 30 points run Gamma -> (0.5, 0, 0)
    h_seg = np.linspace(0.0, 0.5, 30)
    ax.plot(h_seg, w_all[:30, 0], color="#63b3ed", lw=2.0, ls="--", label=r"LSWT $\omega(\mathbf{q})$")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("RIXS intensity (arb. u.)", fontsize=9)
    ax.set_title(rf"(b) TB2J ($J_1={tb['j1_ns_mev']:.1f}$ meV) $\rightarrow$ LSWT + RIXS")
    ax.set_xlabel(r"Momentum transfer $(H, 0, 0)$ (r.l.u.)")
    ax.set_ylabel(r"Energy loss $\omega$ (meV)")
    ax.set_xlim(float(q_h[0]), float(q_h[-1]))
    ax.set_ylim(0.0, 130.0)
    ax.legend(frameon=False, loc="upper left", labelcolor="white", fontsize=9)

    # Panel (c): Live external EDRIXS vs AtomicRIXSModel Ni L3 dd excitations
    ax = axes[1, 0]
    eloss = np.asarray(nm["eloss_ev"], dtype=float)
    i_ed = np.asarray(nm["edrixs_dd_intensity"], dtype=float)
    i_at = np.asarray(nm["atomic_dd_intensity"], dtype=float)
    i_ed_norm = i_ed / np.max(i_ed) if np.max(i_ed) > 0 else i_ed
    i_at_norm = i_at / np.max(i_at) if np.max(i_at) > 0 else i_at
    ax.plot(eloss, i_at_norm, color="#1a365d", lw=2.2, label="NickelSim AtomicRIXSModel")
    ax.plot(eloss, i_ed_norm, color="#e53e3e", lw=1.6, ls="--", label="External EDRIXS 0.3.0")
    diff_exp = int(np.floor(np.log10(max(nm["max_evals_init_diff_ev"], 1e-16))))
    diff_mant = nm["max_evals_init_diff_ev"] / (10.0 ** diff_exp)
    ax.set_title(
        rf"(c) Ab-Initio Wannier CF $\rightarrow$ Ni $L_3$ RIXS ($\Delta E_{{\max}} = {diff_mant:.2f}\times 10^{{{diff_exp}}}$ eV)"
    )
    ax.set_xlabel("Energy loss (eV)")
    ax.set_ylabel("Normalized RIXS intensity")
    ax.set_xlim(-0.1, 2.5)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    # Panel (d): Real QE forces -> Phonopy harmonic phonon dispersion
    ax = axes[1, 1]
    ph = data["phonopy_qe"]
    dists = np.asarray(ph["distances"], dtype=float)
    freqs = np.asarray(ph["frequencies_thz"], dtype=float)
    for b in range(freqs.shape[1]):
        ax.plot(dists, freqs[:, b], color="#2b6cb0", lw=1.2, alpha=0.88)
    ax.axhline(0.0, color="#4a5568", ls=":", lw=1.0)
    lbl_pairs = ph["labels"]
    if not lbl_pairs and len(dists) == 124:
        lbl_pairs = [(0, "Gamma"), (30, "X"), (61, "M"), (92, "Gamma"), (123, "Z")]
    tick_pos = [dists[idx] for idx, _ in lbl_pairs]
    tick_lbl = [r"$\Gamma$" if lbl == "Gamma" else lbl for _, lbl in lbl_pairs]
    for xtick in tick_pos:
        ax.axvline(xtick, color="#cbd5e0", lw=0.8)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl)
    ax.set_xlabel("High-symmetry phonon path")
    ax.set_title(
        rf"(d) QE Forces $\rightarrow$ Phonopy ($2\times 2\times 1$, $C_V(300\,\mathrm{{K}})={ph['cv_300k_j_k_mol']:.1f}$ J/K/mol)"
    )
    ax.set_ylabel("Frequency (THz)")
    ax.set_xlim(dists[0], dists[-1])
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        r"CUHK CHPC End-to-End Ab-Initio Validation: $\mathrm{NdNiO}_2$ (QE 7.6 $\rightarrow$ Wannier90 3.1 $\rightarrow$ TB2J / EDRIXS / Phonopy)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    return png_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=str, default=None, help="Prepare CHPC input decks in this directory.")
    parser.add_argument("--plot", action="store_true", help="Plot fig11_abinitio_ndnio2_e2e.png from summary JSON.")
    args = parser.parse_args()
    if args.prepare:
        created = prepare_ndnio2_cluster_decks(args.prepare)
        print({k: str(v) for k, v in created.items()})
    if args.plot:
        out = plot_abinitio_summary()
        print("Saved:", out)


if __name__ == "__main__":
    main()
