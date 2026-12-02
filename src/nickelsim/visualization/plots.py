"""Publication-quality scientific plotting utilities for NickelSim."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nickelsim.montecarlo.analysis import estimate_tc_binder_crossing
from nickelsim.montecarlo.metropolis import MonteCarloScanResult
from nickelsim.phase.diagram import PhaseDiagramResult
from nickelsim.spectroscopy.fft_sqw import DynamicalStructureFactorResult
from nickelsim.spectroscopy.lswt import LSWTResult


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
            "axes.linewidth": 0.9,
        }
    )


def plot_lswt_spectrum(
    lswt_result: LSWTResult,
    omega_grid: np.ndarray | None = None,
    fwhm_mev: float = 4.0,
    intensity: np.ndarray | None = None,
    title: str | None = None,
    ax: Any = None,
    save_path: str | Path | None = None,
    vmax: float | None = None,
) -> tuple[Any, Any]:
    """Plot broadened LSWT intensity map S(q, omega) with overlaid dispersion curves."""
    _apply_pub_style()
    if omega_grid is None:
        e_max = max(float(np.max(lswt_result.energies_mev)) * 1.15, 10.0)
        omega_grid = np.linspace(0.0, e_max, 240)

    if intensity is None:
        spec = lswt_result.broadened_spectrum(omega_grid, fwhm_mev=fwhm_mev)
    else:
        spec = np.asarray(intensity, dtype=np.float64)

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
    else:
        fig = ax.figure

    x = lswt_result.kpath.distance if lswt_result.kpath is not None else np.arange(len(lswt_result.q_rlu))
    X, Y = np.meshgrid(x, omega_grid, indexing="ij")
    if vmax is None:
        vmax = float(np.percentile(spec, 98.5)) if np.max(spec) > 0 else 1.0
    mesh = ax.pcolormesh(X, Y, spec, shading="auto", cmap="inferno", vmin=0.0, vmax=vmax)
    fig.colorbar(mesh, ax=ax, label="Intensity [arb. u.]")

    for band in range(lswt_result.energies_mev.shape[1]):
        ax.plot(x, lswt_result.energies_mev[:, band], color="cyan", lw=1.1, ls="--", alpha=0.85)

    if lswt_result.kpath is not None:
        ax.set_xticks(lswt_result.kpath.tick_positions)
        ax.set_xticklabels(lswt_result.kpath.tick_labels)
        for xp in lswt_result.kpath.tick_positions[1:-1]:
            ax.axvline(xp, color="white", lw=0.7, alpha=0.6)

    ax.set_ylabel("Energy $\\hbar\\omega$ [meV]")
    ax.set_ylim(float(omega_grid[0]), float(omega_grid[-1]))
    cat = lswt_result.metadata.get("data_category", "")
    default_title = f"LSWT Spin-Wave Spectrum ({cat})" if cat else "LSWT Spin-Wave Spectrum"
    ax.set_title(title or default_title)

    if created_fig:
        fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, ax


def plot_dynamical_structure_factor(
    fft_result: DynamicalStructureFactorResult,
    kpath_distance: np.ndarray | None = None,
    tick_positions: list[float] | None = None,
    tick_labels: list[str] | None = None,
    lswt_overlay: LSWTResult | None = None,
    e_max: float | None = None,
    title: str | None = None,
    ax: Any = None,
    save_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Plot FFT dynamical structure factor S(q, omega) with optional LSWT dispersion overlay."""
    _apply_pub_style()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
    else:
        fig = ax.figure

    x = kpath_distance if kpath_distance is not None else np.arange(len(fft_result.q_rlu))
    w = fft_result.energies_mev
    spec = fft_result.s_trace
    if e_max is not None:
        mask = w <= e_max
        w = w[mask]
        spec = spec[:, mask]

    X, Y = np.meshgrid(x, w, indexing="ij")
    vmax = float(np.percentile(spec, 99.0)) if np.max(spec) > 0 else 1.0
    mesh = ax.pcolormesh(X, Y, spec, shading="auto", cmap="magma", vmin=0.0, vmax=max(vmax, 1e-12))
    fig.colorbar(mesh, ax=ax, label=r"$S(\mathbf{q}, \omega)$ [meV$^{-1}$]")

    if lswt_overlay is not None:
        x_lswt = lswt_overlay.kpath.distance if lswt_overlay.kpath is not None else x
        for band in range(lswt_overlay.energies_mev.shape[1]):
            ax.plot(
                x_lswt,
                lswt_overlay.energies_mev[:, band],
                color="cyan",
                lw=1.3,
                ls="--",
                label="Colpa LSWT" if band == 0 else None,
            )
        ax.legend(loc="upper right", frameon=True)

    if tick_positions is not None and tick_labels is not None:
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels)
        for xp in tick_positions[1:-1]:
            ax.axvline(xp, color="white", lw=0.7, alpha=0.6)

    ax.set_ylabel("Energy $\\hbar\\omega$ [meV]")
    ax.set_title(title or "Classical LLG Dynamical Structure Factor $S(\\mathbf{q}, \\omega)$")

    if created_fig:
        fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, ax


def plot_mc_thermodynamics(
    scan: MonteCarloScanResult,
    use_kbt: bool = True,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Plot energy, specific heat, order parameter, and susceptibility vs temperature."""
    _apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.4), sharex=True)
    x = scan.kBT_mev if use_kbt else scan.temperatures_K
    xlabel = r"$k_B T$ [meV]" if use_kbt else "Temperature [K]"

    axes[0, 0].errorbar(x, scan.array("energy_per_site"), yerr=scan.array("energy_err"), fmt="o-", ms=4)
    axes[0, 0].set_ylabel(r"Energy / site [meV]")

    axes[0, 1].errorbar(x, scan.array("specific_heat"), yerr=scan.array("specific_heat_err"), fmt="s-", ms=4, color="#d95f02")
    axes[0, 1].set_ylabel(r"Specific heat $C_v / k_B$")

    ord_type = scan.results[0].metadata.get("order_parameter", "staggered")
    m_attr = "staggered_magnetization" if ord_type == "staggered" else "magnetization"
    m_err = "staggered_magnetization_err" if ord_type == "staggered" else "magnetization_err"
    axes[1, 0].errorbar(x, scan.array(m_attr), yerr=scan.array(m_err), fmt="^-", ms=4, color="#1b9e77")
    axes[1, 0].set_ylabel(r"Order parameter $\langle |m| \rangle$")
    axes[1, 0].set_xlabel(xlabel)

    axes[1, 1].errorbar(x, scan.array("susceptibility"), yerr=scan.array("susceptibility_err"), fmt="d-", ms=4, color="#7570b3")
    axes[1, 1].set_ylabel(r"Susceptibility $\chi$")
    axes[1, 1].set_xlabel(xlabel)

    if title:
        fig.suptitle(title, y=0.99)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, axes


def plot_binder_crossings(
    scans_by_L: dict[int, MonteCarloScanResult],
    tc_ref_kbt: float | None = None,
    title: str | None = None,
    ax: Any = None,
    save_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Plot Binder cumulant U4 vs k_B T across lattice sizes L with crossing estimate."""
    _apply_pub_style()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(6.2, 4.4))
    else:
        fig = ax.figure

    sizes = sorted(scans_by_L.keys())
    temps_kbt = scans_by_L[sizes[0]].kBT_mev
    u_by_L = {L: scans_by_L[L].array("binder_cumulant") for L in sizes}
    err_by_L = {L: scans_by_L[L].array("binder_err") for L in sizes}

    for L in sizes:
        ax.errorbar(temps_kbt, u_by_L[L], yerr=err_by_L[L], fmt="o-", ms=4, capsize=2, label=f"$L={L}$")

    try:
        tc_est, tc_err, _ = estimate_tc_binder_crossing(temps_kbt, u_by_L, err_by_L)
        ax.axvline(tc_est, color="black", ls="-", lw=1.2, label=f"Est. $T_c = {tc_est:.3f} \\pm {tc_err:.3f}$")
    except RuntimeError:
        pass

    if tc_ref_kbt is not None:
        ax.axvline(tc_ref_kbt, color="crimson", ls="--", lw=1.2, label=f"Ref. $T_c = {tc_ref_kbt:.4f}$")

    ax.set_xlabel(r"$k_B T$ [meV]")
    ax.set_ylabel(r"Binder Cumulant $U_4$")
    ax.set_title(title or "Finite-Size Binder Cumulant Crossing")
    ax.legend(frameon=True)

    if created_fig:
        fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, ax


def plot_phase_diagram(
    phase_result: PhaseDiagramResult,
    field: str = "order_grid",
    use_kbt: bool = True,
    title: str | None = None,
    ax: Any = None,
    save_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Plot 2D parameter-temperature phase diagram heatmap with extracted Tc boundary."""
    _apply_pub_style()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(6.4, 4.5))
    else:
        fig = ax.figure

    y = phase_result.kBT_mev if use_kbt else phase_result.temperatures_K
    x = phase_result.param_values
    z = getattr(phase_result, field)
    X, Y = np.meshgrid(x, y, indexing="ij")
    mesh = ax.pcolormesh(X, Y, z, shading="auto", cmap="viridis")
    fig.colorbar(mesh, ax=ax, label=field.replace("_", " "))

    tc_vals = np.array([b.tc_kbt_mev if use_kbt else b.tc_K for b in phase_result.boundaries])
    tc_errs = np.array([b.tc_err_kbt_mev if use_kbt else b.tc_err_K for b in phase_result.boundaries])
    ax.errorbar(
        x,
        tc_vals,
        yerr=tc_errs,
        fmt="o-",
        color="white",
        ecolor="lightgray",
        ms=4,
        capsize=2.5,
        lw=1.4,
        label=r"Extracted $T_c$",
    )

    ax.set_xlabel(phase_result.param_name)
    ax.set_ylabel(r"$k_B T$ [meV]" if use_kbt else "Temperature [K]")
    ax.set_title(title or f"Magnetic Phase Diagram vs {phase_result.param_name}")
    ax.legend(frameon=True)

    if created_fig:
        fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig, ax
