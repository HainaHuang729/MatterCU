"""SECNO local and magnetic RIXS closure against Yan et al., doi:10.1038/s41467-026-73083-3.

The optional root is the checkout containing benchmarks/results and data/benchmarks.
Archive inputs, independent model assumptions and SECNO calibration have separate provenance.
Energies in the local response are in eV. Spin Hamiltonians and reported magnetic widths use meV.
"""

from __future__ import annotations

import csv
import json
import sysconfig
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import quad, trapezoid
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.geometry import RIXSGeometry
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.correlated.ed_impurity import AndersonImpurityModel
from mattercu.electronic.abinitio_params import get_atomic_edge_reference
from mattercu.electronic.downfolding import HamiltonianBuilder
from mattercu.hamiltonian.spin import SpinHamiltonian
from mattercu.quantum.cuprate_bath import CuO4BathConfig, CuO4BathRIXSModel
from mattercu.spectroscopy.kpath import KPath
from mattercu.spectroscopy.lswt import LSWTResult, LSWTSolver, UnstableMagneticStateError
from mattercu.structure.presets import smnio2

_PARENT = "abinitio_smnio2_phy_summary.json"
_OP = "abinitio_secno_op_exp_summary.json"
_BASELINE = "secno_open_source_data_metrics.json"
_MODE_A = "zero_target_fit_ab_initio"
_MODE_C = "target_calibrated_not_blind"
_PAPER = "10.1038/s41467-026-73083-3"
_FWHM = np.sqrt(8 * np.log(2))
_BOUNDARY_Q = [[0.5, 0, 0], [0.25, 0.25, 0]]
_BOUNDARY_KEYS = ("h0_0p5", "hh_0p25")
_MEASURED_ANCHORS = (("h0", 0.44), ("hh", 0.25))

__all__ = [
    "evaluate_secno_exchange_closure",
    "evaluate_secno_dd_ct_ablation",
    "compute_dynamical_magnetic_rixs",
    "evaluate_secno_dynamical_waterfalls",
]


def _repo(root: Path | None) -> Path:
    if root is not None:
        return Path(root)
    checkout = Path(__file__).resolve().parents[3]
    if (checkout / "benchmarks" / "results" / _OP).is_file():
        return checkout
    return Path(sysconfig.get_path("data")) / "share" / "mattercu"


def _archive(root: Path, name: str) -> dict:
    return json.loads((root / "benchmarks" / "results" / name).read_text(encoding="utf-8"))


def _data_rows(root: Path, name: str):
    with (root / "data" / "benchmarks" / name).open(encoding="utf-8") as stream:
        yield from csv.DictReader(line for line in stream if not line.startswith("#"))


@dataclass(frozen=True)
class _Scan:
    direction: str
    h_profile: float
    h_pole: float
    l_rlu: float
    alpha: float
    pole: float
    pole_error: float
    maximum: float

    def q(self, h: float, l_rlu: float) -> list[float]:
        return [h, h if self.direction == "hh" else 0.0, l_rlu]

    @property
    def holdout(self) -> bool:
        return (self.direction, self.h_pole) not in {("h0", 0.38), ("hh", 0.25)}


def _scans(root: Path) -> list[_Scan]:
    keys = ("h_fig2c_rlu", "h_fig3e_rlu", "l_rlu", "alpha_deg", "pole_mev", "pole_error_mev", "maximum_mev")
    return [
        _Scan(row["direction"], *(float(row[k]) for k in keys))
        for row in _data_rows(root, "secno_op_scan_conditions.csv")
    ]


def _spin_waves(ham: SpinHamiltonian, q: Sequence[Sequence[float]]) -> LSWTResult:
    """Structural r.l.u. to the magnetic cell, with the Bose factor left to the response."""
    qm = np.asarray(q) @ np.asarray(ham.material.metadata["supercell_matrix"]).T
    path = KPath(qm, np.arange(len(qm), dtype=float), [0.0], ["start"], qm[:1])
    return LSWTSolver(ham).solve(path, temperature_K=0.0)


def _lswt(ham: SpinHamiltonian, q: Sequence[Sequence[float]]) -> np.ndarray:
    return _spin_waves(ham, q).energies_mev.mean(axis=1)


def _square(j1: float, j2: float) -> SpinHamiltonian:
    return SpinHamiltonian.heisenberg_square(J1=j1, J2=j2, spin=0.5, magnetic_cell="sqrt2")


def _dispersion(ham: SpinHamiltonian, scans: list[_Scan], zc: float) -> dict:
    # Reproduce the archived L=0 comparison. The one-band magnetic model is strictly 2D.
    energies = zc * _lswt(ham, [s.q(s.h_pole, 0) for s in scans] + _BOUNDARY_Q)
    boundary = energies[-2:]
    measured = np.array([s.pole for s in scans])
    i_x, i_m = (
        next(i for i, s in enumerate(scans) if (s.direction, s.h_pole) == key) for key in _MEASURED_ANCHORS
    )
    ref = measured[[i_x, i_m]]
    paths = {}
    for direction in ("h0", "hh"):
        idx = [i for i, s in enumerate(scans) if s.direction == direction]
        error = np.abs(energies[idx] - measured[idx])
        paths[direction] = {
            "h_rlu": [scans[i].h_pole for i in idx],
            "energy_mev": energies[idx].tolist(),
            "mae_mev": float(error.mean()),
            "conditional_holdout_mae_mev": float(error[[scans[i].holdout for i in idx]].mean()),
        }
    return {
        "zc": zc,
        "paths": paths,
        "measured_anchor_energies_mev": energies[[i_x, i_m]].tolist(),
        "boundary_mev": dict(zip(_BOUNDARY_KEYS, boundary.tolist())),
        "boundary_proxy_mae_mev": float(np.abs(boundary - ref).mean()),
        "measured_anchor_mae_mev": float(np.abs(energies[[i_x, i_m]] - ref).mean()),
    }


def _hoppings(op: dict, parent: dict) -> tuple[float, float, str]:
    w5 = op["wannier_5wf"]
    source = _OP if "t_nnn_dx2y2_ev" in w5 else _PARENT
    t2 = (op if source == _OP else parent)["wannier_5wf"]["t_nnn_dx2y2_ev"]
    return float(w5["t_nn_x_dx2y2_ev"]), float(t2), source


def _strong_coupling(t1: float, t2: float, u: float) -> dict[str, float]:
    j1 = 1000 * 4 * t1**2 / u
    ring = 1000 * 80 * t1**4 / u**3
    j1_eff = j1 - (3 / 5) * ring * 0.5**2
    j2_eff = 1000 * 4 * t2**2 / u - (1 / 5) * ring * 0.5**2
    if j1_eff <= 0 or j1_eff <= 2 * j2_eff:
        raise ValueError("The supplied U range leaves the Neel regime of this strong-coupling expansion.")
    return {
        "j1_second_order_mev": j1,
        "j_ring_mev": ring,
        "j1_eff_mev": j1_eff,
        "j2_eff_mev": j2_eff,
        "ring_over_j1": ring / j1,
        "ring_over_j1_eff": ring / j1_eff,
    }


def _u_intervals(t1: float, t2: float, lo: float, hi: float, zc: float) -> dict:
    # J1, J2 and both zone-boundary energies have the form a/U - b/U^3.
    # Include their interior extrema, which can matter for small t2.
    u_values = {lo, hi}
    a1, a2 = 4 * t1**2, 4 * t2**2
    b1, b2 = 12 * t1**4, 4 * t1**4
    for a, b in ((a1, b1), (a2, b2), (a1 - 2 * a2, b1 - 2 * b2), (a1 - a2, b1 - b2)):
        if a != 0 and b / a > 0:
            extremum = float(np.sqrt(3 * b / a))
            if lo < extremum < hi:
                u_values.add(extremum)
    rows = []
    for u in sorted(u_values):
        row = _strong_coupling(t1, t2, u)
        boundary = zc * _lswt(_square(row["j1_eff_mev"], row["j2_eff_mev"]), _BOUNDARY_Q)
        rows.append({**row, **dict(zip(_BOUNDARY_KEYS, boundary.tolist()))})
    return {k: [min(row[k] for row in rows), max(row[k] for row in rows)] for k in rows[0]}


def _shell(run: dict, distance: float) -> float:
    return next(s["j_ns_mean_mev"] for s in run["shells"] if abs(s["distance_ang"] - distance) < 0.02)


def _tb_replay(root: Path, filename: str, summary: dict, scans: list[_Scan]) -> dict:
    mat = smnio2()
    a, c = (summary["lattice_ang"][k] for k in ("a", "c"))
    mat.lattice = np.diag([a, a, c])
    cell = mat.make_supercell([[1, 1, 0], [-1, 1, 0], [0, 0, 1]])
    ham = HamiltonianBuilder.from_tb2j(
        cell, root / "benchmarks" / "results" / filename, r_cutoff_ang=8.5, j_cutoff_mev=0.05
    )
    result = _dispersion(ham, scans, 1.0)
    # A same-sublattice bond to the layer directly above cancels at L=0.
    # Check its contribution before attributing the changed in-plane pole to Jc.
    without_jc = SpinHamiltonian(
        cell, [b for b in ham.bonds if not (b.sub_a == b.sub_b and b.dR[:2] == (0, 0) and abs(b.dR[2]) == 1)]
    )
    result["h0_0p5_without_nearest_jc_mev"] = float(_lswt(without_jc, _BOUNDARY_Q[:1])[0])
    try:
        actual_l = _lswt(ham, [s.q(s.h_pole, s.l_rlu) for s in scans])
        result["measured_l_mae_mev"] = float(np.abs(actual_l - [s.pole for s in scans]).mean())
    except UnstableMagneticStateError as exc:
        result["measured_l_instability"] = str(exc)
    return {"source": filename, **result}


def evaluate_secno_exchange_closure(
    root: Path | None = None,
    *,
    u_eff_range_ev: tuple[float, float] = (3.5, 5.5),
    u_eff_nominal_ev: float = 4.5,
    zc: float = 1.18,
) -> dict[str, Any]:
    """Replay both signed TB2J archives and evaluate the S=1/2 Hubbard/ring harmonic mapping.

    Zc scales frequencies once. The ring correction is already in the harmonic J1 and J2.
    The U envelope is a sensitivity interval conditional on the supplied hoppings.
    """
    lo, hi = u_eff_range_ev
    if (
        not np.all(np.isfinite([lo, hi, u_eff_nominal_ev, zc]))
        or not 0 < lo <= u_eff_nominal_ev <= hi
        or zc <= 0
    ):
        raise ValueError("Require finite 0 < U_min <= U_nominal <= U_max and positive Zc.")
    root = _repo(root)
    op, parent = _archive(root, _OP), _archive(root, _PARENT)
    scans = _scans(root)
    t1, t2, t2_source = _hoppings(op, parent)
    nominal = _strong_coupling(t1, t2, u_eff_nominal_ev)
    mode_a = {
        "epistemic_status": _MODE_A,
        "target_fit_count": 0,
        "spin": 0.5,
        "jc_mev": 0.0,
        "t1_ev": t1,
        "t2_ev": t2,
        "t1_source": _OP,
        "t2_source": t2_source,
        "parent_t2_transferred": t2_source == _PARENT,
        "u_eff_nominal_ev": u_eff_nominal_ev,
        "u_eff_range_ev": [lo, hi],
        "assumptions": "Screened U range, 2D half-filled expansion, harmonic ring mapping and Zc.",
        **nominal,
        "u_intervals": _u_intervals(t1, t2, lo, hi, zc),
        **_dispersion(_square(nominal["j1_eff_mev"], nominal["j2_eff_mev"]), scans, zc),
    }
    for direction, path in mode_a["paths"].items():
        cx = np.cos(2 * np.pi * np.array(path["h_rlu"]))
        cy = cx if direction == "hh" else 1.0
        path["j_q_mev"] = (
            2 * nominal["j1_eff_mev"] * (cx + cy) + 4 * nominal["j2_eff_mev"] * cx * cy
        ).tolist()
    # Lu et al., Science 373, 213 (2021). Independent, cross-material prior.
    mode_b = {
        "epistemic_status": "independent_literature_prior",
        "source": "lu2021_ndnio2",
        "doi": "10.1126/science.abd7726",
        "j1_mev": 63.6,
        "j2_mev": -10.3,
        **_dispersion(_square(63.6, -10.3), scans, zc),
    }
    legacy = _archive(root, _BASELINE)
    j1_c, j2_c = legacy["mode_c_j1_mev"], legacy["mode_c_j2_mev"]
    mode_c = {
        "epistemic_status": _MODE_C,
        "source": _BASELINE,
        "target_fit_count": 2,
        "fit_q_hk": [[0.38, 0], [0.25, 0.25]],
        "j1_mev": j1_c,
        "j2_mev": j2_c,
        **_dispersion(_square(j1_c, j2_c), scans, 1.18),
    }
    runs = parent["tb2j_32wf"]
    a = parent["lattice_ang"]["a"]
    j9, j13 = (_shell(runs[k], a) for k in ("u5_froz_k9", "u5_froz_k13"))
    op_run = op["tb2j_32wf_u5_froz_k13"]
    parent_w5 = parent["wannier_5wf"]
    parent_params = _strong_coupling(
        parent_w5["t_nn_x_dx2y2_ev"], parent_w5["t_nnn_dx2y2_ev"], u_eff_nominal_ev
    )
    observed_poles = {(s.direction, s.h_pole): s.pole for s in scans}
    return {
        "paper_doi": _PAPER,
        "anchor_reference": {
            "energy_mev": [observed_poles[key] for key in _MEASURED_ANCHORS],
            "measured_hk": [[0.44, 0], [0.25, 0.25]],
            "boundary_proxy_hk": [[0.5, 0], [0.25, 0.25]],
        },
        "mode_a": mode_a,
        "mode_b": mode_b,
        "mode_c": mode_c,
        "audit": {
            "spin_convention": "AF positive, unique bonds, J_spin = -2 J_TB2J / S^2 for S=1/2",
            "parent_5wf_strong_coupling": {
                "source": _PARENT,
                **parent_params,
                **_dispersion(_square(parent_params["j1_eff_mev"], parent_params["j2_eff_mev"]), scans, zc),
            },
            "parent_kmesh": {"j1_k9_mev": j9, "j1_k13_mev": j13, "absolute_change_mev": abs(j9 - j13)},
            "frozen_window": {
                "j2_frozen_mev": _shell(runs["u5_froz_k13"], np.sqrt(2) * a),
                "j2_unfrozen_mev": _shell(runs["u5_nofroz_k11"], np.sqrt(2) * a),
                "runs": ["u5_froz_k13", "u5_nofroz_k11"],
                "interpretation": runs["u5_nofroz_k11"]["note"],
            },
            "fm_instability": {
                "u_dfpt_ev": parent["hp_x"]["u_ni3d_ev"],
                "j1_mev": _shell(runs["udft_froz_k9"], a),
                "run": "udft_froz_k9",
                "interpretation": runs["udft_froz_k9"]["note"],
            },
            "charged_surrogate": {
                "tot_charge": op["supercell_cafm_u5"]["tot_charge"],
                "p_per_ni": op["hole_doping_per_ni"],
                "experimental_nominal_p": 0.19,
                "j1_mev": _shell(op_run, op["lattice_ang"]["a"]),
                "jc_mev": _shell(op_run, op["lattice_ang"]["c"]),
                "interpretation": "Large ferromagnetic Jc in static charged PBE+U. Double exchange is a candidate artifact mechanism.",
            },
            "parent_tb2j": _tb_replay(root, "smnio2_u5_froz_k13_exchange.out", parent, scans),
            "op_tb2j": _tb_replay(root, "secno_op_exp_u5_p018_exchange.out", op, scans),
        },
    }


def _orbital_flip_energy(cf: float, v_planar: float, v_other: float, u: float) -> float:
    """Static single-pole energy reproducing the ED orbital-flip weight and susceptibility.

    A dx2-y2 orbital and one excited orbital share a Kanamori site (J_H=0).
    One bath level per orbital represents the archived hopping second moment.
    The symmetric Anderson reference has bath centers at the respective 5-WF
    levels and a common -U/2 impurity offset. Work in the two-hole singlet
    reference with one up and one down. No SECNO excitation enters this star.
    """
    star = AndersonImpurityModel(
        n_imp=2,
        eps_d_ev=[0, cf],
        mu_ev=u / 2,
        u_ev=u,
        bath_energies_ev=[0, cf],
        bath_hybridizations_ev=np.diag([v_planar, v_other]),
    )
    energies, states = np.linalg.eigh(star.sector_hamiltonian(1, 1))
    # The two spin factors each span (d_x2-y2, d_a, bath_x2-y2, bath_a).
    flip = np.zeros((4, 4))
    flip[1, 0] = 1
    excitation = (np.kron(flip, np.eye(4)) + np.kron(np.eye(4), flip)) @ states[:, 0]
    weights = abs(states.conj().T @ excitation) ** 2
    de = energies - energies[0]
    positive = de > 1e-10
    return float(weights[positive].sum() / np.sum(weights[positive] / de[positive]))


def _compute_abinitio_orbital_self_energy(wannier_5wf: Mapping, u_eff_ev: float = 4.5) -> np.ndarray:
    """Static relative dd shifts from interacting minus quadratic neutral ED response.

    Subtract the U=0 response of the identical star to avoid adding its
    one-body hybridization to the already downfolded 5-WF levels twice.
    Missing hopping channels are omitted. This local static estimate is an
    ablation of correlations, not a lattice DMFT self-energy.
    """
    cf = np.asarray(wannier_5wf["cf_hole_diag_ev"])
    v_planar = 2 * abs(wannier_5wf["t_nn_x_dx2y2_ev"])  # four in-plane neighbors
    v_axial = np.sqrt(2) * abs(wannier_5wf["t_nn_z_dz2_ev"])  # two axial neighbors
    shifts = np.zeros(5)
    for a in (0, 1, 2, 4):
        args = (cf[a] - cf[3], v_planar, v_axial if a == 0 else 0.0)
        shifts[a] = _orbital_flip_energy(*args, u_eff_ev) - _orbital_flip_energy(*args, 0)
    return shifts


def _local_metrics(cfg: CuO4BathConfig, status: str) -> dict:
    model = CuO4BathRIXSModel(config=cfg)
    geom = RIXSGeometry(847.5, 150, 118.3)
    args = (geom.polarization_in("pi"), [geom.polarization_out(p) for p in ("sigma", "pi")])
    options = dict(
        intrinsic_fwhm_ev=0.16, temperature_k=30, outgoing_aggregation="sum", exclude_gs_manifold_dim=2
    )
    axis = np.arange(50, 2501, 2) / 1000
    intensity = model.compute_rixs_2d([cfg.edge_energy_ev], axis, *args, **options)[0]
    windows = model.compute_rixs_2d(
        [cfg.edge_energy_ev], [0.35, 1, 2.4, 5], *args, **options, bin_integrals=True
    )[0]
    peaks = find_peaks(intensity)[0]
    dd = peaks[(axis[peaks] >= 1) & (axis[peaks] <= 2.4)]
    # Keep sub-eV maxima in bare-Ni controls; a window edge is not a peak.
    electronic = peaks[(axis[peaks] >= 0.1) & (axis[peaks] <= 2.4)]
    peak = float(axis[electronic[np.argmax(intensity[electronic])]]) if len(electronic) else None
    return {
        "epistemic_status": status,
        "parameter_source": cfg.parameter_source,
        "peak_ev": peak,
        "peak_residual_ev": None if peak is None else peak - 1.10,
        "dd_window_peak_ev": float(axis[dd[np.argmax(intensity[dd])]]) if len(dd) else None,
        "low_energy_peaks_ev": axis[peaks[(axis[peaks] >= 0.35) & (axis[peaks] < 1)]].tolist(),
        "window_weights": dict(zip(("low_energy", "dd", "ct"), windows.tolist())),
        "delta_ct_ev": cfg.delta_ct_ev if cfg.n_bath_per_orbital else None,
        "delta_r_ev": cfg.rare_earth_delta_ev if cfg.n_rare_earth_bath_per_orbital else None,
        "ground_state": model.ground_state_character(),
    }


def evaluate_secno_dd_ct_ablation(
    root: Path | None = None,
    *,
    emp_scale: float | None = None,
    mode: str = "ab_initio",
) -> dict[str, Any]:
    """Evaluate five strict microscopic controls plus independently tagged legacy comparators.

    emp_scale can override the calibrated comparator alone in sample_constrained mode.
    Weights are integrated KH intensities in common units and exclude the elastic doublet.
    """
    if mode == "ab_initio" and emp_scale is not None:
        raise ProvenanceViolationError("Strict Mode A forbids target-calibrated global empirical scaling.")
    if mode not in ("ab_initio", "sample_constrained", "calibrated", _MODE_C):
        raise ValueError("Use ab_initio or sample_constrained for the SECNO ablation.")
    scale = 0.71 if emp_scale is None else float(emp_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("emp_scale must be finite and positive.")
    op = _archive(_repo(root), _OP)
    w5, w11, w16 = (op[k] for k in ("wannier_5wf", "wannier_11wf", "wannier_16wf"))
    gamma = get_atomic_edge_reference("Ni_L3").core_hole_gamma_ev
    build = CuO4BathConfig.from_wannier_16wf_ni_o_r
    full = build(w5, w11, w16, gamma_ev=gamma)
    ni_r = build(w5, w11, w16, gamma_ev=gamma, include_o_bath=False)
    shifts = _compute_abinitio_orbital_self_energy(w5)
    configs = {
        "ni_only": replace(ni_r, n_rare_earth_bath_per_orbital=0),
        "ni_plus_o": replace(full, n_rare_earth_bath_per_orbital=0),
        "ni_plus_r": ni_r,
        "ni_plus_o_plus_r": full,
        "correlated_self_energy": replace(
            full, orbital_self_energy_ev=shifts, parameter_source="ab_initio_16wf_static_anderson_ed"
        ),
    }
    mode_a = {key: _local_metrics(cfg, _MODE_A) for key, cfg in configs.items()}
    mode_c = {}
    for name, factor, delta in (
        ("scaling_only", scale, full.delta_ct_ev),
        ("ct_only", 1.0, 3.8),
        ("scaling_and_ct", scale, 3.8),
    ):
        scaled5 = {**w5, "cf_hole_diag_ev": np.asarray(w5["cf_hole_diag_ev"]) * factor}
        scaled11 = {**w11, "bare_cf_hole_diag_ev": np.asarray(w11["bare_cf_hole_diag_ev"]) * factor}
        for k in ("t_dz2_ox_px_ev", "t_dxz_ox_pz_ev", "t_dx2y2_ox_px_ev", "t_dxy_ox_py_ev"):
            scaled11[k] = w11[k] * factor
        cfg = build(
            scaled5,
            scaled11,
            w16,
            include_rare_earth=False,
            delta_ct_ev=delta,
            gamma_ev=gamma,
            parameter_source=_MODE_C,
        )
        mode_c[name] = {
            **_local_metrics(replace(cfg, data_category="unverified_prediction"), _MODE_C),
            "global_scale": factor,
        }
    return {
        "paper_doi": _PAPER,
        "archive": _OP,
        "mode_a": mode_a,
        "mode_c": mode_c,
        "five_way_ablation": {
            "raw": "mode_a.ni_plus_o",
            "scaling_only": "mode_c.scaling_only",
            "ct_only": "mode_c.ct_only",
            "scaling_and_ct": "mode_c.scaling_and_ct",
            "microscopic": "mode_a.correlated_self_energy",
        },
        "self_energy": {
            "method": "Two-orbital Anderson ED, static neutral orbital-flip shift relative to U=0",
            "u_eff_ev": 4.5,
            "orbital_shifts_ev": shifts.tolist(),
            "reference_orbital": "dx2-y2",
            "hund_j_ev": 0.0,
        },
        "reference_peak_ev": 1.10,
        "peak_search_window_ev": [0.1, 2.4],
        "window_edges_ev": [0.35, 1.0, 2.4, 5.0],
        "geometry": {
            "alpha_deg": 118.3,
            "phi_deg": 0,
            "two_theta_deg": 150,
            "pol_in": "pi",
            "pol_out": "sum_sigma_pi",
            "temperature_k": 30,
            "measured_resonance_ev": 847.5,
            "atomic_resonance_ev": full.edge_energy_ev,
            "final_state_fwhm_ev": 0.16,
        },
        "ni_reference": "16-WF bare onsite without O; 5-WF poles matched to 11-WF hybridization with O.",
        "rare_earth": {
            "onsite_costs_ev": (full.rare_earth_delta_ev + full.rare_earth_cf_ev).tolist(),
            "diagonal_hopping_ev": list(full.v_dr_ev),
            "model": "One-hole charge-transfer proxy using two archived Ni-Sm scalars and a 1.6 eV bath. "
            "Full 16-WF H(R) and d8-R multiplets are unavailable in this projection.",
            "paper_assignment": "Yan et al. attribute the ~0.7 eV feature to Ni 3d / rare-earth 5d hybridization.",
            "added_low_window_weight": (
                mode_a["ni_plus_o_plus_r"]["window_weights"]["low_energy"]
                - mode_a["ni_plus_o"]["window_weights"]["low_energy"]
            ),
        },
    }


def _chi(w, w0: float, gamma: float, amplitude: float):
    return amplitude * (2 * gamma * w) / (((w - w0) * (w + w0)) ** 2 + (2 * gamma * w) ** 2)


def _thermal_response(w, w0, gamma, amplitude, kbt, bose):
    chi = _chi(w, w0, gamma, amplitude)
    if not bose:
        return chi
    if kbt == 0:
        return np.where(w > 0, chi, 0.0)
    x = np.abs(w) / kbt
    stokes = np.full_like(w, 2 * amplitude * gamma * kbt / w0**4)
    np.divide(np.abs(chi), -np.expm1(-x), out=stokes, where=w != 0)
    return stokes * np.where(w < 0, np.exp(-x), 1.0)


def _pole_coordinate(theta, w0, gamma):
    """Energy and Jacobian for tan(theta) = (w/w0 - w0/w)/(2 gamma/w0)."""
    ratio = gamma / w0
    t = ratio * np.tan(theta)
    w = w0 * np.exp(np.arcsinh(t))
    return w, w * ratio / (np.hypot(1, t) * np.cos(theta) ** 2)


def _full_moment(w0, gamma, amplitude):
    # Map the positive half-line to a finite interval that resolves the pole.
    # Both frequency signs contribute to the moment.
    def integrand(theta):
        w, jac = _pole_coordinate(theta, w0, gamma)
        return (2 / np.pi) * w * _chi(w, w0, gamma, amplitude) * jac

    return quad(integrand, -np.pi / 2, np.pi / 2, points=[0], epsabs=1e-12, epsrel=1e-10)[0]


def _resolution_convolution(axis, response, sigma, w0, gamma):
    # Extend the *physical* response past both ends of the requested window.
    # Sampling directly on coarse or irregular detector bins loses narrow poles.
    # A very finely sampled output does not require a wider discrete Gaussian
    # kernel. Resolve physical features first, then interpolate the smooth result.
    detector_step = max(float(np.median(np.diff(axis))), sigma / 96)
    step = min(detector_step, sigma / 24, gamma / 12, w0**2 / (24 * gamma))
    left, right = axis[0] - 8 * sigma, axis[-1] + 8 * sigma
    size = int(np.ceil((right - left) / step)) + 1
    if size > 500_000 or sigma / step > 500:
        # Resolve the pole even in the delta-function limit. On each side of
        # zero, split at the detector bin and integrate out to eight sigmas.
        n_detector = int(np.ceil((axis[-1] - axis[0]) / (sigma / 96))) + 1
        centers = np.linspace(axis[0], axis[-1], n_detector) if n_detector < len(axis) else axis
        out = np.zeros_like(centers)
        for i, center in enumerate(centers):
            for sign in (-1, 1):
                bounds = np.maximum(0, sign * center + sigma * np.array([-8, 0, 8]))
                if bounds[-1] == 0:
                    continue
                lo, mid, hi = np.arctan2((bounds - w0) * (bounds + w0), 2 * gamma * bounds)

                def kernel(theta):
                    w, jac = _pole_coordinate(theta, w0, gamma)
                    gaussian = np.exp(-0.5 * ((center - sign * w) / sigma) ** 2) / (
                        np.sqrt(2 * np.pi) * sigma
                    )
                    return response(sign * w) * jac * gaussian

                points = [p for p in (0.0, mid) if lo < p < hi]
                out[i] += quad(kernel, lo, hi, points=points, epsabs=1e-12)[0]
        return np.interp(axis, centers, out)
    fine = np.linspace(left, right, size)
    density = gaussian_filter1d(
        response(fine), sigma / ((right - left) / (size - 1)), mode="constant", truncate=8
    )
    return np.interp(axis, fine, density)


def compute_dynamical_magnetic_rixs(
    omega_loss_ev: Sequence[float] | np.ndarray,
    omega0_mev: float,
    gamma_mev: float,
    *,
    amplitude: float = 1.0,
    temperature_k: float = 30.0,
    instrument_fwhm_ev: float = 0.067,
    include_bose_factor: bool = True,
    kh_weight: float = 1.0,
) -> dict[str, Any]:
    """Retarded oscillator, thermal scattering law, KH intensity and detector response.

    omega0 is the undamped pole parameter and gamma is the coefficient of
    -2 i gamma omega in the retarded denominator. Frequencies are converted
    to eV before evaluation. The two-sided first moment of chi''/pi is A.
    Detailed balance applies before resolution convolution. Without the Bose
    factor the intrinsic response is the signed dissipative susceptibility.
    """
    axis = np.asarray(omega_loss_ev, dtype=float)
    if axis.ndim != 1 or len(axis) < 2 or not np.all(np.isfinite(axis)) or np.any(np.diff(axis) <= 0):
        raise ValueError("omega_loss_ev must be a finite, strictly increasing energy axis.")
    params = [omega0_mev, gamma_mev, amplitude, temperature_k, instrument_fwhm_ev, kh_weight]
    if not np.all(np.isfinite(params)) or min(params[:2]) <= 0 or min(params[2:]) < 0:
        raise ValueError(
            "Require positive pole and damping and finite nonnegative intensity, T and resolution."
        )
    w0, gamma, kbt = omega0_mev / 1000, gamma_mev / 1000, KB_MEV_PER_K * temperature_k / 1000

    def response(w):
        return _thermal_response(w, w0, gamma, amplitude, kbt, include_bose_factor)

    chi = _chi(axis, w0, gamma, amplitude)
    structure = response(axis)
    intrinsic = kh_weight * structure
    observed = (
        kh_weight * _resolution_convolution(axis, response, instrument_fwhm_ev / _FWHM, w0, gamma)
        if instrument_fwhm_ev
        else intrinsic.copy()
    )
    moment = _full_moment(w0, gamma, amplitude)
    return {
        "omega_loss_ev": axis,
        "omega0_mev": omega0_mev,
        "gamma_mev": gamma_mev,
        "amplitude": amplitude,
        "kh_weight": kh_weight,
        "instrument_fwhm_ev": instrument_fwhm_ev,
        "chi_double_prime": chi,
        "structure_factor": structure,
        "intrinsic_intensity": intrinsic,
        "convolved_intensity": observed,
        "oddness_residual": float(np.max(np.abs(chi + _chi(-axis, w0, gamma, amplitude)))),
        "first_moment_grid": float(trapezoid(axis * chi, axis) / np.pi),
        "first_moment_full": moment,
        "sum_rule_residual": abs(moment - amplitude),
    }


def _spin_flip_weight(
    model: CuO4BathRIXSModel, geom: RIXSGeometry, incident_ev: float | None = None, pol_in: str = "pi"
) -> float:
    """Doublet-averaged spin flip along the Zeeman axis, with unanalysed output."""
    # LAPACK may mix the nearly degenerate partners. Measure a flip in the projected S_z basis.
    # Every spatial orbital, including an auxiliary pole, has adjacent up/down spin components.
    up, down = model.evecs_init[::2, :2], model.evecs_init[1::2, :2]
    _, spin_basis = np.linalg.eigh((up.conj().T @ up - down.conj().T @ down) / 2)
    energy = model.edge_energy_ev if incident_ev is None else incident_ev
    weight = 0.0
    for pol in ("sigma", "pi"):
        op = model.projected_kh(2, energy, geom.polarization_in(pol_in), geom.polarization_out(pol))
        op = spin_basis.conj().T @ op @ spin_basis
        weight += (abs(op[1, 0]) ** 2 + abs(op[0, 1]) ** 2) / 2
    return float(weight)


def _linewidth(axis, y):
    """Full width at half maximum with linearly interpolated crossings."""
    i = int(np.argmax(y))
    half = y[i] / 2
    left, right = np.flatnonzero(y[:i] < half), np.flatnonzero(y[i + 1 :] < half)
    if not len(left) or not len(right):
        return None
    j, k = left[-1], i + 1 + right[0]
    x1 = np.interp(half, y[j : j + 2], axis[j : j + 2])
    x2 = np.interp(half, y[k - 1 : k + 1][::-1], axis[k - 1 : k + 1][::-1])
    return float((x2 - x1) * 1000)


def _resolution_only(axis, w0, weight, fwhm):
    """Zero-damping LSWT delta pair after a unit-area Gaussian response."""
    sigma = fwhm / _FWHM
    thermal = np.exp(-w0 / (30 * KB_MEV_PER_K / 1000))
    stokes = np.exp(-0.5 * ((axis - w0) / sigma) ** 2)
    gain = np.exp(-0.5 * ((axis + w0) / sigma) ** 2)
    return weight * (stokes + thermal * gain) / ((1 - thermal) * np.sqrt(2 * np.pi) * sigma)


def _waterfall_data(root: Path) -> dict:
    data = {}
    for row in _data_rows(root, "secno_op_fig2c.csv"):
        key = row["direction"], float(row["h_fig2c_rlu"])
        data.setdefault(key, []).append([float(row["loss_mev"]), float(row["intensity_au"])])
    return {key: np.asarray(pts).T for key, pts in data.items()}


def _spectral_masses(axis, density, scan_data):
    energy, measured = scan_data
    mask = (energy >= 25) & (energy <= 340)
    energy, measured = energy[mask], np.maximum(measured[mask], 0)
    model = np.interp(energy, axis * 1000, density)
    # Midpoint bins span the common scoring interval on each native scan grid.
    widths = np.diff(np.r_[25.0, (energy[1:] + energy[:-1]) / 2, 340.0]) / 1000
    cosine = np.dot(measured, model) / (np.linalg.norm(measured) * np.linalg.norm(model))
    return measured * widths, model * widths, float(cosine)


def _weighted_nll(observed, predicted):
    """Cross entropy of observed intensity mass against predicted bin probabilities (nats)."""
    probabilities = predicted / predicted.sum()
    return float(-np.dot(observed / observed.sum(), np.log(np.maximum(probabilities, np.finfo(float).tiny))))


def evaluate_secno_dynamical_waterfalls(root: Path | None = None) -> dict[str, Any]:
    """Score the four forward line shapes on the same background-subtracted Fig. 2c bins.

    A constant quality factor Q=1 gives gamma(q)=omega0(q)/2, an underdamped
    lifetime prior independent of SECNO spectra. The oscillator strength is
    set by the zero-damping LSWT spectral weight. At 46 meV only the response
    kernel is changed, providing an independent resolution sensitivity check.
    """
    root = _repo(root)
    op, parent, legacy = _archive(root, _OP), _archive(root, _PARENT), _archive(root, _BASELINE)
    scans, data = _scans(root), _waterfall_data(root)
    t1, t2, _ = _hoppings(op, parent)
    exchange = _strong_coupling(t1, t2, 4.5)
    q = [s.q(s.h_profile, s.l_rlu) for s in scans]
    spin_models = {
        "a": _square(exchange["j1_eff_mev"], exchange["j2_eff_mev"]),
        "c": _square(legacy["mode_c_j1_mev"], legacy["mode_c_j2_mev"]),
    }
    spin = {k: _spin_waves(ham, q) for k, ham in spin_models.items()}
    local = CuO4BathRIXSModel.from_wannier_16wf_ni_o_r(
        op["wannier_5wf"],
        op["wannier_11wf"],
        op["wannier_16wf"],
        gamma_ev=get_atomic_edge_reference("Ni_L3").core_hole_gamma_ev,
    )
    axis = np.arange(-200, 900.5, 0.5) / 1000
    weights = [
        _spin_flip_weight(local, RIXSGeometry(847.5, 150, s.alpha, 45 if s.direction == "hh" else 0))
        for s in scans
    ]
    reports = {}
    for name, mode in (
        ("resolution_only_lswt", "a"),
        ("legacy_gaussian_95mev", "c"),
        ("causal_dho_mode_a", "a"),
        ("causal_dho_mode_c", "c"),
    ):
        rows, held_obs, held_pred = [], [], []
        for i, s in enumerate(scans):
            pole = float(1.18 * spin[mode].energies_mev[i].mean())
            w0 = pole / 1000
            bare_weight = float(spin[mode].s_trace[i].sum())
            geom_weight = weights[i]
            extra = {}
            if name == "resolution_only_lswt":
                density = _resolution_only(axis, w0, geom_weight * bare_weight, 0.067)
                width = 0.0
                instrument = 67.0
            elif name == "legacy_gaussian_95mev":
                density = np.exp(-0.5 * ((axis - w0) / (0.095 / _FWHM)) ** 2)
                width = instrument = None  # #21 supplies only the overall envelope
            else:
                # In the gamma -> 0 limit, the positive pole of chi'' has area pi A/(2 w0).
                amplitude = 2 * w0 * bare_weight / np.pi
                args = dict(amplitude=amplitude, kh_weight=geom_weight)
                dho = compute_dynamical_magnetic_rixs(axis, pole, pole / 2, **args)
                sensitivity = compute_dynamical_magnetic_rixs(
                    axis, pole, pole / 2, instrument_fwhm_ev=0.046, **args
                )
                density = dho["convolved_intensity"]
                width = _linewidth(axis, dho["intrinsic_intensity"])
                instrument = 67.0
                extra = {
                    "gamma_mev": pole / 2,
                    "amplitude": amplitude,
                    "first_moment": dho["first_moment_full"],
                    "oddness_residual": dho["oddness_residual"],
                    "sum_rule_residual": dho["sum_rule_residual"],
                    "fwhm_at_46mev": _linewidth(axis, sensitivity["convolved_intensity"]),
                }
            observed, predicted, cosine = _spectral_masses(axis, density, data[s.direction, s.h_profile])
            maximum = float(axis[np.argmax(density)] * 1000)
            rows.append(
                {
                    "direction": s.direction,
                    "h_rlu": s.h_profile,
                    "l_rlu": s.l_rlu,
                    "alpha_deg": s.alpha,
                    "conditional_holdout": s.holdout,
                    "pole_mev": pole,
                    "maximum_mev": maximum,
                    "maximum_residual_mev": maximum - s.maximum,
                    "kh_weight": None if instrument is None else geom_weight,
                    "intrinsic_fwhm_mev": width,
                    "instrument_fwhm_mev": instrument,
                    "observed_fwhm_mev": _linewidth(axis, density),
                    "predicted_window_weight": float(predicted.sum()),
                    "cosine": cosine,
                    "weighted_nll": _weighted_nll(observed, predicted),
                    "intensity": density.tolist(),
                    **extra,
                }
            )
            if s.holdout:
                held_obs.append(observed)
                held_pred.append(predicted)
        holdout = [r for r in rows if r["conditional_holdout"]]
        reports[name] = {
            "epistemic_status": _MODE_A if mode == "a" else _MODE_C,
            "scans": rows,
            "holdout_cosine": {
                d: float(np.mean([r["cosine"] for r in holdout if r["direction"] == d])) for d in ("h0", "hh")
            },
            "weighted_nll": _weighted_nll(np.concatenate(held_obs), np.concatenate(held_pred)),
            "mean_holdout_maximum_abs_error_mev": float(
                np.mean([abs(r["maximum_residual_mev"]) for r in holdout])
            ),
        }
    return {
        "paper_doi": _PAPER,
        "experiment": "OP SECNO Fig. 2c, elastic and background subtracted",
        "temperature_k": 30.0,
        "instrument_fwhm_mev": 67,
        "alternate_resolution_mev": 46,
        "geometry": "Supplementary Table 2, 150 degrees, pi incident, summed outgoing polarizations",
        "damping_prior": {
            "quality_factor": 1.0,
            "gamma_over_omega0": 0.5,
            "target_fit_count": 0,
            "origin": "assumed underdamped oscillator, phenomenological lifetime",
        },
        "scoring": {
            "window_mev": [25, 340],
            "conditional_holdout_count": sum(s.holdout for s in scans),
            "normalization": "Joint unit mass over all conditional holdout scans and native bins. Per-scan shape cosine. "
            "Negative background-subtracted measurements clipped to zero.",
            "weighted_nll": "Intensity-weighted multinomial cross entropy (nats), no photon counts available.",
        },
        "omega_loss_ev": axis.tolist(),
        "models": reports,
    }
