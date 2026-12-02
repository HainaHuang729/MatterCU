"""Finite-cluster Ni L-edge embedding and a frozen La3Ni2O7 sensitivity study.

The planar bath is one spin-degenerate, layer-even ligand orbital of b1g
symmetry. Its energy and hopping are controlled finite-bath parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from functools import cached_property
from time import perf_counter
from typing import Any, Literal, Sequence

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from mattercu.quantum.cluster_multiplet import (
    NiOClusterRIXSModel,
    _apply_dd_coulomb,
    _apply_dipole_d_to_p,
    _apply_one_body,
    _apply_pd_coulomb,
    _embed_pair_transitions,
    _generate_combinations,
    slater_2p3d_4index_tensors,
    slater_3d_4index_tensor,
)
from mattercu.quantum.schur_embedding import (
    FeshbachSchurSolver,
    HilbertPartition,
    partition_from_cluster_model,
)
from mattercu.contracts.geometry import RIXSGeometry

EmbeddingType = Literal[
    "single_site_atomic_3d8", "single_site_ct_nio6", "bilayer_ni2o_minimal", "bilayer_ni2o_embedded"
]
_REFERENCE_MODELS = {
    "single_site_atomic_3d8": "atomic_3d8",
    "single_site_ct_nio6": "nio6_3d8_ct",
    "bilayer_ni2o_minimal": "bilayer_ni2o_ct",
    "bilayer_ni2o_embedded": "bilayer_ni2o_ct",
}


@dataclass(frozen=True)
class BilayerEmbeddingConfig:
    """Hole-Hamiltonian parameters in eV. Positive screening lowers a core-plus-planar-hole state.

    The cap counts holes on the planar bath alone. Both occupancies of the
    original apical orbital survive at either cap. Positive interlayer J adds
    antiferromagnetic J S_Ni1 · S_Ni2 to both sectors of the embedded dimer.
    """

    model_type: EmbeddingType = "bilayer_ni2o_embedded"
    ten_dq_ev: float = 1.30
    ds_ev: float = 1 / 14
    dt_ev: float = 0.09 / 7
    F0_dd_ev: float = 6.0
    F2_dd_ev: float = 9.0
    F4_dd_ev: float = 5.6
    F0_dp_ev: float = 6.8
    F2_dp_ev: float = 5.6
    G1_dp_ev: float = 4.2
    G3_dp_ev: float = 2.4
    zeta_3d_ev: float = 0.083
    zeta_2p_ev: float = 11.51
    t_perp_ev: float = 0.65
    delta_apical_ev: float = 2.0
    v_planar_bath_ev: float = 1.0
    delta_planar_ev: float = 3.0
    u_pd_screen_ev: float = 0.0
    j_interlayer_ev: float = 0.0
    max_bath_holes: int = 2
    edge_energy_ev: float = 853.0
    gamma_ev: float = 0.30
    zeeman_splitting_ev: float = 1e-6
    provenance: str = "literature_baseline_frozen"

    def __post_init__(self) -> None:
        if self.model_type not in _REFERENCE_MODELS:
            raise ValueError(f"Unknown embedding model {self.model_type!r}")
        if (isinstance(self.max_bath_holes, (bool, np.bool_))
                or not isinstance(self.max_bath_holes, (int, np.integer))
                or self.max_bath_holes not in (1, 2)):
            raise ValueError("max_bath_holes must be 1 or 2")
        # Preserve a JSON-native cap in the public configuration record.
        object.__setattr__(self, "max_bath_holes", int(self.max_bath_holes))
        if any(not np.isfinite(getattr(self, f.name)) for f in fields(self)
               if f.name not in {"model_type", "provenance"}):
            raise ValueError("All Hamiltonian parameters must be finite")
        if self.gamma_ev <= 0:
            raise ValueError("gamma_ev must be positive")
        if self.model_type != "bilayer_ni2o_embedded" and (self.u_pd_screen_ev or self.j_interlayer_ev):
            raise ValueError("Planar screening and explicit exchange require bilayer_ni2o_embedded")

    @property
    def crystal_field_ev(self) -> np.ndarray:
        """Tetragonal hole energies (dz², dxz, dyz, dx²−y², dxy), relative to dx²−y²."""
        dz2 = 4 * self.ds_ev + 5 * self.dt_ev
        dxz = self.ten_dq_ev + 3 * self.ds_ev - 5 * self.dt_ev
        return np.array([dz2, dxz, dxz, 0.0, self.ten_dq_ev])


def _exchange(basis: list[int], coupling: float) -> np.ndarray:
    """Embed S1·S2 as a spin-conserving two-hole operator between the two Ni sites."""
    transitions = {}
    for i in range(4):
        for j in range(4):
            anti = (i % 2 != j % 2)
            terms = [(i, j, (-0.25 if anti else 0.25) * coupling)]
            if anti:
                terms.append((i ^ 1, j ^ 1, 0.5 * coupling))
            transitions[i, j] = terms
    return _embed_pair_transitions(basis, transitions, 0, 4, 4, 4, same_shell=False)


def _dense_block_ed(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FP64 dense ED in each exact connected component, followed by global energy ordering."""
    count, labels = connected_components(csr_matrix(h != 0), directed=False)
    energies = np.empty(len(h))
    vectors = np.zeros_like(h)
    for c in range(count):
        idx = np.flatnonzero(labels == c)
        ix = np.ix_(idx, idx)
        energies[idx], vectors[ix] = np.linalg.eigh(h[ix])
    order = np.argsort(energies, kind="stable")
    return energies[order], vectors[:, order]


class BilayerEmbeddingModel(NiOClusterRIXSModel):
    """Build the selected cluster; the embedded model diagonalizes lazily for dense-ED spectra.

    The reference levels use the original cluster implementation. The embedded
    level projects both Ni Slater tensors and the Ni1 dipoles onto the same eg
    orbitals. Projected on-site orbital angular momentum vanishes in eg, so
    zeta_3d only affects the single-site levels with full 3d shells.
    """

    def __init__(self, config: BilayerEmbeddingConfig | None = None) -> None:
        self.config = config if config is not None else BilayerEmbeddingConfig()
        c = self.config
        started = perf_counter()
        super().__init__(
            model_type=_REFERENCE_MODELS[c.model_type],
            crystal_field_ev=c.crystal_field_ev,
            zeta_3d_ev=c.zeta_3d_ev, zeta_2p_ev=c.zeta_2p_ev,
            edge_energy_ev=c.edge_energy_ev, gamma_ev=c.gamma_ev,
            F0_dd_ev=c.F0_dd_ev, F2_dd_ev=c.F2_dd_ev, F4_dd_ev=c.F4_dd_ev,
            F0_dp_ev=c.F0_dp_ev, F2_dp_ev=c.F2_dp_ev, G1_dp_ev=c.G1_dp_ev, G3_dp_ev=c.G3_dp_ev,
            t_perp_ev=c.t_perp_ev, delta_apical_ev=c.delta_apical_ev,
            zeeman_splitting_ev=c.zeeman_splitting_ev,
            data_category="unverified_prediction", parameter_source="synthetic",
            metadata={"provenance": c.provenance, "embedding_level": c.model_type},
            reference="https://doi.org/10.1038/s41467-024-53863-5",
        )
        if c.model_type == "bilayer_ni2o_embedded":
            self.model_type = c.model_type
        self.construction_wall_time_s = perf_counter() - started

    def _build_cluster(self) -> None:
        if self.config.model_type != "bilayer_ni2o_embedded":
            super()._build_cluster()
            return
        c = self.config
        self._n_val_orbs = 12
        # Ni1 eg, Ni2 eg, apical pz and planar b1g, each in (up,down) order.
        valence = np.zeros((12, 12), dtype=np.complex128)
        h_d, h_p = self._build_1body_d_and_p()
        eg = [0, 3]
        eg_so = [0, 1, 6, 7]
        valence[:4, :4] = valence[4:8, 4:8] = h_d[np.ix_(eg_so, eg_so)]
        ligand_offset = c.F0_dd_ev + 0.5 * sum(c.crystal_field_ev[eg])
        for s in (0, 1):
            zeeman = (s - 0.5) * c.zeeman_splitting_ev
            valence[8 + s, 8 + s] = ligand_offset + c.delta_apical_ev + zeeman
            valence[10 + s, 10 + s] = ligand_offset + c.delta_planar_ev + zeeman
            for ni, apical_sign in ((0, 1), (4, -1)):
                valence[8 + s, ni + s] = valence[ni + s, 8 + s] = apical_sign * c.t_perp_ev
                valence[10 + s, ni + 2 + s] = valence[ni + 2 + s, 10 + s] = c.v_planar_bath_ev / np.sqrt(2)

        g_dd = slater_3d_4index_tensor(c.F0_dd_ev, c.F2_dd_ev, c.F4_dd_ev)[np.ix_(eg, eg, eg, eg)]
        p = [0, 1, 2]
        g_dir, g_exc = slater_2p3d_4index_tensors(c.F0_dp_ev, c.F2_dp_ev, c.G1_dp_ev, c.G3_dp_ev)

        def valence_problem(holes: int) -> tuple[list[int], np.ndarray]:
            basis = [m for m in _generate_combinations(12, holes)
                     if ((m >> 10) & 3).bit_count() <= c.max_bath_holes]
            h = _apply_one_body(basis, valence)
            for offset in (0, 4):
                h += _apply_dd_coulomb(basis, g_dd, d_offset=offset)
            if c.j_interlayer_ev:
                h += _exchange(basis, c.j_interlayer_ev)
            return basis, h

        self._init_basis, self._H_init = valence_problem(4)
        core_val_masks, core_val_h = valence_problem(3)
        self._inter_basis = [mask | (1 << (12 + ip)) for mask in core_val_masks for ip in range(6)]
        # The core hole number is one in this entire sector. A ligand hole lowers
        # its energy by U_screen; hopping makes this screening channel dynamic.
        occ = [((m >> 10) & 3).bit_count() for m in core_val_masks]
        core_val_h[np.diag_indices_from(core_val_h)] -= c.u_pd_screen_ev * np.array(occ)
        self._H_inter = np.kron(core_val_h, np.eye(6))
        self._H_inter += np.kron(np.eye(len(core_val_masks)), h_p)
        self._H_inter += _apply_pd_coulomb(
            self._inter_basis, g_dir[np.ix_(eg, p, eg, p)], g_exc[np.ix_(eg, p, p, eg)],
            d_offset=0, p_offset=12,
        )
        t_eg = np.array([np.kron(t[eg], np.eye(2)) for t in self._T_dp])
        self._D_abs = _apply_dipole_d_to_p(self._init_basis, self._inter_basis, t_eg, 0, 12)

    @property
    def H_init(self) -> np.ndarray:
        """Initial/final raw hole Hamiltonian."""
        return self._H_init

    @property
    def H_inter(self) -> np.ndarray:
        """Intermediate raw hole Hamiltonian before edge alignment."""
        return self._H_inter

    @property
    def D_abs(self) -> np.ndarray:
        """Cartesian Ni1 absorption dipoles in the Fock basis."""
        return self._D_abs

    @property
    def init_basis(self) -> Sequence[int]:
        """Initial Fock masks with four valence holes in either bilayer."""
        return self._init_basis

    @property
    def inter_basis(self) -> Sequence[int]:
        """Intermediate Fock masks ordered by valence mask then core spin-orbital."""
        return self._inter_basis

    @cached_property
    def _initial_ed(self) -> tuple[np.ndarray, np.ndarray]:
        return _dense_block_ed(self._H_init)

    @cached_property
    def _intermediate_ed(self) -> tuple[np.ndarray, np.ndarray]:
        return _dense_block_ed(self._H_inter)

    @cached_property
    def evals_init_ev(self) -> np.ndarray:
        """Initial/final energies relative to the ground state."""
        e, _ = self._initial_ed
        return e - e[0]

    @cached_property
    def evecs_init(self) -> np.ndarray:
        """Initial/final eigenvectors as Fock-basis columns."""
        return self._initial_ed[1]

    @cached_property
    def evals_inter_ev(self) -> np.ndarray:
        """Intermediate excitation energies aligned to the edge."""
        e, _ = self._intermediate_ed
        return e - e[0] + self.edge_energy_ev

    @cached_property
    def evecs_inter(self) -> np.ndarray:
        """Intermediate eigenvectors as Fock-basis columns."""
        return self._intermediate_ed[1]

    @cached_property
    def _D_eig(self) -> np.ndarray:
        vi = self.evecs_init
        vn_dag = csr_matrix(self.evecs_inter.conj().T)
        return np.array([vn_dag @ (csr_matrix(d) @ vi) for d in self._D_abs])

    def ground_state_character(self) -> dict[str, float]:
        """Ground-state configuration occupations, including the planar ligand."""
        result = super().ground_state_character()
        if self.config.model_type == "bilayer_ni2o_embedded":
            n_planar = np.array([((m >> 10) & 3).bit_count() for m in self._init_basis])
            result["n_planar_o_holes"] = float(np.abs(self.evecs_init[:, 0]) ** 2 @ n_planar)
        return result

    def bath_partitions(self) -> tuple[HilbertPartition, HilbertPartition]:
        """Keep all zero-planar-hole states in embedded P, including apical CT configurations."""
        if self.config.model_type != "bilayer_ni2o_embedded":
            return partition_from_cluster_model(self)
        def partition(basis: Sequence[int]) -> HilbertPartition:
            planar = np.array([bool((m >> 10) & 3) for m in basis])
            return HilbertPartition(np.flatnonzero(~planar), np.flatnonzero(planar), "planar_ligand_hole")
        return partition(self._init_basis), partition(self._inter_basis)

    def schur_solver(self) -> FeshbachSchurSolver:
        """Return the Schur solver aligned to the same initial eigenstates and core threshold as ED."""
        if self.config.model_type == "bilayer_ni2o_embedded":
            ground = float(self._intermediate_ed[0][0])
        else:
            v0 = self.evecs_inter[:, 0]
            ground = float(np.vdot(v0, self._H_inter @ v0).real)
        return FeshbachSchurSolver(
            self._H_init, csr_matrix(self._H_inter), self._D_abs, self.edge_energy_ev, self.gamma_ev,
            *self.bath_partitions(), initial_eigensystem=(self.evals_init_ev, self.evecs_init),
            e_inter_ground=ground,
        )


def _window_peak(loss: np.ndarray, intensity: np.ndarray) -> float | None:
    """Nearest resolved interior maximum, with 1% prominence relative to the search window."""
    use = np.flatnonzero((loss >= 1.0) & (loss <= 2.5))
    if len(use) < 3 or np.max(intensity[use]) <= 0:
        return None
    peaks, _ = find_peaks(intensity[use], prominence=0.01 * np.max(intensity[use]))
    if not len(peaks):
        return None
    selected = use[peaks[np.argmin(np.abs(loss[use[peaks]] - 1.6))]]
    return float(loss[selected])


def _area(loss: np.ndarray, intensity: np.ndarray, low: float, high: float) -> float:
    """Trapezoidal window integral with linearly interpolated intensities at the limits."""
    inside = (loss > low) & (loss < high)
    grid = np.r_[low, loss[inside], high]
    return float(trapezoid(np.interp(grid, loss, intensity), grid))


def _difference(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _ablation_variant(
    c: BilayerEmbeddingConfig, om: np.ndarray, loss: np.ndarray,
    temperature_k: float, intrinsic_fwhm_ev: float, geom: RIXSGeometry,
) -> dict[str, Any]:
    model = BilayerEmbeddingModel(c)
    pi, sigma = (geom.polarization_in(s) for s in ("pi", "sigma"))
    out = np.array([geom.polarization_out(s) for s in ("pi", "sigma")])
    xas_pi = model.compute_xas(om, pi, temperature_k)
    xas_sigma = model.compute_xas(om, sigma, temperature_k)
    k, k_sigma = int(np.argmax(xas_pi)), int(np.argmax(xas_sigma))
    options = dict(intrinsic_fwhm_ev=intrinsic_fwhm_ev, temperature_k=temperature_k)
    pi_map = model.compute_rixs_2d(om, loss, pi, out, **options)
    sigma_map = model.compute_rixs_2d(om, loss, sigma, out, **options)
    pi_cut, sigma_cut = pi_map[k], sigma_map[k]
    peak = _window_peak(loss, pi_cut)

    solver = model.schur_solver()
    check = solver.kramers_heisenberg_p_only_projected(om[k:k+1], loss, pi, out, **options)
    full = check.exact_spectrum[0]
    p_only = check.p_only_spectrum[0]
    pi_area = _area(loss, pi_cut, 1.2, 2.0)
    sigma_area = _area(loss, sigma_cut, 1.2, 2.0)
    total_area = _area(loss, pi_cut, 0, loss[-1])
    peak_diff = _difference(_window_peak(loss, full), peak)
    parameters = asdict(c)
    inactive = []
    if c.model_type != "bilayer_ni2o_embedded":
        inactive.extend(("v_planar_bath_ev", "delta_planar_ev", "max_bath_holes",
                         "u_pd_screen_ev", "j_interlayer_ev"))
    if c.model_type.startswith("bilayer_"):
        # Both quantities act only through t2g in this relative-energy convention.
        inactive.extend(("zeta_3d_ev", "ten_dq_ev"))
    else:
        inactive.extend(("delta_apical_ev", "t_perp_ev"))
    if c.model_type == "single_site_ct_nio6":
        parameters.update(delta_ct_ev=model.delta_ct_ev, v_pd_ev=model._v_pd_5.tolist())
    return {
        "model_type": c.model_type, "parameters": parameters, "inactive_config_fields": inactive,
        "data_category": model.data_category, "parameter_source": model.parameter_source,
        "provenance": c.provenance,
        "dim_init": len(model.init_basis), "dim_inter": len(model.inter_basis),
        "dim_p_inter": len(solver.inter_partition.p_indices),
        "dim_q_inter": len(solver.inter_partition.q_indices),
        "construction_wall_time_s": model.construction_wall_time_s,
        "ground_state_character": model.ground_state_character(),
        "resonance_ev": float(om[k]), "xas_peak_pi_ev": float(om[k]),
        "xas_peak_sigma_ev": float(om[k_sigma]),
        "xas_pi": xas_pi.tolist(), "xas_sigma": xas_sigma.tolist(),
        "rixs_pi": pi_cut.tolist(), "rixs_sigma": sigma_cut.tolist(),
        "rixs_pi_map": pi_map.tolist(), "rixs_sigma_map": sigma_map.tolist(),
        "rixs_sigma_at_own_resonance": sigma_map[k_sigma].tolist(),
        "peak_ev": peak, "sigma_peak_ev": _window_peak(loss, sigma_cut),
        "distance_to_1p6_ev": abs(peak - 1.6) if peak is not None else None,
        "relative_peak_area": pi_area / total_area if total_area > 0 else None,
        "pi_sigma_ratio": pi_area / sigma_area if sigma_area > 0 else None,
        "low_energy_weight": _area(loss, pi_cut, 0, 0.5) / total_area if total_area > 0 else None,
        "schur_truncation_diff_ev": abs(peak_diff) if peak_diff is not None else None,
        "schur_spectrum_max_abs_error": float(np.max(np.abs(full - pi_cut))),
        "p_only_peak_ev": _window_peak(loss, p_only), "p_only_rixs_pi": p_only.tolist(),
        "schur_rixs_pi": full.tolist(), "p_only_relative_area_error": check.rel_area_error_vs_exact,
        "p_only_max_amp_error": check.max_amp_error_vs_exact, "q_weight_init": check.q_weight_init,
        "q_weight_final_max": check.q_weight_final_max, "q_dipole_norm_ratio": check.q_dipole_norm_ratio,
    }


def run_la3ni2o7_1p6ev_ablation(
    ominc_ev: Sequence[float] | None = None,
    eloss_ev: Sequence[float] | None = None,
    *,
    temperature_k: float = 20.0,
    intrinsic_fwhm_ev: float = 0.08,
) -> dict[str, Any]:
    """Run independent, predeclared perturbations around the frozen two-hole-cap control.

    The simulated π-XAS maximum on the input grid sets the common incident
    energy for both polarizations. Each complete map and both XAS curves are
    retained. The discrepancy target is used only to label local maxima after
    the calculation. No target intensities or fitted parameters enter the ED.
    """
    baseline = BilayerEmbeddingConfig(model_type="bilayer_ni2o_minimal")
    om = np.asarray(ominc_ev if ominc_ev is not None else baseline.edge_energy_ev + np.arange(-0.5, 6.01, 0.25))
    loss = np.asarray(eloss_ev if eloss_ev is not None else np.linspace(0.0, 3.0, 301))
    for name, grid in (("incident", om), ("loss", loss)):
        if grid.ndim != 1 or len(grid) == 0 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
            raise ValueError(f"The {name} grid must be finite, one-dimensional and strictly increasing")
    if loss[0] > 0 or loss[-1] < 2.5:
        raise ValueError("The loss grid must span [0, 2.5] eV to measure the declared windows")
    if (not np.isfinite(temperature_k) or temperature_k < 0
            or not np.isfinite(intrinsic_fwhm_ev) or intrinsic_fwhm_ev <= 0):
        raise ValueError("Temperature must be finite and nonnegative and intrinsic FWHM finite and positive")
    geom = RIXSGeometry(baseline.edge_energy_ev, two_theta_deg=150.0, theta_deg=20.0)
    control = replace(baseline, model_type="bilayer_ni2o_embedded")
    configs = {
        "baseline_minimal_bilayer": baseline,
        "planar_o_bath_1": replace(control, max_bath_holes=1),
        "planar_o_bath_2": control,
        "enhanced_c4v_cf": replace(control, ds_ev=control.ds_ev + 0.05, ten_dq_ev=control.ten_dq_ev + 0.10),
        "hund_jh_shift": replace(control, F2_dd_ev=1.10 * control.F2_dd_ev, F4_dd_ev=1.10 * control.F4_dd_ev),
        "apical_hybridization_shift": replace(control, t_perp_ev=control.t_perp_ev + 0.10,
                                             delta_apical_ev=control.delta_apical_ev - 0.30),
        "core_hole_screening": replace(control, u_pd_screen_ev=1.0),
        "single_site_ct_comparison": replace(baseline, model_type="single_site_ct_nio6"),
    }
    rows: dict[str, dict[str, Any]] = {}
    for name, config in configs.items():
        row = _ablation_variant(config, om, loss, temperature_k, intrinsic_fwhm_ev, geom)
        rows[name] = row
        base_row = rows["baseline_minimal_bilayer"]
        delta = _difference(row["peak_ev"], base_row["peak_ev"])
        row["shift_mev"] = 1000.0 * delta if delta is not None else None
        # Record both the requested minimal-baseline shift and the matched-cap
        # contrast appropriate to each individual Hamiltonian perturbation.
        reference = "planar_o_bath_2" if name in {
            "enhanced_c4v_cf", "hund_jh_shift", "apical_hybridization_shift", "core_hole_screening",
            "single_site_ct_comparison",
        } else "baseline_minimal_bilayer"
        comparison = rows[reference]
        row["comparison_variant"] = reference
        effect = _difference(row["peak_ev"], comparison["peak_ev"])
        row["shift_vs_control_mev"] = 1000.0 * effect if effect is not None else None
        if name == "baseline_minimal_bilayer":
            note = "Frozen reduced dimer reference at its simulated π-XAS resonance."
        elif row["peak_ev"] is None:
            note = "No resolved interior π peak met the prominence criterion."
        elif comparison["peak_ev"] is None:
            note = "A resolved π peak appears in the window; its reference has no resolved peak."
        else:
            displacement = row["distance_to_1p6_ev"] - comparison["distance_to_1p6_ev"]
            direction = "farther from" if displacement > 0 else "closer to"
            note = (f"The nearest resolved π peak lies {abs(displacement):.3f} eV {direction} 1.60 eV."
                    if abs(displacement) > 1e-8 else "The target distance stays unchanged at the loss-grid resolution.")
        ratio, ref_ratio = row["pi_sigma_ratio"], comparison["pi_sigma_ratio"]
        if name != reference and ratio is not None and ref_ratio and abs(ratio / ref_ratio - 1) < 0.02:
            note += " The integrated π/σ ratio changes by less than 2%."
        if name == "enhanced_c4v_cf":
            note += " Only Ds changes the relative eg energies in this projected shell."
        if name == "core_hole_screening":
            note += " Screening changes intermediate-state resonance weights and leaves final energies fixed."
        if name == "single_site_ct_comparison":
            note += " The single-site shell and ligand manifold also differ, so this contrast mixes effects."
        row["conclusion_note"] = note

    cap1, cap2 = rows["planar_o_bath_1"], rows["planar_o_bath_2"]
    cap_shift = _difference(cap1["peak_ev"], cap2["peak_ev"])
    truncation = abs(cap_shift) if cap_shift is not None else None
    for row in (cap1, cap2):
        row["bath_cap_1_vs_2_diff_ev"] = truncation
    if truncation is not None:
        cap1["conclusion_note"] += f" Admitting the second planar hole changes the peak by {truncation:.3f} eV."
    # The algorithmic ablation reuses the identical control ED and its independently
    # calculated Schur cut. Its projected intensity and shifted peak are reported separately.
    rows["schur_p_only_vs_full_check"] = dict(
        cap2, comparison_variant="planar_o_bath_2", shift_vs_control_mev=0.0,
        conclusion_note=(f"Full Schur and dense ED differ by {cap2['schur_spectrum_max_abs_error']:.3g} "
                         f"in absolute cut intensity. Omitting Q dipole vertices changes the integrated "
                         f"area by {100 * cap2['p_only_relative_area_error']:.2f}%."),
    )
    return {
        "provenance": baseline.provenance, "source": "https://doi.org/10.1038/s41467-024-53863-5",
        "reference_note": (
            "Chen et al. report a feature near 1.6 eV and a correlated Ni2O11 calculation. "
            "The M0 reduced-dimer parameters are frozen NickelSim conventions. The planar orbital, "
            "energies, couplings and perturbation sizes are illustrative model choices."
        ),
        "geometry": {"theta_deg": 20.0, "two_theta_deg": 150.0, "phi_deg": 0.0,
                     "outgoing": "equal mean over pi and sigma"},
        "temperature_k": temperature_k, "intrinsic_fwhm_ev": intrinsic_fwhm_ev,
        "ominc_ev": om.tolist(), "eloss_ev": loss.tolist(),
        "reference_energy_ev": 1.60, "discrepancy_scale_ev": [0.1, 0.3],
        "measurement": (
            "Peak = nearest interior local maximum to 1.60 eV on the loss grid in [1.0, 2.5], "
            "with prominence >=1% of the maximum in that window. Null means unresolved. "
            "Peak area is the pi [1.2, 2.0] integral divided by the pi [0, max loss] integral. "
            "Pi/sigma uses the two [1.2, 2.0] integrated areas at the common pi-XAS resonance. "
            "Low-energy weight includes elastic intensity, integrated from 0 to 0.5 eV. "
            "schur_truncation_diff_ev is the absolute full-Schur versus dense grid peak difference "
            "at fixed bath cap. bath_cap_1_vs_2_diff_ev measures physical truncation across caps."
        ),
        "bath_cap_1_vs_2_diff_ev": truncation, "variants": rows,
    }
