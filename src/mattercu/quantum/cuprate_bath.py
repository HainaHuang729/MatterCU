"""Local one-hole RIXS with discretized O 2p and optional rare-earth 5d channels.

Models `3d^9 + sum_{alpha, k} 3d^10 L_{alpha, k}` exact Kramers-Heisenberg L3 RIXS
(dimension `10 * (1 + n_O + n_R)` in the valence 1-hole sector and `6` in the
`2p^5 3d^10` core-excited sector). Because the extended O-2p band is discretized explicitly
with normalized hybridization weights (`sum_k |V_{alpha, k}|^2 = V_alpha^2`), both the
hybridization-renormalized dd crystal field and the broad high-energy O-2p charge-transfer
continuum emerge microscopically from first-principles 11-WF Wannier inputs without any
phenomenological Gaussian CT tail.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Mapping

import numpy as np
from scipy import linalg

from mattercu.contracts.quantum_solver import SolverDiagnostics, SolverMemoryBudget
from mattercu.quantum.atomic import (
    angular_momentum_d,
    angular_momentum_p,
    dipole_transition_dp,
    spin_matrices_half,
    wigner_d_real_d_orbitals,
)
from mattercu.quantum.cluster_multiplet import EigenstateKH, _spin_orbit_matrix


def discretize_ligand_bath(
    bandwidth_ev: float,
    n_bath: int,
    profile: Literal["semi_elliptic", "uniform"] = "semi_elliptic",
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized bath offsets ``e_k`` (eV) and weights ``w_k`` summing to 1.

    For ``n_bath == 1`` or ``bandwidth_ev == 0``, collapses to a single state at ``0.0``
    with weight ``1.0`` (recovering the exact single-ligand CT limit).
    """
    n = int(n_bath)
    if n < 1:
        raise ValueError(f"n_bath must be >= 1, got {n}.")
    bw = float(bandwidth_ev)
    if bw < 0.0:
        raise ValueError(f"bandwidth_ev must be non-negative, got {bw}.")
    if n == 1 or bw == 0.0:
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)

    half_w = 0.5 * bw
    if profile == "semi_elliptic":
        # Chebyshev Type-II quadrature integrates sqrt(1 - x^2) exactly with weights sum(w) == 1.
        idx = np.arange(1, n + 1, dtype=np.float64)
        theta = np.pi * idx / float(n + 1)
        offsets = -half_w * np.cos(theta)
        weights = (2.0 / float(n + 1)) * (np.sin(theta) ** 2)
        weights /= np.sum(weights)
        return offsets, weights
    if profile == "uniform":
        offsets = np.linspace(-half_w, half_w, n, dtype=np.float64)
        weights = np.full(n, 1.0 / float(n), dtype=np.float64)
        return offsets, weights
    raise ValueError(f"Unknown bath_profile '{profile}'; expected 'semi_elliptic' or 'uniform'.")


def _as_5x5_hermitian(val: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(val, dtype=np.complex128)
    if arr.shape == (5,):
        arr = np.diag(arr)
    elif arr.shape != (5, 5):
        raise ValueError(f"{name} must have shape (5,) or (5, 5), got {arr.shape}.")
    return 0.5 * (arr + arr.conj().T)


def _hybridization_matrix(val: np.ndarray | Sequence[float] | float, name: str) -> np.ndarray:
    arr = np.asarray(val, dtype=np.complex128)
    if arr.ndim == 0:
        return complex(arr) * np.eye(5, dtype=np.complex128)
    if arr.shape == (5,):
        return np.diag(arr)
    if arr.shape == (5, 5):
        return arr.copy()
    raise ValueError(f"{name} must be scalar, (5,), or (5, 5), got {arr.shape}.")


@dataclass(frozen=True)
class CuO4BathConfig:
    """One-hole d shell with independent oxygen and rare-earth bath parameters."""

    bare_cf_hole_ev: np.ndarray | Sequence[float] = (0.3920, 0.3127, 0.3127, 0.0, 0.4208)
    v_pd_ev: np.ndarray | Sequence[float] | float = (1.375, 0.90, 0.90, 2.39, 1.32)
    delta_ct_ev: float = 2.65
    ligand_bandwidth_ev: float = 2.40
    n_bath_per_orbital: int = 12
    ligand_cf_ev: np.ndarray | Sequence[float] | None = None
    bath_profile: Literal["semi_elliptic", "uniform"] = "semi_elliptic"
    zeta_3d_ev: float = 0.102
    zeta_2p_ev: float = 13.6
    edge_energy_ev: float = 930.8
    gamma_ev: float = 0.28
    zeeman_splitting_ev: float = 1e-6
    local_frame_rotation: np.ndarray | None = None
    data_category: str = "dft_computed"
    parameter_source: str = "ab_initio"
    rare_earth_cf_ev: np.ndarray | Sequence[float] | None = None
    v_dr_ev: np.ndarray | Sequence[float] | float | None = None
    rare_earth_delta_ev: float | None = None
    rare_earth_bandwidth_ev: float = 1.6
    n_rare_earth_bath_per_orbital: int = 0
    orbital_self_energy_ev: np.ndarray | Sequence[float] | None = None

    def __post_init__(self) -> None:
        for count in (self.n_bath_per_orbital, self.n_rare_earth_bath_per_orbital):
            if not isinstance(count, (int, np.integer)) or count < 0:
                raise ValueError("Bath counts must be non-negative integers.")
        if self.n_rare_earth_bath_per_orbital and (self.rare_earth_delta_ev is None or self.v_dr_ev is None):
            raise ValueError("An enabled rare-earth bath needs rare_earth_delta_ev and v_dr_ev.")

    @classmethod
    def from_wannier_11wf_summary(
        cls,
        wannier_11wf: Mapping[str, Any],
        *,
        delta_ct_ev: float = 2.50,
        ligand_bandwidth_ev: float = 2.40,
        t_pp_ev: float = 0.0,
        n_bath_per_orbital: int = 12,
        include_ligand_cf: bool = False,
        bath_profile: Literal["semi_elliptic", "uniform"] = "semi_elliptic",
        edge_energy_ev: float = 930.8,
        gamma_ev: float = 0.28,
        zeta_3d_ev: float = 0.102,
        zeta_2p_ev: float = 13.6,
        parameter_source: str = "ab_initio",
    ) -> CuO4BathConfig:
        """Construct ``CuO4BathConfig`` from archived 11-WF (Cu:d + O:p) Wannier parameters.

        Uses exact square-planar ``D4h`` ligand-symmetry molecular-orbital projections:
          - ``V(dz2)   = 2 * |t(dz2, Ox_px)|``
          - ``V(dxz)   = sqrt(2) * |t(dxz, Ox_pz)|``
          - ``V(dyz)   = sqrt(2) * |t(dxz, Ox_pz)|``
          - ``V(dx2-y2)= 2 * |t(dx2-y2, Ox_px)|``
          - ``V(dxy)   = 2 * |t(dxy, Ox_py)|``
        When ``t_pp_ev != 0``, applies the exact ``D4h`` nearest-neighbor O-O hopping
        diagonal ligand shift ``[+2 t_pp, 0, 0, -2 t_pp, +2 t_pp]`` in the 1-hole basis.
        When ``include_ligand_cf=True``, parses ``onsite_p_electron_ev`` in Wannier90's
        canonical ``(pz, px, py)`` projection order on ``Ox`` (indices 0..2) and ``Oy``
        (indices 3..5) and converts electron energies to 1-hole energies ``-eps_p``.
        """
        if "bare_cf_hole_diag_ev" in wannier_11wf:
            bare_cf = np.asarray(wannier_11wf["bare_cf_hole_diag_ev"], dtype=np.float64)
        elif "onsite_d_electron_ev" in wannier_11wf:
            ed = np.asarray(wannier_11wf["onsite_d_electron_ev"], dtype=np.float64)
            bare_cf = float(ed[3]) - ed
        else:
            raise ValueError("wannier_11wf must contain 'bare_cf_hole_diag_ev' or 'onsite_d_electron_ev'.")

        t_z2 = abs(float(wannier_11wf.get("t_dz2_ox_px_ev", 0.65)))
        t_xz = abs(float(wannier_11wf.get("t_dxz_ox_pz_ev", 0.63)))
        t_x2y2 = abs(float(wannier_11wf.get("t_dx2y2_ox_px_ev", 1.19)))
        t_xy = abs(float(wannier_11wf.get("t_dxy_ox_py_ev", 0.66)))
        v_pd = np.array(
            [2.0 * t_z2, np.sqrt(2.0) * t_xz, np.sqrt(2.0) * t_xz, 2.0 * t_x2y2, 2.0 * t_xy],
            dtype=np.float64,
        )

        ligand_cf: np.ndarray | None = None
        if include_ligand_cf and "onsite_p_electron_ev" in wannier_11wf:
            ep = np.asarray(wannier_11wf["onsite_p_electron_ev"], dtype=np.float64)
            if ep.shape == (6,):
                # Wannier90 canonical O:p order: Ox=(pz, px, py), Oy=(pz, px, py)
                ep_pi_out = 0.5 * (ep[0] + ep[3])
                ep_sigma = 0.5 * (ep[1] + ep[5])
                ep_pi_in = 0.5 * (ep[2] + ep[4])
                # In 1-hole picture: E_hole(p) = -eps_elec(p) + const
                ep_hole = np.array(
                    [0.0, ep_sigma - ep_pi_out, ep_sigma - ep_pi_out, 0.0, ep_sigma - ep_pi_in],
                    dtype=np.float64,
                )
                ligand_cf = ep_hole - float(np.mean(ep_hole))

        if float(t_pp_ev) != 0.0:
            t_pp = float(t_pp_ev)
            t_pp_shift = np.array([2.0 * t_pp, 0.0, 0.0, -2.0 * t_pp, 2.0 * t_pp], dtype=np.float64)
            ligand_cf = t_pp_shift if ligand_cf is None else ligand_cf + t_pp_shift

        return cls(
            bare_cf_hole_ev=bare_cf,
            v_pd_ev=v_pd,
            delta_ct_ev=float(delta_ct_ev),
            ligand_bandwidth_ev=float(ligand_bandwidth_ev),
            n_bath_per_orbital=int(n_bath_per_orbital),
            ligand_cf_ev=ligand_cf,
            bath_profile=bath_profile,
            zeta_3d_ev=float(zeta_3d_ev),
            zeta_2p_ev=float(zeta_2p_ev),
            edge_energy_ev=float(edge_energy_ev),
            gamma_ev=float(gamma_ev),
            parameter_source=parameter_source,
        )

    @classmethod
    def from_wannier_5wf_11wf_hybrid(
        cls,
        wannier_5wf: Mapping[str, Any],
        wannier_11wf: Mapping[str, Any],
        *,
        delta_ct_ev: float = 1.25,
        ligand_bandwidth_ev: float = 2.40,
        t_pp_ev: float = 0.0,
        n_bath_per_orbital: int = 12,
        bath_profile: Literal["semi_elliptic", "uniform"] = "semi_elliptic",
        max_iter: int = 16,
        damping: float = 0.7,
        edge_energy_ev: float = 930.8,
        gamma_ev: float = 0.28,
        zeta_3d_ev: float = 0.102,
        zeta_2p_ev: float = 13.6,
        parameter_source: str = "ab_initio",
    ) -> CuO4BathConfig:
        """Self-energy match ``bare_cf_hole_ev`` so 11-WF bath poles match 5-WF DFT ``dd`` energies.

        Uses only DFT ``wannier_5wf`` crystal-field downfolded poles and ``wannier_11wf``
        ``V_pd`` hoppings (zero experimental parameters), combining lattice-downfolded
        ``dd`` splittings with explicit ``O-2p`` charge-transfer continua.
        """
        if "cf_hole_diag_ev" in wannier_5wf:
            w5 = np.asarray(wannier_5wf["cf_hole_diag_ev"], dtype=np.float64)
        elif "onsite_electron_ev" in wannier_5wf:
            ed = np.asarray(wannier_5wf["onsite_electron_ev"], dtype=np.float64)
            w5 = float(ed[3]) - ed
        else:
            raise ValueError("wannier_5wf must contain 'cf_hole_diag_ev' or 'onsite_electron_ev'.")
        w5 = w5 - float(w5[3])

        base_cfg = cls.from_wannier_11wf_summary(
            wannier_11wf,
            delta_ct_ev=delta_ct_ev,
            ligand_bandwidth_ev=ligand_bandwidth_ev,
            t_pp_ev=t_pp_ev,
            n_bath_per_orbital=n_bath_per_orbital,
            include_ligand_cf=False,
            bath_profile=bath_profile,
            edge_energy_ev=edge_energy_ev,
            gamma_ev=gamma_ev,
            zeta_3d_ev=zeta_3d_ev,
            zeta_2p_ev=zeta_2p_ev,
            parameter_source=parameter_source,
        )

        bare = w5.copy()
        for _ in range(int(max_iter)):
            cfg_cur = replace(base_cfg, bare_cf_hole_ev=bare)
            model_cur = CuO4BathRIXSModel(config=cfg_cur)
            e, v = model_cur.evals_init_ev, model_cur.evecs_init
            dom_e = np.zeros(5, dtype=np.float64)
            for orb in range(5):
                w_orb = np.abs(v[2 * orb, :]) ** 2 + np.abs(v[2 * orb + 1, :]) ** 2
                dom_e[orb] = float(e[int(np.argmax(w_orb))])
            dom_e -= dom_e[3]
            diff = w5 - dom_e
            if float(np.max(np.abs(diff))) < 1e-3:
                break
            bare = bare + float(damping) * diff
            bare -= bare[3]
        return replace(base_cfg, bare_cf_hole_ev=bare)

    @classmethod
    def from_wannier_16wf_ni_o_r(
        cls,
        wannier_5wf: Mapping[str, Any],
        wannier_11wf: Mapping[str, Any],
        wannier_16wf: Mapping[str, Any],
        *,
        delta_ct_ev: float | None = None,
        delta_r_ev: float | None = None,
        ligand_bandwidth_ev: float = 2.6,
        rare_earth_bandwidth_ev: float = 1.6,
        n_bath_per_orbital: int = 12,
        n_rare_earth_bath_per_orbital: int = 6,
        include_o_bath: bool = True,
        include_rare_earth: bool = True,
        orbital_self_energy_ev: np.ndarray | Sequence[float] | None = None,
        edge_energy_ev: float = 853.0,
        zeta_3d_ev: float = 0.083,
        zeta_2p_ev: float = 11.51,
        gamma_ev: float = 0.50,
        parameter_source: str = "ab_initio_16wf",
    ) -> CuO4BathConfig:
        """Build a local Ni model in Wannier order (z2, xz, yz, x2-y2, xy).

        With oxygen, match the 5-WF poles using the 11-WF O bath. Without
        oxygen, use the 16-WF Ni onsite field. R levels represent positive
        electron-transfer costs eps_R - eps_Ni[x2-y2] in this effective basis.
        The OP summary archives only two scalars of the Ni-Sm 5x5 hopping
        matrix. The z2 element is known. Assigning the reported maximum to
        x2-y2 is a diagonal proxy. Its Schur hybridization is frequency
        dependent, but the archive does not determine the full lattice H(R).
        """
        ed = np.asarray(wannier_16wf["onsite_ni_d_ev"], dtype=float)
        if ed.shape != (5,):
            raise ValueError("onsite_ni_d_ev must contain five orbital energies.")
        if n_bath_per_orbital < 0 or n_rare_earth_bath_per_orbital < 0:
            raise ValueError("Bath counts must be non-negative.")
        common = dict(
            ligand_bandwidth_ev=ligand_bandwidth_ev,
            edge_energy_ev=edge_energy_ev,
            zeta_3d_ev=zeta_3d_ev,
            zeta_2p_ev=zeta_2p_ev,
            gamma_ev=gamma_ev,
            parameter_source=parameter_source,
        )
        if include_o_bath and n_bath_per_orbital:
            # The older Cu factory accepts fallback hoppings. Require Ni data here.
            missing = {
                "t_dx2y2_ox_px_ev",
                "t_dz2_ox_px_ev",
                "t_dxz_ox_pz_ev",
                "t_dxy_ox_py_ev",
            } - wannier_11wf.keys()
            if missing:
                raise ValueError(f"Missing 11-WF Ni-O hoppings: {sorted(missing)}")
            if delta_ct_ev is None:
                delta_ct_ev = (
                    wannier_11wf["onsite_d_electron_ev"][3] - wannier_11wf["onsite_p_electron_ev"][1]
                )
            base = cls.from_wannier_5wf_11wf_hybrid(
                wannier_5wf,
                wannier_11wf,
                delta_ct_ev=delta_ct_ev,
                n_bath_per_orbital=n_bath_per_orbital,
                **common,
            )
        else:
            base = cls(
                bare_cf_hole_ev=float(ed[3]) - ed,
                n_bath_per_orbital=0,
                v_pd_ev=0.0,
                delta_ct_ev=0.0,
                **common,
            )
        if include_rare_earth and n_rare_earth_bath_per_orbital:
            er = np.asarray(wannier_16wf["onsite_sm_d_ev"], dtype=float)
            if er.shape != (5,):
                raise ValueError("onsite_sm_d_ev must contain five orbital energies.")
            center = float(np.mean(er))
            base = replace(
                base,
                rare_earth_cf_ev=er - center,
                rare_earth_delta_ev=center - float(ed[3]) if delta_r_ev is None else delta_r_ev,
                v_dr_ev=(
                    abs(wannier_16wf["t_nidz2_smdz2_000_ev"]),
                    0,
                    0,
                    wannier_16wf["max_abs_ni_sm_ev"],
                    0,
                ),
                rare_earth_bandwidth_ev=rare_earth_bandwidth_ev,
                n_rare_earth_bath_per_orbital=n_rare_earth_bath_per_orbital,
            )
        return replace(base, orbital_self_energy_ev=orbital_self_energy_ev)


@dataclass
class CuO4BathRIXSModel(EigenstateKH):
    """Exact one-hole Kramers-Heisenberg solver for a d shell coupled to O and R baths."""

    config: CuO4BathConfig = field(default_factory=CuO4BathConfig)

    def __post_init__(self) -> None:
        cfg = self.config
        self.edge_energy_ev = float(cfg.edge_energy_ev)
        self.gamma_ev = float(cfg.gamma_ev)
        self.data_category = str(cfg.data_category)
        self.parameter_source = str(cfg.parameter_source)

        self._cf_5x5 = _as_5x5_hermitian(cfg.bare_cf_hole_ev, "bare_cf_hole_ev")
        self._v_pd_5x5 = _hybridization_matrix(cfg.v_pd_ev, "v_pd_ev")

        if cfg.ligand_cf_ev is None:
            self._lig_cf_5x5 = np.zeros((5, 5), dtype=np.complex128)
        else:
            self._lig_cf_5x5 = _as_5x5_hermitian(cfg.ligand_cf_ev, "ligand_cf_ev")

        if cfg.local_frame_rotation is None:
            self._local_rot = np.eye(3, dtype=np.float64)
            self._has_local_rot = False
        else:
            rot = np.asarray(cfg.local_frame_rotation, dtype=np.float64)
            _ = wigner_d_real_d_orbitals(rot)
            self._local_rot = rot.copy()
            self._has_local_rot = True

        self._T_dp = dipole_transition_dp()
        self._L_d = angular_momentum_d()
        self._L_p = angular_momentum_p()
        self._S_half = spin_matrices_half()
        self._build_bath_cluster()

    @classmethod
    def from_wannier_11wf_summary(
        cls,
        wannier_11wf: Mapping[str, Any],
        **kwargs: Any,
    ) -> CuO4BathRIXSModel:
        """Instantiate ``CuO4BathRIXSModel`` directly from an archived 11-WF dictionary."""
        return cls(config=CuO4BathConfig.from_wannier_11wf_summary(wannier_11wf, **kwargs))

    @classmethod
    def from_wannier_5wf_11wf_hybrid(
        cls,
        wannier_5wf: Mapping[str, Any],
        wannier_11wf: Mapping[str, Any],
        **kwargs: Any,
    ) -> CuO4BathRIXSModel:
        """Instantiate ``CuO4BathRIXSModel`` with 5-WF DFT dd poles matched to 11-WF O-2p bath."""
        return cls(config=CuO4BathConfig.from_wannier_5wf_11wf_hybrid(wannier_5wf, wannier_11wf, **kwargs))

    @classmethod
    def from_wannier_16wf_ni_o_r(
        cls,
        wannier_5wf: Mapping[str, Any],
        wannier_11wf: Mapping[str, Any],
        wannier_16wf: Mapping[str, Any],
        **kwargs: Any,
    ) -> CuO4BathRIXSModel:
        """Instantiate the Ni/O/R model from the archived Wannier summaries."""
        return cls(
            config=CuO4BathConfig.from_wannier_16wf_ni_o_r(wannier_5wf, wannier_11wf, wannier_16wf, **kwargs)
        )

    def _build_bath_cluster(self) -> None:
        cfg = self.config
        offsets, weights = (
            discretize_ligand_bath(
                cfg.ligand_bandwidth_ev,
                cfg.n_bath_per_orbital,
                profile=cfg.bath_profile,
            )
            if cfg.n_bath_per_orbital
            else (np.empty(0), np.empty(0))
        )
        self._bath_offsets_ev = offsets
        self._bath_weights = weights
        self._o_stop = 10 * (1 + len(offsets))
        n_r = cfg.n_rare_earth_bath_per_orbital
        dim_init = self._o_stop + 10 * n_r

        # 3d 1-hole Hamiltonian (matching ClusterParameters._build_1body_d_and_p exactly)
        ls_d = _spin_orbit_matrix(self._L_d)
        h_d = np.kron(self._cf_5x5, np.eye(2, dtype=np.complex128)) - float(cfg.zeta_3d_ev) * ls_d
        if cfg.orbital_self_energy_ev is not None:
            h_d = h_d + np.kron(
                _as_5x5_hermitian(cfg.orbital_self_energy_ev, "orbital_self_energy_ev"), np.eye(2)
            )
        if cfg.zeeman_splitting_ev != 0.0:
            h_d = h_d - float(cfg.zeeman_splitting_ev) * np.kron(np.eye(5), self._S_half[2])
        h_d = 0.5 * (h_d + h_d.conj().T)

        # 2p 1-hole core Hamiltonian (6-dim)
        ls_p = _spin_orbit_matrix(self._L_p)
        h_p = -float(cfg.zeta_2p_ev) * ls_p
        h_p = 0.5 * (h_p + h_p.conj().T)

        h_init = np.zeros((dim_init, dim_init), dtype=np.complex128)
        h_init[:10, :10] = h_d

        def add_bath(start, energies, quadrature, onsite, hopping):
            eye2 = np.eye(2, dtype=np.complex128)
            base_so, v_so = np.kron(onsite, eye2), np.kron(hopping, eye2)
            for k, (eps_k, w_k) in enumerate(zip(energies, quadrature)):
                sl = slice(start + 10 * k, start + 10 * (k + 1))
                h_init[sl, sl] = base_so + float(eps_k) * np.eye(10, dtype=np.complex128)
                coup = np.sqrt(float(w_k)) * v_so
                h_init[:10, sl] = coup
                h_init[sl, :10] = coup.conj().T

        if len(offsets):
            # O onsite center in the original nio6_3d9_ct convention.
            ct_center = float(np.real(np.trace(self._cf_5x5)) / 5.0) + float(cfg.delta_ct_ev)
            add_bath(10, offsets, weights, self._lig_cf_5x5 + ct_center * np.eye(5), self._v_pd_5x5)
        if n_r:
            er, wr = discretize_ligand_bath(cfg.rare_earth_bandwidth_ev, n_r, cfg.bath_profile)
            if len(er) != n_r:  # Retain the configured multiplicity in the flat R-band limit.
                er, wr = np.zeros(n_r), np.full(n_r, 1 / n_r)
            onsite_r = cfg.rare_earth_delta_ev * np.eye(5, dtype=np.complex128)
            if cfg.rare_earth_cf_ev is not None:
                onsite_r += _as_5x5_hermitian(cfg.rare_earth_cf_ev, "rare_earth_cf_ev")
            add_bath(self._o_stop, er, wr, onsite_r, _hybridization_matrix(cfg.v_dr_ev, "v_dr_ev"))

        h_init = 0.5 * (h_init + h_init.conj().T)
        self._H_init = h_init
        self._H_dd = h_d
        self._H_bath = h_init[10:, 10:].copy()
        self._V_d_bath = h_init[:10, 10:].copy()
        self._H_inter = h_p.copy()

        # Dipole transitions: absorption removes a 3d hole and creates a 2p core hole (shape 3 x 6 x dim_init)
        t_dp = self._T_dp
        if self._has_local_rot:
            t_dp = np.einsum("ab,bmq->amq", self._local_rot, t_dp)
        t_so = np.array([np.kron(orb, np.eye(2, dtype=np.complex128)).T for orb in t_dp], dtype=np.complex128)
        d_abs = np.zeros((3, 6, dim_init), dtype=np.complex128)
        d_abs[:, :, :10] = t_so
        self._D_abs = d_abs

        e_i, v_i = linalg.eigh(h_init)
        e_n, v_n = linalg.eigh(h_p)
        self.evals_init_ev = np.real(e_i - e_i[0])
        self.evecs_init = v_i
        self.evals_inter_ev = np.real(e_n - e_n[0]) + float(self.edge_energy_ev)
        self.evecs_inter = v_n
        self._D_eig = np.array([v_n.conj().T @ d_abs[a] @ v_i for a in range(3)], dtype=np.complex128)
        self._gs_energy_ev = float(np.real(e_i[0]))

    def schur_effective_d_hamiltonian(self, z_ev: complex) -> tuple[np.ndarray, np.ndarray]:
        """Return exact 10x10 bath-eliminated Schur ``H_eff(z)`` and Green's block ``G_dd(z)``.

        ``z_ev`` is in the unshifted internal 1-hole energy convention (same origin as
        ``self._H_init``), so for an excitation energy ``omega_ev`` relative to the ground
        state pass ``z_ev = self._gs_energy_ev + omega_ev + 1j * eta``.
        """
        z = complex(z_ev)
        n_b = self._H_bath.shape[0]
        if n_b == 0:
            h_eff = self._H_dd.copy()
        else:
            inv_bath_v = linalg.solve(
                z * np.eye(n_b, dtype=np.complex128) - self._H_bath, self._V_d_bath.conj().T
            )
            sigma = self._V_d_bath @ inv_bath_v
            h_eff = self._H_dd + sigma
        g_dd = linalg.inv(z * np.eye(10, dtype=np.complex128) - h_eff)
        return h_eff, g_dd

    def ground_state_character(self) -> dict[str, Any]:
        """Return the ground-state hole weights on the d shell, oxygen and rare-earth baths."""
        v0_sq = np.abs(self.evecs_init[:, 0]) ** 2
        d_so_weights = v0_sq[:10]
        orb_weights = [float(d_so_weights[2 * m] + d_so_weights[2 * m + 1]) for m in range(5)]
        n_d = float(sum(orb_weights))
        n_o = float(np.sum(v0_sq[10 : self._o_stop]))
        n_r = float(np.sum(v0_sq[self._o_stop :]))
        return {
            "n_d_holes": n_d,
            "n_o_ligand_holes": n_o,
            "n_rare_earth_holes": n_r,
            "n_ligand_holes": n_o + n_r,
            "orbital_hole_weights": {
                "dz2": orb_weights[0],
                "dxz": orb_weights[1],
                "dyz": orb_weights[2],
                "dx2-y2": orb_weights[3],
                "dxy": orb_weights[4],
            },
            "dim_init": int(self._H_init.shape[0]),
            "n_bath_per_orbital": int(len(self._bath_offsets_ev)),
            "n_rare_earth_bath_per_orbital": int(self.config.n_rare_earth_bath_per_orbital),
        }

    def projected_spin_basis(self, dimension: int) -> np.ndarray:
        """Identity and total-spin generators in the lowest ``dimension`` ground eigenstates."""
        v = self.evecs_init[:, :dimension]
        n_blocks = 1 + len(self._bath_offsets_ev) + self.config.n_rare_earth_bath_per_orbital
        eye_spatial = np.eye(5 * n_blocks, dtype=np.complex128)
        spins = [np.kron(eye_spatial, self._S_half[a]) for a in range(3)]
        return np.array([np.eye(dimension, dtype=np.complex128), *(v.conj().T @ op @ v for op in spins)])

    def l3_scalar_numerator(self, dimension: int) -> np.ndarray | None:
        """Cartesian scalar numerator in P for the separated 2p3/2 pole of the 1-hole CuO4 bath."""
        if int(dimension) != 2:
            return None
        if self.evals_inter_ev[4] - self.evals_inter_ev[3] <= self.gamma_ev:
            return None
        dip = self._D_eig[:, :4, :dimension]
        return np.einsum("ami,bmi->ab", dip.conj(), dip) / dimension

    def estimate_memory_budget(self, max_memory_mb: float = 2048.0) -> SolverMemoryBudget:
        dim_i = int(self._H_init.shape[0])
        dim_n = int(self._H_inter.shape[0])
        dense_mb = float(((dim_i**2 + dim_n**2) * 16) / (1024.0**2))
        return SolverMemoryBudget(
            max_memory_mb=float(max_memory_mb),
            estimated_memory_mb=dense_mb,
            hilbert_dim_init=dim_i,
            hilbert_dim_inter=dim_n,
            dense_matrix_mb_if_materialized=dense_mb,
            exceeds_budget=bool(dense_mb > float(max_memory_mb)),
            strategy="dense_cuo4_bath_ed",
        )

    def solver_diagnostics(self) -> SolverDiagnostics:
        dim_i = int(self._H_init.shape[0])
        dim_n = int(self._H_inter.shape[0])
        return SolverDiagnostics(
            backend="cuo4_bath_ed",
            hilbert_dim_init=dim_i,
            hilbert_dim_inter=dim_n,
            krylov_steps_used=0,
            max_eigen_residual=0.0,
            max_resolvent_residual=0.0,
            materialized_dense_hamiltonian=True,
            memory_budget=self.estimate_memory_budget(),
            truncation_notes=(),
        )


__all__ = [
    "CuO4BathConfig",
    "CuO4BathRIXSModel",
    "discretize_ligand_bath",
]
