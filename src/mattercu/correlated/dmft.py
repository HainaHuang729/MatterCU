"""Paramagnetic Bethe, projected Wannier, and bilayer cellular DMFT."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Callable, Literal

import numpy as np
from scipy.optimize import bisect
from scipy.special import betaincinv

from mattercu.contracts.correlated import (
    DMFTConfig,
    DMFTConvergenceDiagnostics,
    FrequencyGrid,
    GreensFunctionContract,
    HighFrequencyMoments,
    OrbitalBasisConvention,
)
from .ed_impurity import (
    AndersonImpurityModel,
    BathParameters,
    EDImpuritySolver,
    ImpurityResult,
    IPTImpuritySolver,
    _inverse,
    _matsubara_occupancies,
    fit_bath_parameters,
)

if TYPE_CHECKING:
    from mattercu.electronic.wannier90 import Wannier90Hamiltonian


def _mesh(shape):
    if len(shape) != 3 or any(not isinstance(n, (int, np.integer)) or n <= 0 for n in shape):
        raise ValueError("k_mesh requires three positive integer subdivisions")
    axes = [np.arange(n) / n for n in shape]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _k_points(points):
    k = np.asarray(points)
    if np.iscomplexobj(k) or k.ndim != 2 or k.shape[1] != 3 or not len(k) or not np.all(np.isfinite(k)):
        raise ValueError("k_points_rlu must be a finite real array of shape (Nk, 3)")
    return np.asarray(k, dtype=float)


def _bilayer_bloch(k, *, t_perp_ev, t_inplane_ev):
    dispersion = -2 * t_inplane_ev * np.cos(2 * np.pi * k[:, :2]).sum(axis=1)
    return dispersion[:, None, None] * np.eye(2) - t_perp_ev * np.array([[0.0, 1.0], [1.0, 0.0]])


@dataclass(frozen=True)
class DMFTLatticeProblem:
    kind: Literal["bethe", "wannier", "bilayer"] = "bethe"
    half_bandwidth_ev: float = 1.0
    h_k_ev: np.ndarray | None = None
    correlated_orbitals: tuple[int, ...] = (0,)
    basis: OrbitalBasisConvention = field(default_factory=lambda: OrbitalBasisConvention(("d",)))
    k_points_rlu: np.ndarray | None = field(default=None, repr=False, compare=False)
    bloch_evaluator: Callable | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        active = tuple(self.correlated_orbitals)
        if (
            not active
            or len(set(active)) != len(active)
            or len(active) != len(self.basis.orbital_labels)
            or any(not isinstance(i, (int, np.integer)) or i < 0 for i in active)
        ):
            raise ValueError("Supply a unique active orbital index for each basis label")
        object.__setattr__(self, "correlated_orbitals", active)
        if self.kind == "bethe":
            if (
                active != (0,)
                or self.h_k_ev is not None
                or not (np.isfinite(self.half_bandwidth_ev) and self.half_bandwidth_ev > 0)
            ):
                raise ValueError("The single Bethe band requires a finite positive half-bandwidth")
        elif self.kind in ("wannier", "bilayer"):
            hk = np.array(self.h_k_ev, dtype=complex, copy=True)
            if (
                hk.ndim != 3
                or not len(hk)
                or hk.shape[1] != hk.shape[2]
                or max(active) >= hk.shape[1]
                or not np.all(np.isfinite(hk))
                or not np.allclose(hk, hk.conj().swapaxes(1, 2), atol=1e-12, rtol=0)
            ):
                raise ValueError("Supply Hermitian Bloch matrices and valid correlated_orbitals")
            hk.setflags(write=False)
            object.__setattr__(self, "h_k_ev", hk)
            if self.k_points_rlu is not None:
                k = _k_points(self.k_points_rlu).copy()
                if len(k) != len(hk):
                    raise ValueError("Supply one k point per stored Bloch matrix")
                k.setflags(write=False)
                object.__setattr__(self, "k_points_rlu", k)
        else:
            raise ValueError("Unknown DMFT lattice")

    @classmethod
    def bethe(cls, half_bandwidth_ev=1.0):
        return cls("bethe", half_bandwidth_ev)

    @classmethod
    def from_wannier(cls, hamiltonian: Wannier90Hamiltonian, k_mesh=(8, 8, 4), correlated_orbitals=None):
        active = tuple(range(hamiltonian.num_wann) if correlated_orbitals is None else correlated_orbitals)
        labels = hamiltonian.orbital_labels or tuple(f"w{i}" for i in range(hamiltonian.num_wann))
        if any(not 0 <= i < len(labels) for i in active):
            raise ValueError("Active orbital outside the Wannier Hamiltonian")
        basis = OrbitalBasisConvention(tuple(labels[i] for i in active))
        k = _mesh(k_mesh)
        return cls(
            "wannier",
            h_k_ev=hamiltonian.bloch_hamiltonian(k),
            correlated_orbitals=active,
            basis=basis,
            k_points_rlu=k,
            bloch_evaluator=hamiltonian.bloch_hamiltonian,
        )

    @classmethod
    def bilayer(cls, t_perp_ev=0.635, t_inplane_ev=0.110, k_mesh=(12, 12, 1)):
        """Two-site dz² reduction for La3Ni2O7, with bonding splitting 2 t_perp.

        The hopping magnitudes are the nearest-neighbor dz² entries of Luo et al.,
        Phys. Rev. Lett. 131, 126001 (2023), Table I. The onsite energy is the
        reference zero. Each Ni layer contributes one correlated spatial orbital.
        """
        k = _mesh(k_mesh)
        bloch = partial(_bilayer_bloch, t_perp_ev=t_perp_ev, t_inplane_ev=t_inplane_ev)
        basis = OrbitalBasisConvention(("Ni1:dz2", "Ni2:dz2"), site_indices=(0, 1))
        return cls(
            "bilayer",
            h_k_ev=bloch(k),
            correlated_orbitals=(0, 1),
            basis=basis,
            k_points_rlu=k,
            bloch_evaluator=bloch,
        )

    def bloch_matrices(self, k_points_rlu, *, h_k_path=None):
        """Evaluate a Wannier/bilayer path, or bind explicitly paired path matrices.

        For a Bethe band k_x in [0,1] is the semicircular energy quantile.
        A bare table without stored coordinates follows the caller's row order.
        """
        k = _k_points(k_points_rlu)
        if h_k_path is not None:
            hk = np.asarray(h_k_path, dtype=complex)
            n = 1 if self.kind == "bethe" else self.h_k_ev.shape[-1]
            if (
                hk.shape != (len(k), n, n)
                or not np.all(np.isfinite(hk))
                or not np.allclose(hk, hk.conj().swapaxes(1, 2), rtol=0, atol=1e-12)
            ):
                raise ValueError("h_k_path must contain one Hermitian Bloch matrix per path point")
            return hk
        if self.kind == "bethe":
            quantile = k[:, 0]
            if np.any((quantile < 0) | (quantile > 1)):
                raise ValueError("Bethe energy quantiles must lie in [0, 1]")
            return (self.half_bandwidth_ev * (2 * betaincinv(1.5, 1.5, quantile) - 1))[:, None, None]
        if self.bloch_evaluator is not None:
            return self.bloch_evaluator(k)
        if self.k_points_rlu is None:
            if len(k) == len(self.h_k_ev):
                return self.h_k_ev
            raise ValueError("An unlabelled Bloch table requires matching rows or an explicit h_k_path")
        indices = []
        for point in k:
            delta = self.k_points_rlu - point
            matches = np.flatnonzero(np.max(abs(delta - np.rint(delta)), axis=1) <= 1e-12)
            if not len(matches):
                raise ValueError("Point outside the stored Bloch table. Supply h_k_path for this path")
            indices.append(matches[0])
        return self.h_k_ev[indices]

    def _project(self, a):
        active = np.asarray(self.correlated_orbitals)
        return a[..., active[:, None], active]

    @property
    def local_hamiltonian_ev(self):
        if self.kind == "bethe":
            return np.zeros((1, 1))
        return self._project(self.h_k_ev.mean(axis=0))

    @property
    def dispersion_variance_ev2(self):
        if self.kind == "bethe":
            return np.array([[(self.half_bandwidth_ev / 2) ** 2]])
        h = self.local_hamiltonian_ev
        return self._project((self.h_k_ev @ self.h_k_ev).mean(axis=0)) - h @ h

    def local_green(self, grid: FrequencyGrid, self_energy=None, mu_ev=0.0, v_dc_ev=0.0):
        """Invert the full Bloch matrix before projecting onto the active orbitals."""
        z = grid.complex_frequencies
        m = len(self.correlated_orbitals)
        sigma = np.zeros((len(z), m, m), complex) if self_energy is None else np.asarray(self_energy)
        if sigma.shape != (len(z), m, m):
            raise ValueError("Self-energy shape must match frequency and active orbital axes")
        if self.kind == "bethe":
            a = z + mu_ev + v_dc_ev - sigma[:, 0, 0]
            d = self.half_bandwidth_ev
            # The product of principal roots follows a into either half-plane.
            # Rationalization avoids subtracting two nearly equal large numbers.
            root = np.sqrt(a - d) * np.sqrt(a + d)
            return (2 / (a + root))[:, None, None]
        g = np.empty(sigma.shape, complex)
        for block, resolvent in self._resolvent_blocks(grid, self.h_k_ev, sigma, mu_ev, v_dc_ev):
            g[block] = self._project(resolvent.mean(axis=1))
        return g

    def _resolvent_blocks(self, grid, hk, sigma, mu_ev, v_dc_ev):
        """Embed the active self-energy before inverting full Bloch matrices (w,k,m,m)."""
        z = grid.complex_frequencies
        n, m = hk.shape[-1], len(self.correlated_orbitals)
        active = np.asarray(self.correlated_orbitals)
        inverse = (z + mu_ev)[:, None, None] * np.eye(n, dtype=complex)
        inverse[:, active[:, None], active] -= sigma - v_dc_ev * np.eye(m)
        chunk = max(1, 500_000 // hk.size)
        for i in range(0, len(z), chunk):
            block = slice(i, i + chunk)
            yield block, _inverse(inverse[block, None] - hk)

    def _weiss(self, grid, g, sigma, mu, dc):
        bare = (grid.complex_frequencies + mu + dc)[:, None, None] * np.eye(
            g.shape[-1]
        ) - self.local_hamiltonian_ev
        if self.kind == "bethe":
            delta = (self.half_bandwidth_ev / 2) ** 2 * g
            return _inverse(bare - delta), delta
        inverse = _inverse(g) + sigma
        return _inverse(inverse), bare - inverse

    def _contract(self, grid, impurity_gf, mu, dc, moments):
        sigma = impurity_gf.self_energy_Sigma
        g = self.local_green(grid, sigma, mu, dc)
        g0, delta = self._weiss(grid, g, sigma, mu, dc)
        return GreensFunctionContract(
            grid, self.basis, g, g0, delta, sigma, impurity_gf.sigma_inf_ev, moments
        )


@dataclass
class DMFTResult:
    greens_function: GreensFunctionContract
    diagnostics: DMFTConvergenceDiagnostics
    bath_parameters: BathParameters | None
    occupancies: np.ndarray  # spin-summed local lattice density per active orbital
    double_occupancies: np.ndarray  # impurity <n_up n_down>
    quasiparticle_weights: np.ndarray
    mu_ev: float
    v_dc_ev: float
    impurity: ImpurityResult
    lattice: DMFTLatticeProblem

    def on_grid(self, grid: FrequencyGrid) -> GreensFunctionContract:
        """Re-evaluate an ED lattice spectrum with the final impurity self-energy."""
        gf = self.impurity.on_grid(grid)
        return self.lattice._contract(grid, gf, self.mu_ev, self.v_dc_ev, self.greens_function.moments_G)


def _chemical_potential(lattice, grid, sigma, sigma_inf, mu, dc, target):
    h = lattice.local_hamiltonian_ev + sigma_inf
    eye = np.eye(len(h))

    def mismatch(trial):
        g = lattice.local_green(grid, sigma, trial, dc)
        return _matsubara_occupancies(grid, g, h - (trial + dc) * eye).sum() - target

    if abs(mismatch(mu)) <= 1e-10:
        return mu
    width = max(1.0, np.max(np.abs(h)), np.sqrt(np.max(abs(lattice.dispersion_variance_ev2))))
    for _ in range(40):
        lo, hi = mu - width, mu + width
        if mismatch(lo) <= 0 <= mismatch(hi):
            return bisect(mismatch, lo, hi, xtol=1e-11)
        width *= 2
    raise ValueError("Could not bracket target_occupancy on the Matsubara mesh")


class DMFTSolver:
    """Mix continuous hybridizations, reporting the finite-bath projection residual separately.

    An ED bath fitter follows the fit_bath_parameters signature and can impose orbital symmetry.
    """

    def __init__(
        self,
        lattice: DMFTLatticeProblem,
        config: DMFTConfig,
        impurity_solver=None,
        *,
        bath_fitter=fit_bath_parameters,
    ):
        self.lattice = lattice
        self.config = config
        self.impurity_solver = EDImpuritySolver() if impurity_solver is None else impurity_solver
        self.bath_fitter = bath_fitter

    def solve(self) -> DMFTResult:
        lattice, cfg = self.lattice, self.config
        h = lattice.local_hamiltonian_ev
        m = len(h)
        eye = np.eye(m)
        target = cfg.target_occupancy
        if target is not None and not 0 < target < 2 * m:
            raise ValueError("Finite-temperature target_occupancy must lie strictly between 0 and 2M")
        is_ipt = isinstance(self.impurity_solver, IPTImpuritySolver)
        if is_ipt and (m != 1 or cfg.j_ev or (target is not None and target != 1)):
            raise ValueError("Native IPT supports the half-filled single band")
        grid = FrequencyGrid.matsubara_fermionic(cfg.beta_ev_inv, cfg.n_matsubara)
        levels = (
            (3 * cfg.u_ev - 5 * cfg.j_ev) / 2
            if m == 2 and len(set(lattice.basis.site_indices)) <= 1
            else cfg.u_ev / 2
        )

        def double_counting(total_density):
            if cfg.double_counting is None:
                return 0.0
            # Each equivalent Ni layer in the dimer contains one Hubbard orbital.
            sites = 2 if lattice.kind == "bilayer" else 1
            return cfg.double_counting.compute_potential_ev(total_density / sites, m // sites)

        dc = double_counting(target if target is not None else m)
        mu = cfg.mu_ev if cfg.mu_ev is not None else float(h.trace().real / m + levels - dc)
        sigma = np.broadcast_to(levels * eye, (cfg.n_matsubara, m, m))
        if target is not None:
            mu = _chemical_potential(lattice, grid, sigma, levels * eye, mu, dc, target)
        local = lattice.local_green(grid, sigma, mu, dc)
        _, delta = lattice._weiss(grid, local, sigma, mu, dc)
        bath = None
        history = []
        for iteration in range(cfg.max_iter):
            h_imp = h - dc * eye
            if is_ipt:
                bare = (grid.complex_frequencies + mu)[:, None, None] * eye - h_imp
                impurity = self.impurity_solver.solve(
                    grid,
                    _inverse(bare - delta),
                    cfg.u_ev,
                    basis=lattice.basis,
                    eps_minus_mu_ev=float(h_imp[0, 0].real - mu),
                )
            else:
                bath = self.bath_fitter(delta, grid.values_ev, cfg.n_bath, initial=bath)
                model = AndersonImpurityModel(
                    m, h_imp, cfg.u_ev, cfg.j_ev, mu, bath.energies_ev, bath.hybridizations_ev, lattice.basis
                )
                impurity = self.impurity_solver.solve(model, grid)
            gf = impurity.greens_function
            sigma = gf.self_energy_Sigma
            sigma_inf = gf.sigma_inf_ev
            local = lattice.local_green(grid, sigma, mu, dc)
            c1 = h + sigma_inf - (mu + dc) * eye
            occupancy = _matsubara_occupancies(grid, local, c1)
            dc_next = double_counting(target if target is not None else occupancy.sum())
            mu_next = (
                mu
                if target is None
                else _chemical_potential(lattice, grid, sigma, sigma_inf, mu, dc_next, target)
            )
            trial = (
                local
                if mu == mu_next and dc == dc_next
                else lattice.local_green(grid, sigma, mu_next, dc_next)
            )
            _, new_delta = lattice._weiss(grid, trial, sigma, mu_next, dc_next)
            residual = float(max(np.max(np.abs(new_delta - delta)), abs(mu_next - mu), abs(dc_next - dc)))
            history.append(residual)
            occupancy_error = None if target is None else float(abs(occupancy.sum() - target))
            converged = residual <= cfg.tol and (
                occupancy_error is None or occupancy_error <= min(cfg.tol, 1e-5)
            )
            if converged or iteration + 1 == cfg.max_iter:
                break
            delta = (1 - cfg.mixing) * delta + cfg.mixing * new_delta
            mu += cfg.mixing * (mu_next - mu)
            dc += cfg.mixing * (dc_next - dc)

        if is_ipt:
            sigma1 = (cfg.u_ev / 2) ** 2 * eye
        else:
            imp = gf.moments_G
            v = bath.hybridizations_ev
            sigma1 = imp.c2 - imp.c1 @ imp.c1 - v @ v.conj().T
        moments = HighFrequencyMoments(eye, c1, c1 @ c1 + lattice.dispersion_variance_ev2 + sigma1)
        lattice_gf = lattice._contract(grid, gf, mu, dc, moments)
        diagnostics = DMFTConvergenceDiagnostics(
            converged,
            tuple(history),
            None if bath is None else bath.residual_ev,
            occupancy_error,
            lattice_gf.check_causality(),
            lattice_gf.check_hermitian_symmetry(),
            lattice_gf.spectral_weight_sum_rule(),
            lattice_gf.check_high_frequency_tail(),
            cfg.provenance,
        )
        z_qp = 1 / (1 - sigma[0].diagonal().imag / grid.values_ev[0])
        return DMFTResult(
            lattice_gf,
            diagnostics,
            bath,
            occupancy,
            impurity.double_occupancies,
            z_qp,
            mu,
            dc,
            impurity,
            lattice,
        )
