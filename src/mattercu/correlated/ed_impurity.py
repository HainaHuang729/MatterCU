"""Finite-temperature Anderson impurity ED and paramagnetic, half-filled single-band IPT."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.special import expit

from mattercu.contracts.correlated import (
    FrequencyGrid,
    GreensFunctionContract,
    HighFrequencyMoments,
    OrbitalBasisConvention,
)
from . import _sectors
from ._bath import BathParameters, fit_bath_parameters

__all__ = [
    "AndersonImpurityModel",
    "BathParameters",
    "EDImpuritySolver",
    "IPTImpuritySolver",
    "ImpurityResult",
    "fit_bath_parameters",
]


def _inverse(a):
    if a.shape[-1] == 1:
        return 1 / a
    return np.linalg.inv(a)


@dataclass(frozen=True)
class AndersonImpurityModel:
    """Spin-degenerate Anderson star, with grand-canonical bath pole energies.

    eps_d_ev is the physical impurity level (scalar, orbital vector, or Hermitian
    matrix). mu_ev is subtracted from this level. bath_energies_ev are already
    relative to mu. V[a,k] is the impurity-to-bath Hamiltonian matrix element.
    Rectangular energy and hopping tables (M,K) describe K private baths per
    orbital. A shared bath uses a flat energy vector and an (M,Nb) hopping matrix.
    Orbitals sharing a site have Kanamori interactions. Distinct sites have onsite U.
    """

    n_imp: int = 1
    eps_d_ev: np.ndarray | float = 0.0
    u_ev: float = 0.0
    j_ev: float = 0.0
    mu_ev: float = 0.0
    bath_energies_ev: np.ndarray = field(default_factory=lambda: np.empty(0))
    bath_hybridizations_ev: np.ndarray = field(default_factory=lambda: np.empty(0))
    basis: OrbitalBasisConvention | None = None

    def __post_init__(self):
        m = self.n_imp
        if (
            not isinstance(m, (int, np.integer))
            or isinstance(m, bool)
            or m not in (1, 2)
            or not np.all(np.isfinite([self.u_ev, self.j_ev, self.mu_ev]))
        ):
            raise ValueError("Native ED requires one or two orbitals and finite Hamiltonian parameters")
        basis = self.basis or OrbitalBasisConvention(tuple(f"d{i}" for i in range(m)))
        if len(basis.orbital_labels) != m or basis.spin_convention != "spin_degenerate":
            raise ValueError("The Anderson model requires a matching spin-degenerate basis")
        object.__setattr__(self, "basis", basis)
        if self.j_ev and not self.single_site_kanamori:
            raise ValueError("Hund exchange requires two orbitals on the same site")
        h = np.asarray(self.eps_d_ev, dtype=complex)
        if h.ndim == 0:
            h = h * np.eye(m)
        if h.ndim == 1:
            h = np.diag(h)
        if h.shape != (m, m) or not np.allclose(h, h.conj().T, atol=1e-13, rtol=0):
            raise ValueError("eps_d_ev must define a Hermitian impurity Hamiltonian")
        e = np.asarray(self.bath_energies_ev)
        if np.iscomplexobj(e):
            raise ValueError("Bath energies must be real")
        v = np.asarray(self.bath_hybridizations_ev, dtype=complex)
        if e.ndim == 2 and e.shape == v.shape and e.shape[0] == m:
            k = e.shape[1]
            v = (np.eye(m)[:, :, None] * v[None, :, :]).reshape(m, m * k)
            e = e.ravel()
        if v.ndim == 1 and (m == 1 or v.size == 0):
            v = v.reshape(m, -1) if v.size else np.empty((m, 0))
        if e.ndim != 1 or v.shape != (m, e.size):
            raise ValueError("Use flat bath energies and V[a,k], or matching orbital-diagonal (M,K) tables")
        for name, value in (("eps_d_ev", h), ("bath_energies_ev", e), ("bath_hybridizations_ev", v)):
            arr = np.array(value, copy=True)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must be finite")
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

    @property
    def single_site_kanamori(self):
        return self.n_imp == 2 and len(set(self.basis.site_indices)) <= 1

    @property
    def one_body_matrix(self):
        h = self.eps_d_ev - self.mu_ev * np.eye(self.n_imp)
        v = self.bath_hybridizations_ev
        full = np.block([[h, v], [v.conj().T, np.diag(self.bath_energies_ev)]])
        return full.real if not np.any(full.imag) else full

    def sector_hamiltonian(self, n_up, n_down):
        n = self.n_imp + self.bath_energies_ev.size
        if not (0 <= n_up <= n and 0 <= n_down <= n):
            raise ValueError("Particle count outside the sector basis")
        return _sectors.hamiltonian(self, n_up, n_down)

    def hybridization(self, grid):
        z = grid.complex_frequencies
        v = self.bath_hybridizations_ev
        return np.einsum("ak,nk,bk->nab", v, 1 / (z[:, None] - self.bath_energies_ev), v.conj())

    def weiss_inverse(self, grid):
        z = grid.complex_frequencies
        return (z + self.mu_ev)[:, None, None] * np.eye(self.n_imp) - self.eps_d_ev - self.hybridization(grid)


@dataclass
class _SparseTransition:
    """Project the full adjacent sector, including thermally unoccupied final states."""

    hamiltonian: sparse.csr_matrix
    initial_energy: float
    direction: int
    vectors: np.ndarray

    def apply(self, v):
        return self.direction * (self.hamiltonian @ v - self.initial_energy * v)

    def evaluate(self, z):
        from mattercu.quantum.schur_embedding import _bath

        v = self.vectors
        m = v.shape[1]
        result = np.zeros((2, len(z), m, m), complex)
        if not np.any(v):
            return result
        eye = sparse.eye(len(v), format="csc")
        h = self.direction * (self.hamiltonian - self.initial_energy * eye)
        av = h @ v
        # Reuse the Hermitian block Lanczos chain for all shifts. For the
        # Galerkin projection, the matrix error is r(z*)† (z-H)^-1 r(z).
        # Its norm is bounded by ||r(z*)|| ||r(z)|| / |Im z|.
        bath = _bath(h, v, 0.0, max_steps=40, tol=1e-14)
        poles, rotation = np.linalg.eigh(bath.T_mat)
        p = bath.Q_basis @ rotation
        coordinates = p.conj().T @ v
        missing = v - p @ coordinates
        defect = h @ p - p * poles
        residues = coordinates.conj()[:, :, None] * coordinates[:, None, :]
        for start in range(0, len(z), 64):
            points = z[start : start + 64]
            inv = 1 / (points[:, None] - poles)
            result[0, start : start + len(points)] = np.einsum("nf,fab->nab", inv, residues)
            result[1, start : start + len(points)] = np.einsum("nf,fab->nab", inv * poles, residues)
            norms = []
            for resolvent in (inv, inv.conj()):
                residual = missing + (defect @ (resolvent[:, :, None] * coordinates))
                norms.append(np.linalg.norm(residual, axis=(1, 2)))
            bound = norms[0] * norms[1] / np.abs(points.imag)
            tolerance = 1e-13 * np.linalg.norm(v) ** 2 / np.maximum(1.0, abs(points))
            for j in np.flatnonzero(bound > tolerance):
                state = spsolve(points[j] * eye - h, v).reshape(v.shape)
                result[:, start + j] = v.conj().T @ state, av.conj().T @ state
        return result.swapaxes(-1, -2) if self.direction == -1 else result


@dataclass
class _LehmannSpectrum:
    poles: np.ndarray
    residues: np.ndarray
    sparse_terms: list[_SparseTransition]

    def evaluate(self, z):
        """Return G and zG-I. Pole-weighting the second sum avoids cancellation."""
        g = np.zeros((2, len(z), *self.residues.shape[1:]), complex)
        for start in range(0, len(self.poles), 512):
            block = slice(start, start + 512)
            poles, residues = self.poles[block], self.residues[block]
            for i in range(0, len(z), 1024):
                points = slice(i, i + 1024)
                denom = 1 / (z[points, None] - poles)
                g[0, points] += np.einsum("nf,fab->nab", denom, residues)
                g[1, points] += np.einsum("nf,fab->nab", denom, residues * poles[:, None, None])
        for term in self.sparse_terms:
            g += term.evaluate(z)
        return g

    def moments(self):
        moments = [np.einsum("f,fab->ab", self.poles**k, self.residues) for k in range(3)]
        for term in self.sparse_terms:
            v = term.vectors
            for k in range(3):
                block = term.vectors.conj().T @ v
                moments[k] += block.T if term.direction == -1 else block
                v = term.apply(v)
        return HighFrequencyMoments(*moments)


def _ed_contract(model, grid, spectrum, moments):
    if grid.kind == "matsubara_bosonic":
        raise ValueError("An electron Green function requires fermionic frequencies")
    delta = model.hybridization(grid)
    h = model.eps_d_ev - model.mu_ev * np.eye(model.n_imp)
    g0_inv = grid.complex_frequencies[:, None, None] * np.eye(model.n_imp) - h - delta
    g0 = _inverse(g0_inv)
    g, zg_minus_identity = spectrum.evaluate(grid.complex_frequencies)
    # Dyson written as (zG - I) G^-1 - h - Delta also resolves the Hartree
    # term at frequencies where subtracting two inverse propagators loses it.
    if model.u_ev == model.j_ev == 0:
        # The quadratic Hamiltonian has identically zero irreducible self-energy,
        # including at zeros of G in the limit of vanishing broadening.
        sigma = np.zeros_like(g)
    else:
        sigma = zg_minus_identity @ _inverse(g) - h - delta
    return GreensFunctionContract(grid, model.basis, g, g0, delta, sigma, moments.c1 - h, moments)


@dataclass
class ImpurityResult:
    greens_function: GreensFunctionContract
    occupation_matrix: np.ndarray  # <c†_b c_a> for one spin
    double_occupancies: np.ndarray
    beta_ev_inv: float
    model: AndersonImpurityModel | None = None
    _spectrum: _LehmannSpectrum | None = field(default=None, repr=False)

    @property
    def occupancies(self):
        return 2 * self.occupation_matrix.diagonal().real

    def on_grid(self, grid: FrequencyGrid) -> GreensFunctionContract:
        """Evaluate the same thermal ED state at new complex frequencies."""
        if self.model is None:
            raise ValueError("IPT requires explicit analytical continuation for real-axis evaluation")
        if grid.beta_ev_inv is not None and not np.isclose(
            self.beta_ev_inv, grid.beta_ev_inv, atol=0, rtol=1e-12
        ):
            raise ValueError("The new grid must use the temperature of the thermal trace")
        return _ed_contract(self.model, grid, self._spectrum, self.greens_function.moments_G)


class EDImpuritySolver:
    """Grand-canonical thermal trace. The default cutoff retains weights down to 1e-15."""

    def __init__(self, boltzmann_cutoff=1e-15):
        if not 0 < boltzmann_cutoff <= 1e-12:
            raise ValueError("boltzmann_cutoff must lie in (0, 1e-12]")
        self.boltzmann_cutoff = boltzmann_cutoff

    def solve(self, model: AndersonImpurityModel, grid: FrequencyGrid, beta_ev_inv=None) -> ImpurityResult:
        beta = grid.beta_ev_inv if beta_ev_inv is None else beta_ev_inv
        if beta is None or not np.isfinite(beta) or beta <= 0:
            raise ValueError("A finite positive beta_ev_inv is required for the thermal trace")
        if grid.beta_ev_inv is not None and not np.isclose(beta, grid.beta_ev_inv, rtol=1e-12):
            raise ValueError("Impurity temperature disagrees with the frequency grid")
        if grid.kind == "matsubara_bosonic":
            raise ValueError("An electron Green function requires fermionic frequencies")
        m = model.n_imp
        if model.u_ev == model.j_ev == 0:
            energies, vectors = np.linalg.eigh(model.one_body_matrix)
            v = vectors[:m]
            density = (v * expit(-beta * energies)) @ v.conj().T
            double = density.diagonal().real ** 2
            # The quadratic thermal Lehmann sum reduces to one pole per
            # one-particle eigenstate, with the same residues at every T.
            spectrum = _LehmannSpectrum(energies, v.T[:, :, None] * v.T.conj()[:, None, :], [])
        else:
            spectrum, density, double = self._thermal_spectrum(model, beta)
        gf = _ed_contract(model, grid, spectrum, spectrum.moments())
        return ImpurityResult(gf, density, double, beta, model, spectrum)

    def _thermal_spectrum(self, model, beta):
        m = model.n_imp
        n = m + model.bath_energies_ev.size
        sectors = {}
        window = -np.log(self.boltzmann_cutoff) / beta
        for up in range(n + 1):
            for down in range(up + 1):
                sector = _sectors.diagonalize(model.sector_hamiltonian(up, down), window)
                sectors[up, down] = sector
                if up != down:
                    # Spin reversal is an exact symmetry. Transpose the two bitmask axes.
                    nu = len(_sectors._spin_states(n, up))
                    perm = np.arange(len(sector.vectors)).reshape(nu, -1).T.ravel()
                    h = sector.sparse_h
                    sectors[down, up] = _sectors.Sector(
                        sector.energies, sector.vectors[perm], None if h is None else h[perm][:, perm]
                    )

        ground = min(s.energies[0] for s in sectors.values())
        traces = {}
        partition = 0.0
        for key, s in sectors.items():
            keep = s.energies <= ground + window
            p = np.exp(-beta * (s.energies[keep] - ground))
            traces[key] = (s.energies[keep], s.vectors[:, keep], p)
            partition += p.sum()
        poles, residues, sparse_terms = [], [], []
        density = np.zeros((m, m), complex)
        double = np.zeros(m)
        for (up, down), (energies, vectors, weights) in traces.items():
            if not len(weights):
                continue
            weights = weights / partition
            vectors = vectors * np.sqrt(weights)
            _, _, occ_up, occ_down = _sectors.sector_basis(n, up, down)
            double += (np.abs(vectors) ** 2).sum(axis=1) @ (occ_up[:, :m] * occ_down[:, :m])
            for direction in (-1, 1):
                if not 0 <= up + direction <= n:
                    continue
                target = sectors[up + direction, down]
                acted = np.zeros((target.vectors.shape[0], len(weights), m), dtype=vectors.dtype)
                for a in range(m):
                    rows, cols, signs = _sectors.electron_transition(n, up, down, a, direction)
                    acted[rows, :, a] = signs[:, None] * vectors[cols]
                if direction == -1:
                    density += np.einsum("tna,tnb->ab", acted, acted.conj())
                if target.sparse_h is not None:
                    for energy, v in zip(energies, acted.transpose(1, 0, 2)):
                        sparse_terms.append(_SparseTransition(target.sparse_h, energy, direction, v))
                    continue
                amplitude = target.vectors.conj().T @ acted.reshape(len(acted), -1)
                amplitude = amplitude.reshape(-1, m)
                if direction == 1:
                    amplitude = amplitude.conj()
                pole = direction * (target.energies[:, None] - energies)
                residue = amplitude[:, :, None] * amplitude[:, None, :].conj()
                poles.append(pole.ravel())
                residues.append(residue)
        spectrum = _LehmannSpectrum(
            np.concatenate(poles) if poles else np.empty(0),
            np.concatenate(residues) if residues else np.empty((0, m, m), complex),
            sparse_terms,
        )
        return spectrum, density, double


def _matsubara_occupancies(grid, g, c1):
    """Spin-summed density with an analytic pole matching the 1/z and 1/z² tails."""
    beta = grid.beta_ev_inv
    levels = c1.diagonal().real
    remainder = g.diagonal(axis1=1, axis2=2) - 1 / (grid.complex_frequencies[:, None] - levels)
    return 2 * expit(-beta * levels) + (4 / beta) * remainder.real.sum(axis=0)


class IPTImpuritySolver:
    """Second-order IPT for the particle-hole symmetric paramagnetic Hubbard band.

    The physical Dyson convention retains the Hartree U/2 in Sigma. Subtracting
    it from the Weiss inverse gives the symmetric propagator used in the diagram.
    On 0 < tau < beta, -G(-tau) = G(beta-tau) by antiperiodicity.
    """

    def solve(self, grid: FrequencyGrid, bath_G0, u_ev: float, *, basis=None, eps_minus_mu_ev=None):
        if grid.kind != "matsubara_fermionic":
            raise ValueError("IPT requires a positive fermionic Matsubara grid")
        w, beta = grid.values_ev, grid.beta_ev_inv
        n = len(w)
        if not np.allclose(w, (2 * np.arange(n) + 1) * np.pi / beta, rtol=1e-13, atol=0):
            raise ValueError("IPT requires consecutive positive fermionic frequencies")
        g0 = np.asarray(bath_G0, dtype=complex)
        if g0.shape not in ((n,), (n, 1, 1)):
            raise ValueError("IPT supports a single spatial orbital")
        g0 = g0.reshape(n)
        z = 1j * w
        hartree = u_ev / 2
        shifted = 1 / (1 / g0 - hartree)
        if np.max(np.abs(shifted.real)) > 1e-8:
            raise ValueError("Native IPT requires a particle-hole symmetric Weiss field")
        # Midpoint Fourier grid avoids ambiguous endpoint values. Pad the
        # tail-subtracted spectrum so products in time are well resolved.
        size = 8 * n
        index = np.arange(-n, n)
        signed = np.r_[shifted[::-1].conj(), shifted] - 1 / (1j * (2 * index + 1) * np.pi / beta)
        coeff = np.zeros(size, complex)
        coeff[index % size] = signed * np.exp(-1j * np.pi * index / size)
        phase = np.exp(-1j * np.pi * (np.arange(size) + 0.5) / size)
        g_tau = (np.fft.fft(coeff) * phase / beta).real - 0.5
        sigma_tau = u_ev**2 * g_tau**2 * g_tau[::-1]
        sigma1 = u_ev**2 / 4
        dynamic = (
            beta
            * np.fft.ifft((sigma_tau + sigma1 / 2) / phase)[:n]
            * np.exp(1j * np.pi * np.arange(n) / size)
            + sigma1 / z
        )
        sigma = hartree + dynamic
        g = 1 / (1 / g0 - sigma)
        eps_mu = -hartree if eps_minus_mu_ev is None else eps_minus_mu_ev
        c1 = np.array([[eps_mu + hartree]])
        delta = z - eps_mu - 1 / g0
        basis = basis or OrbitalBasisConvention(("d0",))
        gf = GreensFunctionContract(
            grid,
            basis,
            g[:, None, None],
            g0[:, None, None],
            delta[:, None, None],
            sigma[:, None, None],
            np.array([[hartree]]),
            HighFrequencyMoments(np.eye(1), c1),
        )
        # Galitskii-Migdal: U <n_up n_down> = Tr_spin(Sigma G)/(2 beta).
        density = _matsubara_occupancies(grid, gf.local_G, c1) / 2
        if u_ev == 0:
            double = density**2
        else:
            atomic = sigma1 / (z**2 - sigma1)
            atomic_sum = -hartree / 2 * np.tanh(beta * hartree / 2)
            double = (
                hartree * density + (2 / beta) * np.sum((dynamic * g - atomic).real) + atomic_sum
            ) / u_ev
        return ImpurityResult(gf, np.diag(density), double, beta)
