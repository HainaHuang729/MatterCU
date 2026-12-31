"""Multimode displaced-harmonic-oscillator Kramers–Heisenberg scattering."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import eval_genlaguerre, gammaln

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.rixs_channels import MissingMicroscopicParameterError, PhononCouplingData, ScanCondition, SpectralBlock


@dataclass(frozen=True)
class VibronicVertices:
    """Bare dipole numerators per absorber, vertical edges and core HWHM in eV.

    Numerators may be pre-analysed scalars or crystal Cartesian tensors [site,out,in].
    """
    numerator: np.ndarray
    edge_ev: np.ndarray | float
    gamma_ev: np.ndarray | float
    positions_rlu: np.ndarray

    def analysed(self, scan, count):
        d = np.asarray(self.numerator, complex)
        if d.shape == (count, 3, 3):
            ein, eout = scan.polarizations()
            d = np.einsum("a,lab,b->l", eout.conj(), d, ein)
        d = np.broadcast_to(d, (count,))
        pos = np.asarray(self.positions_rlu, float)
        gamma = np.broadcast_to(self.gamma_ev, (count,))
        if pos.shape != (count, 3) or np.any(gamma <= 0):
            raise ValueError("Expected one absorber position and a positive core HWHM per site")
        z = scan.ein_ev - np.broadcast_to(self.edge_ev, (count,)) + 1j*gamma
        if not all(np.isfinite(v).all() for v in (pos, d, z)):
            raise ValueError("Nonfinite vibronic vertex")
        return d * np.exp(2j * np.pi * (pos @ scan.q_rlu)), z


def displacement_overlap(alpha: complex, nrows: int, ncols: int):
    """Exact <f|D(alpha)|m> in infinite Fock space, restricted to the indicated rectangle."""
    if alpha == 0:
        return np.eye(nrows, ncols, dtype=complex)
    f, m = np.indices((nrows, ncols))
    lo, hi = np.minimum(f, m), np.maximum(f, m)
    delta = hi - lo
    r = abs(alpha)
    prefactor = np.exp((gammaln(lo+1) - gammaln(hi+1) - r*r)/2 + delta*np.log(r))
    phase = np.where(f >= m, alpha/r, -np.conj(alpha)/r)
    return prefactor * phase**delta * eval_genlaguerre(lo, delta, r*r)


def _occupations(nmodes, maximum):
    if nmodes == 0:
        yield ()
    else:
        for n in range(maximum + 1):
            for tail in _occupations(nmodes - 1, maximum - n):
                yield (n, *tail)


def _overlaps(displacements, occupations, intermediate):
    result = np.ones((len(occupations), len(intermediate)), complex)
    for s, alpha in enumerate(displacements):
        row, col = occupations[:, s], intermediate[:, s]
        mat = displacement_overlap(alpha, 1 + row.max(), 1 + col.max())
        result *= mat[np.ix_(row, col)]
    return result


def holstein_rixs(modes: PhononCouplingData, vertices: VibronicVertices, scan: ScanCondition,
                  *, max_final_quanta: int, max_intermediate_quanta: int,
                  thermal_tail_tol: float = 1e-10) -> SpectralBlock:
    """Intrinsic KH sticks with total final/intermediate occupation cutoffs.

    The thermal trace uses the infinite-oscillator partition function and an
    independent bound on its omitted probability. Uncoupled spectators trace out.
    Reciprocity compares gain at E_in-loss with loss at E_in, interchanging the
    photon polarizations and momenta. Both amplitudes include the initial energy.
    """
    if not isinstance(modes, PhononCouplingData):
        raise MissingMicroscopicParameterError("Holstein RIXS requires explicit core-excitation g_ev")
    if (any(int(n) != n or n < 0 for n in (max_final_quanta, max_intermediate_quanta))
            or not 0 < thermal_tail_tol < 1):
        raise ValueError("Invalid occupation cutoff or thermal tail tolerance")
    max_final_quanta, max_intermediate_quanta = int(max_final_quanta), int(max_intermediate_quanta)
    en = modes.energies_ev
    acoustic = np.asarray(modes.provenance.get("acoustic_zero_mask", np.zeros_like(en, bool)), bool)
    if acoustic.shape != en.shape:
        raise ValueError("Invalid acoustic zero mask")
    gamma = np.all(abs(modes.q_rlu - modes.q_rlu.round()) < 1e-9, axis=1)
    zero = abs(en) <= max(1e-12, 3e-8 * np.max(abs(en)))
    if np.any(acoustic & ~(zero & gamma[:, None])) or np.any(modes.g_ev[:, acoustic] != 0):
        raise ValueError("An acoustic zero cannot have finite core-hole coupling")
    if np.any(en[~acoustic] <= 0):
        raise ValueError("Unstable or unverified zero-frequency oscillator in the KH mode space")
    q_mesh = np.round(modes.q_rlu % 1, 10) % 1
    if len(np.unique(q_mesh, axis=0)) != len(q_mesh):
        raise ValueError("Duplicated q entries would double count oscillator states")
    active = ~acoustic & np.any(modes.g_ev != 0, axis=0)
    g = modes.g_ev[:, active]
    omega = en[active]
    k = np.broadcast_to(modes.q_rlu[:, None, :], (*en.shape, 3))[active]
    n_abs, n_modes = g.shape
    d, z = vertices.analysed(scan, n_abs)
    n_cells = modes.provenance.get("n_cells", 1)
    if not np.isfinite(n_cells) or n_cells < 1 or int(n_cells) != n_cells:
        raise ValueError("Expected a positive Born–von Karman cell count")
    d = d * np.sqrt(n_cells / n_abs)
    ep = np.sum(abs(g)**2 / omega, axis=1)

    final = np.array(list(_occupations(n_modes, max_final_quanta)), int)
    intermediate = np.array(list(_occupations(n_modes, max_intermediate_quanta)), int)
    if scan.temperature_k > 0 and n_modes:
        x = omega / (scan.temperature_k * KB_MEV_PER_K * 1e-3)
        limits = np.maximum(0, np.ceil(-np.log(thermal_tail_tol/n_modes)/x).astype(int) - 1)
        initial = np.array(list(product(*(range(n+1) for n in limits))), int)
        prob = np.prod(-np.expm1(-x)) * np.exp(-(initial @ x))
    else:
        initial = np.zeros((1, n_modes), int)
        prob = np.ones(1)
    ei, ef, em = initial @ omega, final @ omega, intermediate @ omega
    pi, pf = initial @ k, final @ k
    loss, weight = [], []
    f_overlaps, i_overlaps = [], []
    for alpha in -g / omega:
        f_overlaps.append(_overlaps(alpha, final, intermediate))
        i_overlaps.append(_overlaps(alpha, initial, intermediate))
    for i, population in enumerate(prob):
        residual = pf - pi[i] - scan.q_rlu
        keep = np.all(abs(residual - np.rint(residual)) < 1e-9, axis=1)
        if not keep.any():
            continue
        amplitude = np.zeros(keep.sum(), complex)
        for idx in range(n_abs):
            propagator = i_overlaps[idx][i].conj() / (z[idx] + ei[i] - em + ep[idx])
            amplitude += d[idx] * (f_overlaps[idx][keep] @ propagator)
        loss.extend(ef[keep] - ei[i])
        weight.extend(population * abs(amplitude)**2)
    meta = dict(model="multimode_displaced_oscillator_KH", balance="reverse_photon",
                mode_basis_id=modes.mode_basis_id, thermal_omitted_probability=max(0., 1. - prob.sum()),
                max_final_quanta=max_final_quanta, max_intermediate_quanta=max_intermediate_quanta,
                polaron_shift_ev=ep.tolist(), q_rlu=scan.q_rlu.tolist(), temperature_k=scan.temperature_k)
    return SpectralBlock.from_sticks(("holstein",), "vibronic", loss, weight, "per_absorber", meta)

