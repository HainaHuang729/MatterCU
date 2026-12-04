"""Retarded interactions and the zero-temperature single-site Holstein–Hubbard spectrum."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh_tridiagonal

from mattercu.contracts.correlated import DynamicalInteractionSpec, FrequencyGrid, TwoParticleRIXSBoundary
from mattercu.contracts.records import ProvenanceRecord
from .dmft import DMFTResult


@dataclass(frozen=True)
class DynamicalScreeningResult:
    spec: DynamicalInteractionSpec
    u_static_ev: float
    u_bare_ev: float
    z_b: float | None
    causality: tuple[bool, float]
    real_grid: FrequencyGrid | None
    u_real_ev: np.ndarray | None
    matsubara_grid: FrequencyGrid | None
    u_matsubara_ev: np.ndarray | None


def eval_dynamical_screening(spec: DynamicalInteractionSpec, real_grid=None, matsubara_grid=None):
    """Evaluate measured axes or the analytic pole, with the exact zero-frequency limit.

    z_b is the single-mode Lang–Firsov overlap. A general cRPA table carries
    no unique single-mode coupling. With no grid, use the table or a pole-scale
    retarded window for an analytic interaction.
    """
    causal = spec.check_causality(atol=1e-12)
    if not causal[0]:
        raise ValueError(f"Noncausal retarded interaction: max Im U(omega>0) = {causal[1]:g} eV")
    if real_grid is None and matsubara_grid is None:
        if spec.kind == "tabulated_crpa":
            real_grid = spec.grid  # check_causality requires a real-frequency loss table.
        else:
            scale = spec.omega_plasmon_ev if spec.kind == "plasmon_pole" else 1.0
            real_grid = FrequencyGrid.real_axis(-2 * scale, 2 * scale, 401, 0.02 * scale)
    retarded = imaginary_axis = None
    if real_grid is not None:
        if real_grid.kind != "real":
            raise ValueError("real_grid must be retarded")
        retarded = spec.evaluate_real_axis(real_grid.values_ev, real_grid.broadening_eta_ev)
    if matsubara_grid is not None:
        if matsubara_grid.kind != "matsubara_bosonic":
            raise ValueError("Screening requires a bosonic Matsubara grid")
        imaginary_axis = spec.evaluate_matsubara(matsubara_grid.values_ev)
    z_b = 1.0 if spec.kind == "static" else None
    if spec.kind == "plasmon_pole":
        z_b = float(np.exp(-spec.coupling_g2_ev2 / spec.omega_plasmon_ev**2))
    return DynamicalScreeningResult(
        spec,
        float(spec.evaluate_matsubara(0.0).real),
        spec.u_bare_ev,
        z_b,
        causal,
        real_grid,
        retarded,
        matsubara_grid,
        imaginary_axis,
    )


@dataclass(frozen=True)
class HolsteinLehmannSpectrum:
    """Per-spin zero-T lines from an equal mixture of the ground spin sectors.

    ground_states maps (n_up,n_down) to a normalized boson wavefunction.
    excitation_index labels the final charge-sector oscillator eigenmode.
    """

    ground_energy_ev: float
    ground_states: dict[tuple[int, int], np.ndarray]
    ground_occupancy: float
    cutoff_probability: float
    pole_energies_ev: np.ndarray
    pole_weights: np.ndarray
    excitation_index: np.ndarray
    real_gf: np.ndarray
    spectral_function: np.ndarray

    @property
    def quasiparticle_weight(self):
        """Total coherent (zero-boson-excitation) line weight, on both sides of the gap."""
        return float(self.pole_weights[self.excitation_index == 0].sum())

    @property
    def satellite_energies_ev(self):
        return self.pole_energies_ev[self.excitation_index > 0]

    @property
    def satellite_weights(self):
        return self.pole_weights[self.excitation_index > 0]


@dataclass(frozen=True)
class HolsteinHubbardEDResult:
    grid: FrequencyGrid
    max_bosons: int
    mu_ev: float
    screening: DynamicalScreeningResult
    dynamic: HolsteinLehmannSpectrum
    static_screened: HolsteinLehmannSpectrum
    static_bare: HolsteinLehmannSpectrum


def _atomic_spectrum(grid, u, omega, coupling, level, cutoff):
    # Each (n_up,n_down) sector is a displaced oscillator; spin reversal makes
    # the two singly occupied blocks identical. The oscillator occupation is
    # truncated, while its complete set of final eigenvectors enters Lehmann.
    bosons = np.arange(cutoff + 1)
    energies, states = [], []
    for charge in range(3):
        diagonal = charge * level + (charge == 2) * u + bosons * omega
        if cutoff:
            e, v = eigh_tridiagonal(diagonal, charge * coupling * np.sqrt(bosons[1:]))
        else:
            e, v = diagonal, np.ones((1, 1))
        energies.append(e)
        states.append(v)
    ground = min(e[0] for e in energies)
    ground_states = {
        (up, down): states[up + down][:, 0]
        for up, down in ((0, 0), (1, 0), (0, 1), (1, 1))
        if abs(energies[up + down][0] - ground) <= 1e-12
    }
    degeneracy = len(ground_states)
    poles, weights, indices = [], [], []
    occupancy = sum(up + down for up, down in ground_states) / degeneracy
    cutoff_probability = sum(abs(v[-1]) ** 2 for v in ground_states.values()) / degeneracy
    for (up, down), state in ground_states.items():
        n = up + down
        sign = -1 if up else 1
        final = n + sign
        poles.extend(sign * (energies[final] - energies[n][0]))
        weights.extend(abs(states[final].T @ state) ** 2 / degeneracy)
        indices.extend(bosons)
    poles, weights, indices = np.array(poles), np.array(weights), np.array(indices)
    gf = (1 / (grid.complex_frequencies[:, None] - poles)) @ weights
    return HolsteinLehmannSpectrum(
        float(ground),
        ground_states,
        occupancy,
        cutoff_probability,
        poles,
        weights,
        indices,
        gf,
        -gf.imag / np.pi,
    )


def solve_holstein_hubbard_atom_ed(
    spec: DynamicalInteractionSpec, real_grid: FrequencyGrid, *, max_bosons=8, eps_d_ev=0.0, mu_ev=None
):
    """Exact truncated atom with U_bare n_up n_down + Omega b†b + lambda n(b+b†).

    mu defaults to the particle-hole center eps_d + U_bare/2 - 2 lambda²/Omega.
    Static reference atoms retain the same detuning from their particle-hole
    centers. This aligns filling and energy reference for the satellite comparison.
    """
    if (
        isinstance(max_bosons, bool)
        or not isinstance(max_bosons, (int, np.integer))
        or not 0 <= max_bosons <= 8
    ):
        raise ValueError("max_bosons must be an integer between 0 and 8")
    if spec.kind != "plasmon_pole" or real_grid.kind != "real":
        raise ValueError("The Holstein atom requires a plasmon pole and retarded grid")
    screening = eval_dynamical_screening(spec, real_grid)
    omega, g2 = spec.omega_plasmon_ev, spec.coupling_g2_ev2
    center = eps_d_ev + spec.u_bare_ev / 2 - 2 * g2 / omega
    mu = center if mu_ev is None else mu_ev
    if not np.all(np.isfinite([eps_d_ev, mu])):
        raise ValueError("The impurity level and chemical potential must be finite")
    detuning = mu - center
    dynamic = _atomic_spectrum(real_grid, spec.u_bare_ev, omega, np.sqrt(g2), eps_d_ev - mu, max_bosons)

    def static(u):
        return _atomic_spectrum(real_grid, u, omega, 0.0, -u / 2 - detuning, 0)

    return HolsteinHubbardEDResult(
        real_grid, max_bosons, mu, screening, dynamic, static(spec.u_static_ev), static(spec.u_bare_ev)
    )


def check_two_particle_rixs_boundary(
    provenance,
    response_kind="single_particle_A",
    *,
    has_core_hole_propagator=False,
    has_dipole_vertices=False,
):
    """Check whether a response can be used as a Kramers–Heisenberg intensity."""
    boundary = TwoParticleRIXSBoundary(
        provenance, response_kind, has_core_hole_propagator, has_dipole_vertices
    )
    boundary.assert_kramers_heisenberg()
    return boundary


@dataclass(frozen=True)
class DynamicalScreeningRIXSGapReport:
    """Finite-bath diagnostics and the missing intermediate-state physics for L-edge RIXS."""

    provenance: ProvenanceRecord
    bath_sites: int | None = None
    bath_fit_residual_ev: float | None = None
    max_intersite_hybridization_ev: float | None = None
    status: str = field(default="research_exploratory", init=False)
    missing_physics: str = field(
        default=(
            "Connecting U(omega), a finite bath, and nonlocal charge transfer to L-edge RIXS requires "
            "frequency-dependent core-hole intermediate-state vertices and coherent dipole amplitudes."
        ),
        init=False,
    )

    @classmethod
    def from_dmft(cls, result: DMFTResult):
        """Measure the fitted bath residual and intersite Delta on the measured frequency grid."""
        bath = result.bath_parameters
        gf = result.greens_function
        sites = np.asarray(gf.basis.site_indices)
        offsite = sites[:, None] != sites if len(sites) else np.empty((0, 0), bool)
        coupling = None
        if offsite.any() and gf.hybridization_Delta is not None:
            coupling = float(np.max(abs(gf.hybridization_Delta[:, offsite])))
        return cls(
            result.diagnostics.provenance,
            None if bath is None else len(bath.energies_ev),
            result.diagnostics.bath_fit_residual_ev,
            coupling,
        )
