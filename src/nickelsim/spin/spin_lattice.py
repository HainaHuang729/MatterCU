"""Coupled Spin-Lattice Dynamics (Strang-split Implicit-Midpoint LLG + Velocity-Verlet)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from nickelsim.constants import HBAR_MEV_PS
from nickelsim.electronic.qe import _ATOMIC_MASSES
from nickelsim.hamiltonian.groundstate import neel_state, normalize_to_spin_lengths
from nickelsim.hamiltonian.spin import SpinHamiltonian
from nickelsim.spin.observables import spin_length_drift

# 1 meV = 9.648533212 amu * Angstrom^2 / ps^2
MEV_PER_AMU_ANG2_TO_INV_PS2: float = 9.648533212


@dataclass
class SpinLatticeResult:
    """Trajectory and energy decomposition from a coupled spin-lattice dynamics run."""

    times_ps: np.ndarray
    total_energies_mev: np.ndarray
    spin_energies_mev: np.ndarray
    kinetic_energies_mev: np.ndarray
    potential_energies_mev: np.ndarray
    magnetization: np.ndarray
    max_spin_length_drift: float
    max_displacement_ang: float
    spin_trajectory: np.ndarray | None
    disp_trajectory: np.ndarray | None
    final_spins: np.ndarray
    final_displacements: np.ndarray
    final_velocities: np.ndarray
    dt_samp_ps: float
    metadata: dict[str, Any] = field(default_factory=dict)


class SpinLatticeSimulator:
    """Symplectic Strang-split coupled spin-lattice dynamics simulator.

    Models exchange-striction magnetoelastic coupling:
        J_{ij}(r_{ij}) = J_{ij}^0 * (r_{ij}^0 / ||r_{ij}||)^n
    together with harmonic bond springs (k_spring) and on-site Einstein restoring springs
    (k_onsite), evolved under time-reversible Velocity-Verlet + Implicit Midpoint LLG.
    """

    def __init__(
        self,
        hamiltonian: SpinHamiltonian,
        supercell_size: tuple[int, int, int] = (4, 4, 1),
        dt_ps: float = 0.002,
        k_spring_mev_a2: float = 500.0,
        k_onsite_mev_a2: float = 200.0,
        magnetoelastic_exponent: float = 10.0,
        masses_amu: Sequence[float] | None = None,
        spin_damping: float = 0.0,
        lattice_damping: float = 0.0,
        initial_spins: np.ndarray | None = None,
        initial_displacements: np.ndarray | None = None,
        initial_velocities: np.ndarray | None = None,
        midpoint_tol: float = 1e-13,
        midpoint_max_iter: int = 24,
    ) -> None:
        self.hamiltonian = hamiltonian
        self.supercell_size = tuple(int(x) for x in supercell_size)
        self.dt_ps = float(dt_ps)
        self.k_spring = float(k_spring_mev_a2)
        self.k_onsite = float(k_onsite_mev_a2)
        self.exponent_n = float(magnetoelastic_exponent)
        self.spin_damping = float(spin_damping)
        self.lattice_damping = float(lattice_damping)
        self.midpoint_tol = float(midpoint_tol)
        self.midpoint_max_iter = int(midpoint_max_iter)

        n_sub = hamiltonian.n_sub
        if masses_amu is None:
            self.masses = np.array(
                [_ATOMIC_MASSES.get(s.species, 50.0) for s in hamiltonian.mag_sites],
                dtype=np.float64,
            )
        else:
            self.masses = np.asarray(masses_amu, dtype=np.float64)
            if self.masses.shape != (n_sub,):
                raise ValueError(f"Expected {n_sub} masses, got {self.masses.shape}")

        shape = (*self.supercell_size, n_sub, 3)
        if initial_spins is None:
            self.spins = neel_state(hamiltonian, supercell_size=self.supercell_size)
        else:
            self.spins = normalize_to_spin_lengths(
                np.asarray(initial_spins, dtype=np.float64), hamiltonian.spins_mag
            )
        self.disp = (
            np.zeros(shape, dtype=np.float64)
            if initial_displacements is None
            else np.asarray(initial_displacements, dtype=np.float64).copy()
        )
        self.vel = (
            np.zeros(shape, dtype=np.float64)
            if initial_velocities is None
            else np.asarray(initial_velocities, dtype=np.float64).copy()
        )
        self._s_mag = hamiltonian.spins_mag[None, None, None, :, None]

        # Precompute equilibrium directed bond geometry (sub_a, sub_b, dR, j0, r0_vec, r0_norm)
        lat = hamiltonian.material.lattice
        f_mag = hamiltonian.material.magnetic_frac_coords()
        self._bond_specs: list[tuple[int, int, tuple[int, int, int], np.ndarray, np.ndarray, float]] = []
        for b in hamiltonian.directed_bonds:
            dr = np.asarray(b.dR, dtype=np.float64)
            r0_vec = (dr + f_mag[b.sub_b] - f_mag[b.sub_a]) @ lat
            r0_norm = float(np.linalg.norm(r0_vec))
            if r0_norm > 1e-10:
                self._bond_specs.append((b.sub_a, b.sub_b, b.dR, b.matrix, r0_vec, r0_norm))

    def _bond_vectors(self, disp: np.ndarray) -> list[tuple[int, int, tuple[int, int, int], np.ndarray, float, np.ndarray, np.ndarray]]:
        out = []
        for a, b, dR, j0, r0_vec, r0 in self._bond_specs:
            u_a = disp[..., a, :]
            u_b = np.roll(disp, shift=(-dR[0], -dR[1], -dR[2]), axis=(0, 1, 2))[..., b, :]
            r_vec = r0_vec[None, None, None, :] + (u_b - u_a)
            r = np.linalg.norm(r_vec, axis=-1)
            scale = (r0 / r) ** self.exponent_n
            out.append((a, b, dR, j0, r0, r_vec, r, scale))
        return out

    def total_energy(
        self,
        spins: np.ndarray,
        disp: np.ndarray,
        vel: np.ndarray,
    ) -> tuple[float, float, float, float]:
        """Return `(e_spin, e_kin, e_pot, e_tot)` in meV."""
        e_spin = 0.0
        e_pot = 0.5 * self.k_onsite * float(np.sum(disp ** 2))
        for a, b, dR, j0, r0, _r_vec, r, scale in self._bond_vectors(disp):
            s_a = spins[..., a, :]
            s_b = np.roll(spins, shift=(-dR[0], -dR[1], -dR[2]), axis=(0, 1, 2))[..., b, :]
            s_j_s = np.einsum("xyzi,ij,xyzj->xyz", s_a, j0, s_b)
            e_spin += 0.5 * float(np.sum(scale * s_j_s))
            e_pot += 0.25 * self.k_spring * float(np.sum((r - r0) ** 2))

        if np.any(self.hamiltonian.anisotropy):
            e_spin += float(
                np.sum(np.einsum("xyzai,aij,xyzaj->xyza", spins, self.hamiltonian.anisotropy, spins))
            )
        if np.any(self.hamiltonian.zeeman_mev):
            e_spin -= float(np.sum(spins * self.hamiltonian.zeeman_mev[None, None, None, :, :]))

        m_bc = self.masses[None, None, None, :, None]
        e_kin = 0.5 * float(np.sum(m_bc * (vel ** 2))) / MEV_PER_AMU_ANG2_TO_INV_PS2
        return e_spin, e_kin, e_pot, (e_spin + e_kin + e_pot)

    def effective_field(self, spins: np.ndarray, disp: np.ndarray) -> np.ndarray:
        """Instantaneous spin effective field B_eff [meV] at displacements `disp`."""
        field = np.zeros_like(spins)
        for a, b, dR, j0, _r0, _r_vec, _r, scale in self._bond_vectors(disp):
            s_b = np.roll(spins, shift=(-dR[0], -dR[1], -dR[2]), axis=(0, 1, 2))[..., b, :]
            field[..., a, :] -= scale[..., None] * (s_b @ j0.T)
        if np.any(self.hamiltonian.anisotropy):
            field -= 2.0 * np.einsum("aij,xyzaj->xyzai", self.hamiltonian.anisotropy, spins)
        if np.any(self.hamiltonian.zeeman_mev):
            field += self.hamiltonian.zeeman_mev[None, None, None, :, :]
        return field

    def lattice_forces(self, spins: np.ndarray, disp: np.ndarray) -> np.ndarray:
        """Exact analytical lattice forces -dE_tot/du in [meV / Angstrom]."""
        forces = -self.k_onsite * disp
        for a, b, dR, j0, r0, r_vec, r, scale in self._bond_vectors(disp):
            s_a = spins[..., a, :]
            s_b = np.roll(spins, shift=(-dR[0], -dR[1], -dR[2]), axis=(0, 1, 2))[..., b, :]
            e_ij = 0.5 * scale * np.einsum("xyzi,ij,xyzj->xyz", s_a, j0, s_b)
            # Scalar coefficient multiplying r_vec for force acting on j (and -f_ij on i)
            coeff = (self.exponent_n * e_ij) / (r ** 2) - 0.5 * self.k_spring * (r - r0) / r
            f_ij = coeff[..., None] * r_vec
            forces[..., a, :] -= f_ij
            forces[..., b, :] += np.roll(f_ij, shift=(dR[0], dR[1], dR[2]), axis=(0, 1, 2))
        return forces

    def _llg_rhs(self, spins: np.ndarray, disp: np.ndarray) -> np.ndarray:
        b = self.effective_field(spins, disp)
        sxb = np.cross(spins, b)
        alpha = self.spin_damping
        pref = -1.0 / (HBAR_MEV_PS * (1.0 + alpha * alpha))
        if alpha == 0.0:
            return pref * sxb
        return pref * (sxb + (alpha / self._s_mag) * np.cross(spins, sxb))

    def _step_spins_midpoint(self, disp: np.ndarray) -> None:
        dt = self.dt_ps
        s_n = self.spins
        s_next = s_n.copy()
        for _ in range(self.midpoint_max_iter):
            s_mid = 0.5 * (s_n + s_next)
            s_cand = s_n + dt * self._llg_rhs(s_mid, disp)
            if np.max(np.abs(s_cand - s_next)) < self.midpoint_tol:
                s_next = s_cand
                break
            s_next = s_cand
        self.spins = s_next

    def step(self) -> None:
        """Advance one coupled Strang-split step of width `dt_ps`."""
        dt = self.dt_ps
        m_bc = self.masses[None, None, None, :, None]
        accel_fac = MEV_PER_AMU_ANG2_TO_INV_PS2 / m_bc

        # 1. Half-kick lattice velocity + half-drift position
        f0 = self.lattice_forces(self.spins, self.disp)
        self.vel += 0.5 * dt * (f0 * accel_fac - self.lattice_damping * self.vel)
        self.disp += 0.5 * dt * self.vel

        # 2. Full Implicit Midpoint LLG spin update at midpoint displacement
        self._step_spins_midpoint(self.disp)

        # 3. Half-drift position + half-kick lattice velocity
        self.disp += 0.5 * dt * self.vel
        f1 = self.lattice_forces(self.spins, self.disp)
        if self.lattice_damping > 0.0:
            self.vel = (self.vel + 0.5 * dt * f1 * accel_fac) / (1.0 + 0.5 * dt * self.lattice_damping)
        else:
            self.vel += 0.5 * dt * f1 * accel_fac

    def run(
        self,
        n_steps: int,
        sample_interval: int = 5,
        store_trajectory: bool = True,
    ) -> SpinLatticeResult:
        """Integrate coupled spin-lattice trajectories for `n_steps`."""
        n_s = int(n_steps)
        s_int = max(1, int(sample_interval))
        times, e_tot, e_sp, e_kin, e_pot, mags = [], [], [], [], [], []
        sp_traj, disp_traj = [], []
        max_drift = spin_length_drift(self.spins, self.hamiltonian.spins_mag)
        max_disp = float(np.max(np.abs(self.disp)))

        def _record(step_i: int) -> None:
            nonlocal max_drift, max_disp
            es, ek, ep, et = self.total_energy(self.spins, self.disp, self.vel)
            times.append(step_i * self.dt_ps)
            e_sp.append(es)
            e_kin.append(ek)
            e_pot.append(ep)
            e_tot.append(et)
            mags.append(np.mean(self.spins, axis=(0, 1, 2, 3)))
            max_drift = max(max_drift, spin_length_drift(self.spins, self.hamiltonian.spins_mag))
            max_disp = max(max_disp, float(np.max(np.abs(self.disp))))
            if store_trajectory:
                sp_traj.append(self.spins.copy())
                disp_traj.append(self.disp.copy())

        _record(0)
        for step_i in range(1, n_s + 1):
            self.step()
            if step_i % s_int == 0 or step_i == n_s:
                _record(step_i)

        return SpinLatticeResult(
            times_ps=np.asarray(times, dtype=np.float64),
            total_energies_mev=np.asarray(e_tot, dtype=np.float64),
            spin_energies_mev=np.asarray(e_sp, dtype=np.float64),
            kinetic_energies_mev=np.asarray(e_kin, dtype=np.float64),
            potential_energies_mev=np.asarray(e_pot, dtype=np.float64),
            magnetization=np.vstack(mags),
            max_spin_length_drift=max_drift,
            max_displacement_ang=max_disp,
            spin_trajectory=np.stack(sp_traj, axis=0) if store_trajectory else None,
            disp_trajectory=np.stack(disp_traj, axis=0) if store_trajectory else None,
            final_spins=self.spins.copy(),
            final_displacements=self.disp.copy(),
            final_velocities=self.vel.copy(),
            dt_samp_ps=self.dt_ps * s_int,
            metadata={
                "data_category": self.hamiltonian.metadata.get("data_category", "synthetic"),
                "solver": "strang_split_spin_lattice",
                "dt_ps": self.dt_ps,
                "magnetoelastic_exponent": self.exponent_n,
            },
        )
