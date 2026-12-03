"""Resident Krylov projections and streamed, analyser-resolved spectral measures."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from threading import RLock
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator

from mattercu.contracts.quantum_solver import SolverProfileReport, outgoing_weight, sample_rng
from mattercu.contracts.rixs_channels import bin_edges_from_centers, loss_profiles
from mattercu.quantum.fock_problem import FockProblemSolver
from mattercu.quantum.matrix_free_fock import _low_eigenpairs, _solver_operation
from .plan import admit_scan, ritz_dimension


@dataclass
class ScanBatchResult:
    """Bin masses and optional point samples have axes (incident, analyser, loss)."""
    resolved_masses: np.ndarray
    resolved_samples: np.ndarray | None
    xas: np.ndarray
    eigen_residual: float
    shifted_residual: float
    outgoing_aggregation: str
    xas_masses: np.ndarray | None = None

    def aggregate(self, *, sampled=False):
        array = self.resolved_samples if sampled else self.resolved_masses
        return array.sum(axis=1) * outgoing_weight(self.outgoing_aggregation, array.shape[1])


class ScanMethods:
    def compute_xas(self, ominc_ev, eps_in, temperature_k=300.):
        return self.compute_scan_batch([], [-np.inf, np.inf], eps_in, np.empty((0, 3)),
                                       temperature_k=temperature_k, xas_energies_ev=ominc_ev).xas

    def compute_rixs_2d(self, ominc_ev, eloss_ev, eps_in, eps_out, intrinsic_fwhm_ev=.03, temperature_k=300.,
                        exclude_gs_manifold_dim=0, energy_cutoff_ev=None, *, outgoing_aggregation="mean",
                        bin_integrals=False, exclude_pp_only=False):
        axis = np.atleast_1d(np.asarray(eloss_ev, float))
        if bin_integrals:
            edges = axis
        else:
            unique = np.unique(axis)
            edges = np.r_[-np.inf, bin_edges_from_centers(unique), np.inf] if len(unique) > 1 else [-np.inf, np.inf]
        batch = self.compute_scan_batch(ominc_ev, edges, eps_in, eps_out, intrinsic_fwhm_ev=intrinsic_fwhm_ev,
                                        temperature_k=temperature_k, exclude_gs_manifold_dim=exclude_gs_manifold_dim,
                                        energy_cutoff_ev=energy_cutoff_ev, outgoing_aggregation=outgoing_aggregation,
                                        exclude_pp_only=exclude_pp_only, sample_axis_ev=None if bin_integrals else axis)
        return batch.aggregate(sampled=not bin_integrals)


def _norm(x, axis):
    return (x.real*x.real + x.imag*x.imag).sum(axis) ** .5


def _broaden(axis, poles, strengths, fwhm, *, bins):
    """Limit the temporary profile matrix independently of the length of a detector scan."""
    out = np.empty(len(axis)-int(bins))
    for first in range(0, len(out), 256):
        stop = min(first+256, len(out))
        out[first:stop] = loss_profiles(axis[first:stop+int(bins)], poles, fwhm, bin_integrals=bins) @ strengths
    return out


class _ResidentSolver(ScanMethods, FockProblemSolver):
    def __init__(self, operator):
        start = perf_counter()
        self.operator = op = operator
        plan = op.plan
        self._plan = plan
        self._profile = op.profile
        self.problem = op.problem
        self.work = op.workspace()
        self.dim_init, self.dim_inter = plan.hilbert_dim_init, plan.hilbert_dim_inter
        self.max_krylov_steps = plan.krylov_steps
        self.max_memory_mb = plan.memory_limit_bytes/2**20
        p = self.problem.parameters
        self.edge_energy_ev, self.gamma_ev, self.t_perp_ev = p.edge_energy_ev, p.gamma_ev, p.t_perp_ev
        if not np.isfinite(self.gamma_ev) or self.gamma_ev <= 0:
            raise ValueError("The core-hole width must be finite and positive")
        self._workspace_lock = RLock()
        self._capped_sectors = set()
        self._omitted_population_bound = None
        self._dense_input = self._materialized_dense_hamiltonian = False
        self._last_krylov_steps = self._spectra = 0
        self._last_resolvent_residual = self._max_eigen_residual = 0.
        self.thermal_weight_tol = 1e-8
        # Host adapters serve legacy external block verification and CPU ARPACK only.
        self._h_init = self._linear_operator("initial", self.dim_init)
        self._h_inter = self._linear_operator("intermediate", self.dim_inter)
        with op.scope(), op.timed("eigensolve_s"):
            ei, self._states = self._eigenpairs("initial", plan.retained_states)
            en, _ = self._eigenpairs("intermediate", 1)
            self._e0_init_raw, self._e0_inter_raw = float(ei[0]), float(en[0])
            self.evals_init_ev = ei - ei[0]
            self._e_inter_shift = p.edge_energy_ev - en[0]
        self._profile.wall_time_s += perf_counter() - start

    @cached_property
    def evecs_init(self):
        return self.operator.host(self._states)

    def resource_plan(self):
        return self._plan

    def profile_report(self):
        p = self.operator.profile_report()
        return replace(p, spectra_per_s=self._spectra/p.wall_time_s if p.wall_time_s else None)

    def _linear_operator(self, sector, n):
        def action(x):
            with self.operator.scope():
                return self.operator.host(self._action(sector, self.operator.array(x, "complex128")))
        return LinearOperator((n, n), dtype=np.complex128, matvec=action, matmat=action)

    def _action(self, sector, x):
        out = self.operator.empty(tuple(x.shape), "complex128")
        self.operator.matmat_into(x, out, sector=sector)
        return out

    def _eigenpairs(self, sector, k):
        op = self.operator
        n = self.dim_init if sector == "initial" else self.dim_inter
        if op.gpu or op.execution.backend == "torch":
            values, states = self._block_ritz(sector, n, k)
        else:
            measured = SolverProfileReport()
            linear = self._h_init if sector == "initial" else self._h_inter
            values, states = _low_eigenpairs(linear, k, measured)
            for name in ("projected_eigensolves", "projected_eigensolve_s", "krylov_s", "krylov_steps",
                         "reorthogonalization_s"):
                setattr(self._profile, name, getattr(self._profile, name)+getattr(measured, name))
            values, states = op.array(values), op.array(states)
        residual = _norm(self._action(sector, states) - states*values, 0)
        self._max_eigen_residual = float(np.maximum(self._max_eigen_residual, op.host(residual).max()))
        return op.host(values), states

    def _block_ritz(self, sector, n, k):
        """Thick-restarted FP64 block Krylov, including repeated Ritz values."""
        op, xp = self.operator, self.operator.xp
        ncv = ritz_dimension(n, k)
        tolerance = min(5e-13, op.execution.eigen_tolerance*.25)
        block = n if n == ncv else min(k+3, ncv//2)
        rng = sample_rng(0, n, 1)
        seed = op.empty((n, block), "complex128")
        for j in range(block):
            seed[:, j] = op.array(rng.standard_normal(n) + 1j*rng.standard_normal(n))
        q, hq = op.empty((n, ncv), "complex128"), op.empty((n, ncv), "complex128")
        for cycle in range(128):
            q[:, :block] = xp.linalg.qr(seed)[0]
            begin, end = 0, block
            while True:
                op.matmat_into(q[:, begin:end], hq[:, begin:end], sector=sector)
                if end == ncv:
                    break
                count = min(end-begin, ncv-end)
                new = hq[:, end-count:end]
                basis = q[:, :end]
                with op.timed("reorthogonalization_s"):
                    for _ in range(2):
                        new = new - basis @ (basis.conj().T @ new)
                        new = xp.linalg.qr(new)[0]
                q[:, end:end+count] = new
                begin, end = end, end+count
            with op.timed("projected_eigensolve_s"):
                small = q.conj().T @ hq
                e, u = op.eigh((small + small.conj().T)*.5)
                self._profile.projected_eigensolves += 1
            seed = q @ u[:, :block]
            residual = hq @ u[:, :k] - seed[:, :k] * e[:k]
            # Only the restart convergence decision leaves the device, after a complete search space.
            if ncv == n or float(op.host(_norm(residual, 0).max())) <= tolerance:
                break
        return e[:k], seed[:, :k]

    def _lanczos(self, sector, rhs):
        op, xp, ws = self.operator, self.operator.xp, self.work
        dim, lanes = rhs.shape
        q = ws.q[sector][:lanes]
        steps = q.shape[1]
        alpha, beta = ws.alpha[sector][:lanes], ws.beta[sector][:lanes]
        scratch = ws.scratch[sector][:lanes]
        out = ws.rhs[sector][:, :lanes]
        norm = _norm(op.cast(rhs, "complex128"), 0)
        live = norm > 1e-15
        q[:, 0] = (rhs / xp.where(live, norm, ws.one)).T * live[:, None]
        tol = 1e-12 if op.vector_dtype == "complex128" else 2e-6
        with op.timed("krylov_s"):
            for j in range(steps):
                op.matmat_into(q[:, j].T, out, sector=sector)
                scratch[...] = out.T
                prev = op.cast(q[:, j], "complex128")
                alpha[:, j] = (prev.conj()*scratch).sum(-1).real
                scratch -= alpha[:, j:j+1]*prev
                if j:
                    scratch -= beta[:, j-1:j] * q[:, j-1]
                with op.timed("reorthogonalization_s"):
                    for _ in range(2):
                        # Bounded FP64 promotions also avoid a conjugated copy of full Q.
                        tile_size = j+1 if op.vector_dtype == "complex128" else 8
                        for lo in range(0, j+1, tile_size):
                            hi = min(lo+tile_size, j+1)
                            tile = op.cast(q[:, lo:hi], "complex128")
                            coef = ws.projection[sector][:lanes, lo:hi]
                            coef[...] = (tile @ scratch.conj()[:, :, None])[:, :, 0].conj()
                            scratch -= (coef[:, None, :] @ tile)[:, 0]
                if j+1 < steps:
                    b = _norm(scratch, 1)
                    live = live & (b > tol)
                    beta[:, j] = xp.where(live, b, ws.zero)
                    if not op.gpu and not bool(live.any()):
                        steps = j+1
                        break
                    q[:, j+1] = scratch / xp.where(live, b, ws.one)[:, None] * live[:, None]
        self._profile.krylov_steps += steps*lanes
        self._last_krylov_steps = max(self._last_krylov_steps, steps)
        if steps == self.max_krylov_steps < dim:
            self._capped_sectors.add(sector)
        with op.timed("projected_eigensolve_s"):
            small = op.empty((lanes, steps, steps), "float64")
            small[...] = 0.
            # Diagonal views require device-local indices on Torch as well as CuPy.
            idx = ws.indices[:steps]
            small[:, idx, idx] = alpha[:, :steps]
            small[:, idx[1:], idx[:-1]] = beta[:, :steps-1]
            small[:, idx[:-1], idx[1:]] = beta[:, :steps-1]
            eig, vec = op.eigh(small)
        self._profile.projected_eigensolves += lanes
        return q[:, :steps], eig, vec, norm

    def _shift(self, intermediate, source, energies):
        op = self.operator
        q, e, u, norm = intermediate
        with op.timed("shifted_solve_s"):
            y = u[0, 0, :, None] * norm[0] / (energies[None, :] - e[0, :, None])
            coeff = op.cast(u[0], "complex128") @ y
            phi = op.empty((self.dim_inter, len(energies)), "complex128")
            phi[...] = 0.
            for lo in range(0, q.shape[1], 8):
                phi += op.cast(q[0, lo:lo+8], "complex128").T @ coeff[lo:lo+8]
            # Replay H in FP64 from the original coefficients even for a mixed candidate.
            residual = _norm(phi*energies - self._action("intermediate", phi) - source, 0)
            residual /= op.xp.where(norm > 1e-15, norm, self.work.one)
        self._profile.shifted_solves += len(energies)
        return phi, residual

    def _dipole(self, x, pol, adjoint=False):
        dim = self.dim_init if adjoint else self.dim_inter
        out = self.operator.empty((dim, *x.shape[1:]), str(x.dtype).split(".")[-1])
        self.operator.dipole_into(x, out, pol, adjoint=adjoint)
        return out

    def _apply_dipole(self, pol, vector, *, adjoint=False):
        op = self.operator
        with op.scope():
            return op.host(self._dipole(op.array(vector, "complex128"), op.array(pol, "complex128"), adjoint))

    @_solver_operation
    def projected_kh(self, dimension, omega_in_ev, eps_in, eps_out):
        op = self.operator
        with op.scope():
            ein, eout = op.array(eps_in, "complex128"), op.array(eps_out, "complex128")
            v = self._states[:, :dimension]
            result = op.empty((dimension, dimension), "complex128")
            sources = self._dipole(v, ein)
            for j in range(dimension):
                source = sources[:, j:j+1]
                inter = self._lanczos("intermediate", source)
                shift = omega_in_ev - self._e_inter_shift + self.evals_init_ev[j] + 1j*self.gamma_ev
                phi, residual = self._shift(inter, source, op.array([shift]))
                result[:, j:j+1] = v.conj().T @ self._dipole(phi, eout, True)
                self._last_resolvent_residual = max(self._last_resolvent_residual, float(op.host(residual)[0]))
            return op.host(result)

    def _final_poles(self, phi, pols, exclude):
        op, width = self.operator, self.resource_plan().rhs_batch
        for first in range(0, len(pols), width):
            pol = pols[first:first+width]
            vectors = op.xp.broadcast_to(phi, (self.dim_inter, len(pol)))
            chi = self._dipole(op.cast(vectors, op.vector_dtype), pol, True)
            if exclude:
                v = self._states[:, :exclude]
                z = op.cast(chi, "complex128")
                chi = z - v @ (v.conj().T @ z)
            _, ef, uf, norm = self._lanczos("initial", chi)
            poles = op.host(ef) - self._e0_init_raw
            strength = op.host(norm[:, None]**2 * uf[:, 0, :]**2)
            for lane, (e, w) in enumerate(zip(poles, strength)):
                yield first+lane, e, w

    @_solver_operation
    def compute_scan_batch(self, ominc_ev, loss_edges_ev, eps_in, eps_out, *, intrinsic_fwhm_ev=.03,
                           temperature_k=300., exclude_gs_manifold_dim=0, exclude_pp_only=False,
                           energy_cutoff_ev=None, sample_axis_ev=None, xas_energies_ev=None,
                           outgoing_aggregation="sum"):
        om = np.atleast_1d(np.asarray(ominc_ev, float))
        edges = np.asarray(loss_edges_ev, float)
        outs = np.asarray(eps_out, complex)
        if outs.ndim == 1:
            outs = outs.reshape(-1, 3)
        if (outs.ndim not in (2, 3) or outs.shape[-1] != 3
                or (outs.ndim == 3 and len(outs) != len(om))):
            raise ValueError("Expected Cartesian analysers shared by the scan or specified per incident energy")
        analysers = outs.shape[-2]
        outgoing_weight(outgoing_aggregation, max(1, analysers))
        xas_axis = om if xas_energies_ev is None else np.atleast_1d(np.asarray(xas_energies_ev, float))
        samples_per_row = 0 if sample_axis_ev is None else len(sample_axis_ev)
        points = len(om)*analysers*(len(edges)-1+samples_per_row)
        profile_rows = min(256, max(len(edges), len(xas_axis)+2, samples_per_row))
        steps = min(self.max_krylov_steps, max(self.dim_init, self.dim_inter))
        self._plan = admit_scan(self._plan, 8*(points + 12*(len(xas_axis)+len(om)+1) + 4*profile_rows*steps))
        xas_centers = np.unique(xas_axis)
        xas_edges = (np.r_[-np.inf, bin_edges_from_centers(xas_centers), np.inf]
                     if len(xas_centers)>1 else np.array([-np.inf, np.inf]))
        xas_masses = np.zeros(len(xas_edges)-1)
        if not 0 <= exclude_gs_manifold_dim <= self._states.shape[1]:
            raise ValueError("Exclusion exceeds retained Ritz space")
        if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
            raise ValueError("Expected strictly increasing loss edges")
        energies, inverse = np.unique(np.r_[om, xas_axis], return_inverse=True)
        rows = [[] for _ in energies]
        for row, energy_index in enumerate(inverse[:len(om)]):
            rows[energy_index].append(row)
        masses = np.zeros((len(om), analysers, len(edges)-1))
        samples = None if sample_axis_ev is None else np.zeros((*masses.shape[:2], len(sample_axis_ev)))
        xas = np.zeros(len(xas_axis))
        worst = 0.
        weights = self._boltzmann_weights(temperature_k)
        active = np.flatnonzero(weights > self.thermal_weight_tol)
        op, width = self.operator, self.resource_plan().rhs_batch
        with op.scope():
            ein, eout = op.array(eps_in, "complex128"), op.array(outs)
            shifts = op.array(energies - self._e_inter_shift + 1j*self.gamma_ev)
            for first in range(0, len(active), width):
                states = active[first:first+width]
                sources = self._dipole(self._states[:, op.array(states)], ein)
                for lane, state in enumerate(states):
                    source = sources[:, lane:lane+1]
                    inter = self._lanczos("intermediate", source)
                    ei = self.evals_init_ev[state]
                    if len(xas_axis):
                        _, eig, u, norm = inter
                        poles = op.host(eig[0]) + self._e_inter_shift - ei
                        strength = weights[state]*op.host((u[0, 0]*norm[0])**2)
                        xas_masses += _broaden(xas_edges, poles, strength, 2*self.gamma_ev, bins=True)
                        for start in range(0, len(xas), 256):
                            part = slice(start, start+256)
                            offset = xas_axis[part, None]-poles
                            xas[part] += (self.gamma_ev/np.pi / (offset**2+self.gamma_ev**2)) @ strength
                    for lo in range(0, len(energies), width):
                        sl = slice(lo, lo+width)
                        phi, residual = self._shift(inter, source, shifts[sl]+ei)
                        worst = np.maximum(worst, op.host(residual).max())
                        for k in range(phi.shape[1]):
                            if not rows[lo+k]:
                                continue
                            exclude = exclude_gs_manifold_dim if not exclude_pp_only or state < exclude_gs_manifold_dim else 0
                            destinations = rows[lo+k]
                            groups = ((destinations, eout),) if outs.ndim == 2 else (
                                ([r], eout[r]) for r in destinations)
                            for dest, pols in groups:
                                for a, e, w in self._final_poles(phi[:, k:k+1], pols, exclude):
                                    if energy_cutoff_ev is not None:
                                        keep = e <= energy_cutoff_ev
                                        e, w = e[keep], w[keep]
                                    loss = e-ei
                                    if intrinsic_fwhm_ev == 0:
                                        # Put roundoff-sized negative elastic energies in the bin starting at zero.
                                        epsilon = 64*np.finfo(float).eps*max(1., abs(self._e0_init_raw), abs(ei))
                                        loss[abs(loss) <= epsilon] = 0.
                                    w = weights[state]*w
                                    masses[dest, a] += _broaden(edges, loss, w, intrinsic_fwhm_ev, bins=True)
                                    if samples is not None:
                                        samples[dest, a] += _broaden(sample_axis_ev, loss, w,
                                                                     intrinsic_fwhm_ev, bins=False)
            op.sample_memory()
        self._last_resolvent_residual = np.maximum(self._last_resolvent_residual, worst)
        self._spectra += len(energies)
        return ScanBatchResult(masses, samples, xas, self._max_eigen_residual,
                               float(worst), outgoing_aggregation, xas_masses)
