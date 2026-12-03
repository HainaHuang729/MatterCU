"""Microscopic hole-space inputs shared by dense ED and bitstring execution."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from mattercu.contracts.quantum_solver import FockExecutionConfig
from .cluster_multiplet import (
    ClusterParameters, _dd_transitions, _generate_combinations, _ground_state_character, _pd_transitions,
    slater_2p3d_4index_tensors, slater_3d_4index_tensor,
)
from .matrix_free_fock import (
    FockSectorBasis, MatrixFreeDipoleAction, MatrixFreeFockHamiltonian, MatrixFreeKrylovRIXSSolver,
    _solver_operation,
)

TwoBodyTerm = tuple[int, int, int, int, complex]


class _DenseOrder:
    """Lazy legacy permutation, with an optional caller-supplied order for custom sectors."""

    def __init__(self, sector):
        self.sector = sector
        self.name = "dense_order_" + sector

    def __get__(self, problem, owner=None):
        if problem is None:
            raise AttributeError(self.name)
        order = vars(problem).get(self.name)
        if order is None:
            basis = getattr(problem, self.sector + "_basis")
            if basis.explicit:
                order = np.arange(basis.dim)
            else:
                v = basis.n_orbitals - basis.core_orbitals
                vals = _generate_combinations(v, basis.n_particles)
                cores = _generate_combinations(basis.core_orbitals, basis.n_core_particles)
                masks = np.fromiter((val | (core << v) for val in vals for core in cores), np.uint64)
                found, order = basis.index_of(masks)
                order = order[found]
            vars(problem)[self.name] = order
        return order

    def __set__(self, problem, value):
        vars(problem)[self.name] = value


@dataclass(frozen=True)
class FockProblem:
    """Rows are sorted unsigned masks. Index a Fock vector by dense_order for legacy ED order."""

    parameters: ClusterParameters
    init_basis: FockSectorBasis
    inter_basis: FockSectorBasis
    dense_order_init: np.ndarray = _DenseOrder("init")
    dense_order_inter: np.ndarray = _DenseOrder("inter")
    h1_init: np.ndarray
    h1_inter: np.ndarray
    u2_terms_init: tuple[TwoBodyTerm, ...]
    u2_terms_inter: tuple[TwoBodyTerm, ...]
    dipole_1body: np.ndarray
    manifold_dim: int
    temperature_k: float
    basis_prep_s: float
    operator_prep_s: float

    @property
    def n_val_orbitals(self) -> int:
        return self.init_basis.n_orbitals - self.init_basis.core_orbitals


def _terms(transitions, first=0, second=0):
    # val * c†_a c†_b c_j c_i, including the antisymmetrization within each shell.
    return tuple((first+i, second+j, first+a, second+b, complex(value))
                 for (i, j), targets in transitions.items() for a, b, value in targets)


def build_fock_problem(model_type: str | ClusterParameters = "nio6_3d8_ct", *,
                       temperature_k: float = 300., manifold_dim: int | None = None,
                       **parameters) -> FockProblem:
    """Construct the sectors and orbital tensors before any Hilbert-space operator allocation."""
    start = perf_counter()
    if isinstance(model_type, ClusterParameters):
        if parameters:
            raise ValueError("Supply cluster parameters as an object or as keywords")
        p = model_type
    else:
        p = ClusterParameters(model_type=model_type, **parameters)
    bilayer = p.model_type == "bilayer_ni2o_ct"
    ligand = p.model_type.startswith("nio6")
    holes = 4 if bilayer else (1 if "3d9" in p.model_type else 2)
    n_val = 20 if ligand else 10
    init = FockSectorBasis(n_val + 6, holes, core_orbitals=6)
    inter = FockSectorBasis(n_val + 6, holes - 1, core_orbitals=6, n_core_particles=1)
    basis_time = perf_counter() - start

    h_d, h_p = p._build_1body_d_and_p()
    g_dd = slater_3d_4index_tensor(p.F0_dd_ev, p.F2_dd_ev, p.F4_dd_ev)
    direct, exchange = slater_2p3d_4index_tensors(p.F0_dp_ev, p.F2_dp_ev, p.G1_dp_ev, p.G3_dp_ev)
    t_dp = p._T_dp
    if p._has_u_d:
        u = p._u_d
        g_dd = np.einsum("ia,jb,ijkl,kc,ld->abcd", u.conj(), u.conj(), g_dd, u, u)
        direct = np.einsum("ia,ijkl,kc->ajcl", u.conj(), direct, u)
        exchange = np.einsum("ia,ijkl,ld->ajkd", u.conj(), exchange, u)
        t_dp = u.T @ t_dp  # absorption annihilates a d hole
    if p._has_local_rot:
        t_dp = np.einsum("ab,bmq->amq", p._local_rot, t_dp)

    hi = np.zeros((n_val + 6, n_val + 6), dtype=np.complex128)
    if bilayer:
        eg, core = [0, 3], [0, 1, 2]
        ez, ex = p.crystal_field_ev.diagonal()[eg].real
        oxygen = (ez + ex)/2 + p.F0_dd_ev + p.delta_apical_ev
        valence = np.diag([ez, ex, ez, ex, oxygen])
        valence[0, 4] = valence[4, 0] = p.t_perp_ev
        valence[2, 4] = valence[4, 2] = -p.t_perp_ev
        hi[:10, :10] = np.kron(valence, np.eye(2)) - p.zeeman_splitting_ev*np.kron(np.eye(5), p._S_half[2])
        g_dd = g_dd[np.ix_(eg, eg, eg, eg)]
        direct = direct[np.ix_(eg, core, eg, core)]
        exchange = exchange[np.ix_(eg, core, core, eg)]
        t_dp = t_dp[:, eg, :]
    else:
        hi[:10, :10] = h_d
    if ligand:
        offset = p.crystal_field_ev.trace().real/5 + p.delta_ct_ev + (holes - 1)*p.F0_dd_ev
        hi[10:20, 10:20] = np.kron(p._ligand_onsite_5x5 + offset*np.eye(5), np.eye(2))
        hi[:10, 10:20] = np.kron(p._v_pd_mat, np.eye(2))
        hi[10:20, :10] = hi[:10, 10:20].conj().T
    hn = hi.copy()
    hn[n_val:, n_val:] = h_p

    dd = ()
    if holes >= 2:
        pairs = _dd_transitions(g_dd)
        dd = _terms(pairs)
        if bilayer:
            dd += _terms(pairs, 4, 4)
    pd = _terms(_pd_transitions(direct, exchange), 0, n_val) if holes > 1 else ()
    dn = (dd if holes > 2 else ()) + pd
    dipoles = np.zeros((3, n_val + 6, n_val + 6), dtype=np.complex128)
    for axis, orbital in enumerate(t_dp):
        dipoles[axis, n_val:, :2*len(orbital)] = np.kron(orbital, np.eye(2)).T
    dimension = manifold_dim if manifold_dim is not None else {1: 2, 2: 3, 4: 9}[holes]
    if not 0 <= dimension <= init.dim:
        raise ValueError("Projector dimension is outside the initial Fock sector")
    return FockProblem(p, init, inter, None, None, hi, hn, dd, dn, dipoles,
                       dimension, temperature_k, basis_time, perf_counter() - start - basis_time)


class FockProblemSolver(MatrixFreeKrylovRIXSSolver):
    """Krylov spectra and collective vertices in the same dressed, energy-ordered manifold."""

    def __init__(self, problem: FockProblem, *, execution: FockExecutionConfig,
                 max_krylov_steps: int, max_memory_mb: float):
        start = perf_counter()
        self.problem = problem
        p = problem.parameters
        self.t_perp_ev = p.t_perp_ev
        hi = MatrixFreeFockHamiltonian(problem.init_basis, problem.h1_init, problem.u2_terms_init,
                                       max_memory_mb=max_memory_mb)
        hn = MatrixFreeFockHamiltonian(problem.inter_basis, problem.h1_inter, problem.u2_terms_inter,
                                       max_memory_mb=max_memory_mb)
        dip = MatrixFreeDipoleAction(problem.init_basis, problem.inter_basis, problem.dipole_1body)
        prep_time = perf_counter() - start + problem.operator_prep_s
        super().__init__(hi, hn, dip, p.edge_energy_ev, p.gamma_ev, execution=execution,
                         max_krylov_steps=max_krylov_steps, max_memory_mb=max_memory_mb,
                         n_init_states=max(16, problem.manifold_dim))
        self._profile.basis_prep_s = problem.basis_prep_s
        self._profile.operator_prep_s += prep_time
        self._profile.wall_time_s += prep_time + problem.basis_prep_s

    def spin_isometry(self, dimension):
        if not 0 <= dimension <= len(self.evals_init_ev):
            raise ValueError("Spin projector exceeds the retained initial manifold")
        return self.evecs_init[:, :dimension]

    @_solver_operation
    def projected_spin_basis(self, dimension):
        v = self.spin_isometry(dimension)
        p = self.problem
        n = 2 if p.parameters.model_type == "bilayer_ni2o_ct" else p.n_val_orbitals // 2
        basis = [np.eye(dimension)]
        for spin in p.parameters._S_half:
            h1 = np.zeros_like(p.h1_init)
            h1[:2*n, :2*n] = np.kron(np.eye(n), spin)
            operator = MatrixFreeFockHamiltonian(p.init_basis, h1, max_memory_mb=self.max_memory_mb)
            basis.append(v.conj().T @ operator.matmat(v))
        return np.array(basis)

    @_solver_operation
    def projected_kh(self, dimension, omega_in_ev, eps_in, eps_out):
        v = self.spin_isometry(dimension)
        result = np.zeros((dimension, dimension), complex)
        for j, psi in enumerate(v.T):
            rhs = self._apply_dipole(eps_in, psi)
            q, alpha, beta, norm = self._krylov("intermediate", rhs)
            if norm:
                shift = omega_in_ev - self._e_inter_shift + self.evals_init_ev[j] + 1j*self.gamma_ev
                phi = self._resolvent(rhs, q, alpha, beta, norm, shift)
                result[:, j] = v.conj().T @ self._apply_dipole(eps_out, phi, adjoint=True)
        return result

    @_solver_operation
    def l3_scalar_numerator(self, dimension):
        p = self.problem
        # In d9 the intermediate sector is a single 2p hole. Its SOC energies are
        # -zeta/2 (j=3/2) and +zeta (j=1/2), so P_L3 is a linear polynomial in h_p.
        zeta = p.parameters.zeta_2p_ev
        if "3d9" not in p.parameters.model_type or dimension != 2 or 1.5*zeta <= self.gamma_ev:
            return None
        v = self.spin_isometry(dimension)
        dip = np.array([[self._apply_dipole(axis, psi) for psi in v.T] for axis in np.eye(3)])
        hp = p.h1_inter[p.n_val_orbitals:, p.n_val_orbitals:]
        projector = (zeta*np.eye(6) - hp)/(1.5*zeta)
        return np.einsum("aim,mn,bin->ab", dip.conj(), projector, dip) / dimension

    def ground_state_character(self):
        return _ground_state_character(self.problem.parameters.model_type, self.problem.init_basis.bitstrings.tolist(),
                                       abs(self.evecs_init[:, 0])**2)

    def matches_local_block(self, block, isometry):
        """Compare an externally supplied legacy-order block by columns, including its energy origin."""
        p = self.problem
        if (block.dipoles.shape != (3, self.dim_inter, self.dim_init)
                or isometry.shape != (self.dim_init, 2)
                or np.shape(block.h_initial_ev) != (self.dim_init, self.dim_init)
                or np.shape(block.h_inter_ev) != (self.dim_inter, self.dim_inter)
                or abs(block.gamma_ev - self.gamma_ev) > 1e-10 or abs(block.edge_ev - self.edge_energy_ev) > 1e-10):
            return False
        v = self.spin_isometry(2)[p.dense_order_init]
        if not np.allclose(isometry, v @ (v.conj().T @ isometry), rtol=0, atol=1e-10):
            return False
        for op, order, shift, reference in (
            (self._h_init, p.dense_order_init, -self._e0_init_raw, block.h_initial_ev),
            (self._h_inter, p.dense_order_inter, self._e_inter_shift, block.h_inter_ev),
        ):
            unit = np.zeros(len(order), complex)
            for col, row in enumerate(order):
                unit[row] = 1
                if not np.allclose((op.matvec(unit) + shift*unit)[order], reference[:, col], rtol=0, atol=1e-10):
                    return False
                if op is self._h_init:
                    for axis, pol in enumerate(np.eye(3)):
                        dip = self._apply_dipole(pol, unit)[p.dense_order_inter]
                        if not np.allclose(dip, block.dipoles[axis, :, col], rtol=0, atol=1e-10):
                            return False
                unit[row] = 0
        return True
