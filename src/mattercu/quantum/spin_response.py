"""Finite periodic spin clusters and matrix-valued Lehmann, Krylov and Chebyshev measures."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.rixs_channels import SpectralBlock
from mattercu.hamiltonian.spin import RingExchange, SpinHamiltonian
from .magnetic_rixs import SpinOperator
from .schur_embedding import _bath


class _SpinCluster:
    def __init__(self, ham, shape):
        self.ham = ham
        self.shape = tuple(shape)
        if len(self.shape) != 3 or any(x < 1 or int(x) != x for x in self.shape):
            raise ValueError("shape must contain three positive cell counts")
        spins = np.tile(ham.spins_mag, np.prod(self.shape))
        dims = np.rint(2 * spins + 1).astype(int)
        if not np.allclose(2 * spins, dims - 1):
            raise ValueError("Quantum spin lengths must be integer or half-integer")
        self.dims = tuple(dims)
        self.dim = int(np.prod(dims, dtype=object))
        self.sites = []
        for i, (s, d) in enumerate(zip(spins, dims)):
            m = s - np.arange(1, d)
            plus = np.diag(np.sqrt((s - m) * (s + m + 1)), 1)
            local = ((plus + plus.T)/2, (plus - plus.T)/(2j), np.diag(s - np.arange(d)))
            left = sparse.eye(int(np.prod(dims[:i])), format="csr")
            right = sparse.eye(int(np.prod(dims[i + 1:])), format="csr")
            self.sites.append([sparse.kron(left, sparse.kron(op, right), format="csr") for op in local])

    def site(self, origin, sub, offset=(0, 0, 0)):
        if not 0 <= sub < self.ham.n_sub:
            raise ValueError("Invalid magnetic sublattice")
        cell = (np.asarray(origin) + offset) % self.shape
        return np.ravel_multi_index(cell, self.shape) * self.ham.n_sub + sub

    def empty(self):
        return sparse.csr_matrix((self.dim, self.dim), dtype=complex)

    def ring(self, origin, ring):
        sites = tuple(self.site(origin, sub, dr) for sub, dr in ring.sites)
        rows = RingExchange.permutation_indices(self.dims, sites)
        p = sparse.csr_matrix((np.ones(self.dim), (rows, np.arange(self.dim))), shape=(self.dim, self.dim))
        return p + p.T

    def hamiltonian(self):
        ham = self.ham
        ham.validate_ring_exchange()
        h = self.empty()
        for origin in np.ndindex(self.shape):
            for bond in ham.bonds:
                left = self.sites[self.site(origin, bond.sub_a)]
                right = self.sites[self.site(origin, bond.sub_b, bond.dR)]
                for a, b in zip(*np.nonzero(bond.matrix)):
                    h += bond.matrix[a, b] * (left[a] @ right[b])
            for sub in range(ham.n_sub):
                spin = self.sites[self.site(origin, sub)]
                for a, b in zip(*np.nonzero(ham.anisotropy[sub])):
                    h += ham.anisotropy[sub, a, b] * (spin[a] @ spin[b])
                for a in np.flatnonzero(ham.zeeman_mev[sub]):
                    h -= ham.zeeman_mev[sub, a] * spin[a]
            for ring in ham.ring_exchanges:
                h += ring.k_mev * self.ring(origin, ring)
        return h * 1e-3

    def operator(self, op, q):
        op.check_q(q)
        out = self.empty()
        if op.site is not None and np.shape(op.site) != (self.ham.n_sub, 3):
            raise ValueError("Expected Cartesian site coefficients [sublattice, xyz]")
        for origin in np.ndindex(self.shape):
            phase = np.exp(2j * np.pi * np.dot(q, origin)) / np.sqrt(len(self.sites))
            if op.site is not None:
                for sub, coeff in enumerate(op.site):
                    for a in np.flatnonzero(coeff):
                        out += phase * coeff[a] * self.sites[self.site(origin, sub)][a]
            for (a, b, dr), coeff in op.bonds.items():
                left, right = self.sites[self.site(origin, a)], self.sites[self.site(origin, b, dr)]
                for sa, sb in zip(left, right):
                    out += phase * coeff * (sa @ sb)
            for index, coeff in op.rings.items():
                out += phase * coeff * self.ring(origin, self.ham.ring_exchanges[index])
        return out


def _initial_states(h, temperature, backend):
    n = h.shape[0]
    if backend == "dense" or temperature > 0 or n <= 128:
        en, vec = np.linalg.eigh(h.toarray())
        return en, vec, en[-1]
    # A single-vector Krylov space can skip partners of an exactly degenerate
    # eigenvalue, even when its Ritz spectrum already includes excited states.
    # Lift each found ground vector above the spectral upper bound, and keep
    # solving the deflated lowest eigenproblem until a gap is actually found.
    real_h = h.real if not np.any(h.data.imag) else h
    rng = np.random.default_rng(13)
    def start():
        v = rng.normal(size=n)
        return v if real_h is not h or not np.iscomplexobj(h.data) else v + 1j*rng.normal(size=n)

    hi = eigsh(real_h, k=1, which="LA", v0=start(), tol=1e-14, return_eigenvectors=False)[0]
    ground = np.empty((n, 0), dtype=real_h.dtype)
    current = real_h
    while ground.shape[1] < n:
        values, vectors = eigsh(current, k=1, which="SA", v0=start(), tol=1e-14)
        energy = values[0]
        if ground.shape[1] == 0:
            e0 = energy
            tol = 256*np.finfo(float).eps*max(1., abs(hi), abs(e0))
            if hi - e0 <= tol:
                return np.full(n, e0), np.eye(n), hi
            penalty = 2 * (hi - e0)
        elif energy - e0 > tol:
            break
        v = vectors[:, :1]
        v -= ground @ (ground.conj().T @ v)
        ground = np.column_stack((ground, v / np.linalg.norm(v)))
        current = LinearOperator(h.shape, dtype=real_h.dtype,
                                 matvec=lambda x: real_h @ x + penalty * (ground @ (ground.conj().T @ x)))
    return np.full(ground.shape[1], e0), ground, hi


def _jackson_block(moments, center, radius):
    """Positive Jackson kernel sampled with equal Chebyshev-angle quadrature weights."""
    order = len(moments)
    j = np.arange(order)
    phi = np.pi / (order + 1)
    kernel = ((order - j + 1) * np.cos(j*phi) + np.sin(j*phi)/np.tan(phi)) / (order + 1)
    nbins = 2 * order
    theta = np.linspace(np.pi, 0., nbins + 1)
    cosine = np.cos(np.outer((theta[1:] + theta[:-1])/2, j))
    kernel[1:] *= 2
    gram = np.einsum("wj,j,jab->wab", cosine, kernel / nbins, moments)
    gram = (gram + gram.swapaxes(1, 2).conj()) * 0.5
    return center + radius * np.cos(theta), gram


def spin_lehmann(ham, operators: Mapping, q_rlu, *, shape=(1, 1, 1), temperature_k=0.,
                 backend="dense", inelastic_only=True, max_krylov_steps=96, kpm_order=128) -> SpectralBlock:
    """Finite-cluster S_ab in eV. Dense/sparse matrix inputs are already Fourier normalized.

    SpinHamiltonian parameters are in meV. A supplied Hamiltonian matrix is in eV.
    At finite T all initial eigenstates enter the thermal trace. For an inelastic
    response each source is projected off its entire equal-energy subspace.
    KPM reports unbroadened M0/M1 separately from its finite-resolution bins.
    """
    if backend not in ("dense", "lanczos", "kpm") or temperature_k < 0 or not np.isfinite(temperature_k):
        raise ValueError("Invalid spin backend or temperature")
    if kpm_order < 2 or max_krylov_steps < 1 or not operators:
        raise ValueError("Nonempty operators and positive expansion orders required")
    q = np.asarray(q_rlu, float)
    if q.shape != (3,) or not np.isfinite(q).all():
        raise ValueError("Expected one finite q triple")
    cluster = _SpinCluster(ham, shape) if isinstance(ham, SpinHamiltonian) else None
    if cluster:
        # An isolated motif can be probed at arbitrary momentum. Only a periodically
        # continued direction imposes a Born–von Karman boundary condition on q.
        translations = [b.dR for b in ham.bonds]
        for ring in ham.ring_exchanges:
            translations.extend(np.subtract(r, ring.sites[0][1]) for _, r in ring.sites)
        periodic = np.any(np.array(translations).reshape(-1, 3) != 0, axis=0)
        turns = (q * shape)[periodic]
        if not np.allclose(turns, np.rint(turns), rtol=0, atol=1e-9):
            raise ValueError("q is outside the finite periodic cluster momentum mesh")
    h = cluster.hamiltonian() if cluster else sparse.csr_matrix(ham)
    diff = h - h.conj().T
    if np.max(abs(diff.data), initial=0.) > 1e-12:
        raise ValueError("Spin Hamiltonian must be Hermitian")
    ops = []
    for op in operators.values():
        if isinstance(op, SpinOperator):
            if cluster is None:
                raise ValueError("A cell-periodic spin operator requires a SpinHamiltonian")
            op = cluster.operator(op, q)
        if np.shape(op) != h.shape:
            raise ValueError("Operator and Hamiltonian dimension mismatch")
        ops.append(op)
    en, vec, hi = _initial_states(h, temperature_k, backend)
    tol = 256 * np.finfo(float).eps * max(1., abs(hi), abs(en[0]))
    gap = en - en[0]
    population = ((gap <= tol).astype(float) if temperature_k == 0 else
                  np.exp(-gap / (KB_MEV_PER_K * 1e-3 * temperature_k)))
    population /= population.sum()
    nops = len(ops)
    m0 = np.zeros((nops, nops), complex)
    m1 = m0.copy()
    poles, weights = [], []
    moments = np.zeros((kpm_order, nops, nops), complex) if backend == "kpm" else None
    bandwidth = max(hi - en[0], tol)
    low = 0. if temperature_k == 0 else -bandwidth
    center, radius = (bandwidth + low)/2, (bandwidth - low)*0.505
    for i in np.flatnonzero(population):
        p = population[i]
        ei = en[i]
        source = np.column_stack([op @ vec[:, i] for op in ops])
        norms = np.linalg.norm(source, axis=0)
        if inelastic_only:
            equal = vec[:, abs(en - ei) <= tol]
            source -= equal @ (equal.conj().T @ source)
            source[:, np.linalg.norm(source, axis=0) <= 1e-13 * norms] = 0.
        if not np.any(source):
            continue
        commutator = h @ source - ei * source
        m0 += p * (source.conj().T @ source)
        m1 += p * (source.conj().T @ commutator)
        if backend == "kpm":
            prev = source
            curr = (commutator - center * source) / radius
            moments[0] += p * (source.conj().T @ prev)
            moments[1] += p * (source.conj().T @ curr)
            for j in range(2, kpm_order):
                prev, curr = curr, 2 * (h @ curr - (ei + center)*curr)/radius - prev
                moments[j] += p * (source.conj().T @ curr)
            continue
        if backend == "dense":
            losses, amps = en - ei, vec.conj().T @ source
        else:
            norm = np.linalg.norm(source, axis=0)
            seed = source[:, norm > 0] / norm[norm > 0]
            bath = _bath(h, seed, 0., max_krylov_steps, 1e-13)
            ev, rot = np.linalg.eigh(bath.T_mat)
            losses, amps = ev - ei, rot.conj().T @ (bath.Q_basis.conj().T @ source)
        keep = np.any(abs(amps) > 1e-13 * np.linalg.norm(source, axis=0), axis=1)
        if inelastic_only:
            keep &= abs(losses) > tol
        poles.extend(losses[keep])
        weights.extend(p * amps[keep, :, None].conj() * amps[keep, None, :])
    ids = tuple(operators)
    normalization = "per_absorber" if cluster else "as_supplied"
    meta = dict(backend=backend, temperature_k=temperature_k, q_rlu=q.tolist(), inelastic_only=inelastic_only,
                m0=m0, m1_ev=m1, ground_multiplicity=int(np.count_nonzero(gap <= tol)))
    if backend == "kpm":
        edges, gram = _jackson_block(moments, center, radius)
        meta.update(kernel="Jackson", kpm_order=kpm_order, resolution_ev=np.pi*radius/kpm_order)
        return SpectralBlock(ids, "spin", None, edges, gram, normalization, meta)
    return SpectralBlock.from_sticks(ids, "spin", poles, weights, normalization, meta)

