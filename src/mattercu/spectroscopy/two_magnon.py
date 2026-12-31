"""Collinear Holstein–Primakoff bond response and the number-conserving 1/S pair ladder."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.linalg import block_diag

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.rixs_channels import SpectralBlock
from mattercu.quantum.magnetic_rixs import SpinOperator
from .lswt import LSWTSolver, UnstableMagneticStateError

_ORIGIN = (0, 0, 0)


def _adj(leg):
    site, cell, dagger = leg
    return site, cell, not dagger


def _bond_hp(solver, left, right):
    """Quadratic and normal-ordered quartic monomials of one scalar spin bond."""
    a, b = left[0], right[0]
    sa, sb = solver.spin_lengths[[a, b]]
    longitudinal = solver.v[a] @ solver.v[b]
    na = ((*left, True), (*left, False))
    nb = ((*right, True), (*right, False))
    quadratic = {na: -longitudinal * sb, nb: -longitudinal * sa}
    quartic = {(*na, *nb): longitudinal}
    for create_a in (True, False):
        for create_b in (True, False):
            ua = solver.u[a] if create_a else solver.u[a].conj()
            ub = solver.u[b] if create_b else solver.u[b].conj()
            t = np.sqrt(sa*sb) * (ua @ ub) / 2
            if t != 0:
                la, lb = (*left, create_a), (*right, create_b)
                quadratic[la, lb] = t
                # Only the degree-four symbol enters the connected two-particle kernel.
                quartic[(*na, la, lb)] = -t / (4*sa)
                quartic[(la, *nb, lb)] = -t / (4*sb)
    return quadratic, quartic


def _add(target, terms, coefficient):
    for key, value in terms.items():
        target[key] += coefficient * value


def _source_forms(solver, operators, q):
    forms = []
    ham = solver.hamiltonian
    for op in operators.values():
        if not isinstance(op, SpinOperator) or op.site is not None:
            raise ValueError("Pair response takes cell-periodic scalar bond or ring operators")
        op.check_q(q)
        terms = defaultdict(complex)
        for (a, b, dr), weight in op.bonds.items():
            quad, _ = _bond_hp(solver, (a, _ORIGIN), (b, dr))
            _add(terms, quad, weight)
        for idx, weight in op.rings.items():
            ring = ham.ring_exchanges[idx]
            for sign, left, right in ring.bond_products():
                for bond, spectator in ((left, right), (right, left)):
                    c, d = spectator
                    classical = solver.gs_spins[c[0]] @ solver.gs_spins[d[0]]
                    _add(terms, _bond_hp(solver, *bond)[0], weight * (1 + 4 * sign * classical))
        forms.append(terms)
    return forms


def _quartic_terms(solver):
    """H4 in eV from the same bilinears and oriented permutation Hamiltonian as H2."""
    ham = solver.hamiltonian
    if np.any(ham.anisotropy):
        raise ValueError("The pair ladder supports isotropic exchange and collinear Zeeman fields")
    terms = defaultdict(complex)
    for bond in ham.harmonic_bonds(solver.gs_spins):
        j = np.trace(bond.matrix) / 3
        if not np.allclose(bond.matrix, j*np.eye(3), atol=1e-12):
            raise ValueError("The quartic pair kernel currently requires scalar exchange")
        _, quartic = _bond_hp(solver, (bond.sub_a, _ORIGIN), (bond.sub_b, bond.dR))
        _add(terms, quartic, 1e-3*j)
    # In each product of disjoint spin bonds, B0*B4 is already in harmonic_bonds.
    for ring in ham.ring_exchanges:
        for sign, left, right in ring.bond_products():
            ql, _ = _bond_hp(solver, *left)
            qr, _ = _bond_hp(solver, *right)
            for pair, x in ql.items():
                for other, y in qr.items():
                    terms[pair + other] += 4e-3 * ring.k_mev * sign * x*y
    return terms


class _PairBasis:
    """Two external Colpa legs on a full ordered mesh; translation phases use cell offsets."""
    def __init__(self, first, second):
        self.first, self.second = first, second
        self.cache = {}

    def leg(self, leg, which):
        key = leg, which
        if key not in self.cache:
            sites, dr, dagger = leg
            modes = self.second if which else self.first
            col = modes.U if dagger else modes.V
            phase = np.exp(-2j * np.pi * (modes.q_rlu @ dr))
            self.cache[key] = phase[:, None] * col[:, sites].conj()
        return self.cache[key]

    def feature(self, pair, difference=False):
        a, b = pair
        left_a, left_b = self.leg(a, 0), self.leg(b, 0)
        if difference:
            right_a, right_b = self.leg(_adj(a), 1).conj(), self.leg(_adj(b), 1).conj()
        else:
            right_a, right_b = self.leg(a, 1), self.leg(b, 1)
        return left_a[:, :, None]*right_b[:, None, :] + left_b[:, :, None]*right_a[:, None, :]

    def amplitudes(self, forms, difference=False):
        shape = (len(self.first.q_rlu), self.first.U.shape[-1], self.second.U.shape[-1])
        result = np.zeros((*shape, len(forms)), complex)
        for j, form in enumerate(forms):
            scale = 0.
            for legs, coeff in form.items():
                if coeff != 0:
                    term = coeff * self.feature(legs, difference)
                    result[..., j] += term
                    scale += np.linalg.norm(term)
            if np.linalg.norm(result[..., j]) < 5e-13 * scale:
                result[..., j] = 0.
        return result.reshape(-1, len(forms))


def _canonical_pair(pair, q):
    # Remove a common cell translation and identify the two boson permutations.
    candidates = []
    for a, b in (pair, pair[::-1]):
        ar, br = a[1], b[1]
        key = ((a[0], _ORIGIN, a[2]), (b[0], tuple(np.subtract(br, ar)), b[2]))
        candidates.append((key, ar))
    key, origin = min(candidates)
    return key, np.exp(-2j*np.pi*np.dot(q, origin))


def _kernel_factors(basis, quartic, q, metric):
    """Factor K4 as F diag(sign) F† by collecting the six choices of outgoing legs.

    The 1/(2*N_cell) converts normalized unordered pair states to a full
    ordered sum. Repeated legs retain their Wick multiplicity.
    """
    coefficients = defaultdict(complex)
    for legs, value in quartic.items():
        if value == 0:
            continue
        for outgoing in combinations(range(4), 2):
            left = tuple(legs[j] for j in outgoing)
            right = tuple(_adj(legs[j]) for j in range(4) if j not in outgoing)
            a, pa = _canonical_pair(left, q)
            b, pb = _canonical_pair(right, q)
            coefficients[a, b] += value * pa * pb.conj()
    keys = sorted({key for pair in coefficients for key in pair})
    index = {key: i for i, key in enumerate(keys)}
    c = np.zeros((len(keys), len(keys)), complex)
    for (a, b), value in coefficients.items():
        c[index[a], index[b]] = value
    if not np.allclose(c, c.conj().T, atol=1e-12):
        raise ValueError("Non-Hermitian quartic pair kernel")
    eig, rot = np.linalg.eigh(c)
    keep = abs(eig) > 1e-13 * np.max(abs(eig), initial=0.)
    features = np.empty((metric.size, len(keys)), complex)
    for i, key in enumerate(keys):
        features[:, i] = basis.feature(key).ravel()
    factors = (features @ rot[:, keep]) * np.sqrt(abs(eig[keep]))
    factors *= np.sqrt(metric.ravel() / (2 * len(basis.first.q_rlu)))[:, None]
    return factors, np.sign(eig[keep])


def _ladder_poles(energy, source, factors, signs, steps):
    """Block Lanczos quadrature of (z - diag(E) - F sign F†)^-1.

    Retain the block tridiagonal only, so mesh memory is linear in the number
    of pair states. The first block spans every external operator.
    """
    def action(x):
        return energy[:, None]*x + factors @ (signs[:, None] * (factors.conj().T @ x))

    normalized = source / np.where(np.linalg.norm(source, axis=0) > 0, np.linalg.norm(source, axis=0), 1.)
    current, singular, _ = np.linalg.svd(normalized, full_matrices=False)
    current = current[:, singular > 1e-12]
    reduced_source = current.conj().T @ source
    previous = None
    diagonals, lower = [], []
    dimension = 0
    for _ in range(steps):
        w = action(current)
        diagonal = current.conj().T @ w
        diagonals.append((diagonal + diagonal.conj().T)/2)
        dimension += len(diagonal)
        if dimension >= len(energy) or len(diagonals) == steps:
            break
        w -= current @ diagonals[-1]
        if previous is not None:
            w -= previous @ lower[-1].conj().T
            w -= previous @ (previous.conj().T @ w)
        w -= current @ (current.conj().T @ w)
        following, s, vh = np.linalg.svd(w, full_matrices=False)
        keep = s > 1e-12 * max(np.max(abs(energy)), np.linalg.norm(diagonal), 1e-15)
        if not keep.any():
            break
        lower.append(s[keep, None] * vh[keep])
        previous, current = current, following[:, keep]
    t = block_diag(*diagonals)
    offset = 0
    for sub in lower:
        nr, nc = sub.shape
        at = offset + nc
        t[at:at+nr, offset:at] = sub
        t[offset:at, at:at+nr] = sub.conj().T
        offset = at
    poles, v = np.linalg.eigh(t)
    return poles, v[:len(reduced_source)].conj().T @ reduced_source


def _bose(energy, kt):
    if kt == 0:
        return np.zeros_like(energy)
    if np.any(energy <= 0):
        raise UnstableMagneticStateError("Thermal pair ladder has a nonpositive mode")
    x = np.exp(-energy/kt)
    return x / (-np.expm1(-energy/kt))


def pair_response(ham, operators, q_rlu, loss_edges_ev, *, mesh=(32, 32), temperature_k=0.,
                  interaction=True, ladder_steps=128, ground_state_sublattices=None) -> SpectralBlock:
    """Binned bond correlator in magnetic-cell RLU, including both pair and difference scattering.

    The ladder resums the connected, number-conserving four-boson vertex in
    the two-magnon sector. Single-particle lines are harmonic. Thermal pair
    propagation uses 1+n1+n2 and the equilibrium fluctuation-dissipation factor.
    """
    q = np.asarray(q_rlu, float)
    edges = np.asarray(loss_edges_ev, float)
    if (q.shape != (3,) or not np.isfinite(q).all() or edges.ndim != 1 or len(edges) < 2
            or np.any(np.diff(edges) <= 0) or not np.isfinite(edges).all() or not operators
            or len(mesh) not in (2, 3) or any(n < 1 or n != int(n) for n in mesh)
            or not np.isfinite(temperature_k) or temperature_k < 0 or ladder_steps < 1):
        raise ValueError("Invalid pair mesh, q, loss bins, operators, expansion order or temperature")
    solver = LSWTSolver(ham, ground_state_sublattices)
    if not np.allclose(abs(solver.v @ solver.v[0]), 1.):
        raise ValueError("The two-magnon expansion requires collinear order")
    forms = _source_forms(solver, operators, q)
    quartic = _quartic_terms(solver) if interaction else None
    nops, kt = len(forms), temperature_k * KB_MEV_PER_K * 1e-3
    gram = np.zeros((len(edges)-1, nops, nops), complex)
    outside = np.zeros((nops, nops), complex)
    first_moment = np.zeros_like(outside)

    def accumulate(energies, amplitudes, weights):
        energies, weights = energies.ravel(), weights.ravel()
        sticks = amplitudes[:, :, None].conj() * amplitudes[:, None, :] * weights[:, None, None]
        bins = np.searchsorted(edges, energies, side="right") - 1
        bins[energies == edges[-1]] = len(gram) - 1
        inside = (bins >= 0) & (bins < len(gram))
        np.add.at(gram, bins[inside], sticks[inside])
        outside[:] += sticks[~inside].sum(axis=0)
        first_moment[:] += np.einsum("w,wab->ab", energies, sticks)

    grid = np.indices(mesh).reshape(len(mesh), -1).T
    def points(transfer, shift):
        k = np.broadcast_to(transfer/2, (len(grid), 3)).copy()
        k[:, :len(mesh)] += (grid + shift)/mesh
        return k

    for gain in (False, True) if kt else (False,):
        transfer = -q if gain else q
        k = points(transfer, 0.5)
        first = solver.bogoliubov_modes(k)
        second = solver.bogoliubov_modes(transfer - k)
        if min(first.energies_ev.min(), second.energies_ev.min()) <= 0:
            # Inversion-related twists avoid sampling the singular Goldstone eigenvector.
            k = np.concatenate([points(transfer, shift) for shift in (0.25, 0.75)])
            first = solver.bogoliubov_modes(k)
            second = solver.bogoliubov_modes(transfer - k)
        basis = _PairBasis(first, second)
        # Creation by O_q for loss, by O_q† at -q for the reverse gain process.
        creation = [{tuple(_adj(leg) for leg in legs[::-1]): c.conjugate() for legs, c in form.items()}
                    for form in forms] if gain else forms
        source = basis.amplitudes(creation)
        energy = first.energies_ev[:, :, None] + second.energies_ev[:, None, :]
        n1, n2 = _bose(first.energies_ev, kt)[:, :, None], _bose(second.energies_ev, kt)[:, None, :]
        norm = len(k) * ham.n_sub
        if np.any(source):
            if interaction:
                metric = 1 + n1 + n2
                factors, signs = _kernel_factors(basis, quartic, transfer, metric)
                source *= np.sqrt(metric.ravel() / (2*norm))[:, None]
                poles, amp = _ladder_poles(energy.ravel(), source, factors, signs, ladder_steps)
                nonpositive = poles <= 0
                if np.linalg.norm(amp[nonpositive]) > 1e-11 * np.linalg.norm(source):
                    raise UnstableMagneticStateError("The interacting pair response has a nonpositive excitation")
                poles, amp = poles[~nonpositive], amp[~nonpositive]
                thermal = _bose(poles, kt)
                if gain:
                    accumulate(-poles, amp.conj(), thermal)
                else:
                    accumulate(poles, amp, 1 + thermal)
            elif gain:
                accumulate(-energy, source.conj(), n1*n2/(2*norm))
            else:
                accumulate(energy, source, (1+n1)*(1+n2)/(2*norm))
        if kt and not gain:
            incoming = solver.bogoliubov_modes(k - q)
            scatter = _PairBasis(first, incoming).amplitudes(forms, difference=True)
            de = first.energies_ev[:, :, None] - incoming.energies_ev[:, None, :]
            accumulate(de, scatter, (1+n1)*_bose(incoming.energies_ev, kt)[:, None, :]/norm)
    meta = dict(solver="HP_quartic_BSE" if interaction else "harmonic_pairs", mesh=tuple(mesh),
                interaction=interaction, ladder_steps=ladder_steps if interaction else 0,
                q_rlu=q.tolist(), temperature_k=temperature_k, outside_window_gram=outside,
                m1_ev=first_moment, single_particle_lines="LSWT", highest_HP_degree=4 if interaction else 2)
    return SpectralBlock(tuple(operators), "two_magnon", None, edges, gram, "per_absorber", meta)



def compare_pair_to_ed(pair: SpectralBlock, ed: SpectralBlock, coefficients):
    """Per-absorber model discrepancy for a common operator on the reported loss window."""
    if (pair.bin_edges_ev is None or ed.poles_ev is None or pair.operator_ids != ed.operator_ids
            or pair.normalization_id != ed.normalization_id
            or not np.allclose(pair.metadata["q_rlu"], ed.metadata["q_rlu"])
            or pair.metadata["temperature_k"] != ed.metadata["temperature_k"]):
        raise ValueError("Comparison requires matched momentum, temperature, operators and normalization")
    edges = pair.bin_edges_ev
    ref, _ = np.histogram(ed.poles_ev, bins=edges, weights=ed.contract(coefficients))
    predicted = pair.contract(coefficients)
    delta = predicted - ref
    return dict(loss_window_ev=(edges[0], edges[-1]), ed_weight=float(ref.sum()),
                pair_weight=float(predicted.sum()), weight_difference=float(delta.sum()),
                binned_l1_difference=float(abs(delta).sum()),
                binned_m1_difference_ev=float(delta @ ((edges[1:] + edges[:-1])/2)))
