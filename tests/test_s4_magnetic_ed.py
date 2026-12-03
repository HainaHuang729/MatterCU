"""Finite-spin oracles built directly from Pauli matrices in product order."""

from functools import reduce

import numpy as np
import pytest

from mattercu.contracts import SpectralBlock
from mattercu.hamiltonian import ExchangeBond, RingExchange, SpinHamiltonian
from mattercu.quantum import SpinOperator, spin_lehmann
from mattercu.structure.crystal import Material, Site


def spins(n):
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]) / 2
    return np.array([[reduce(np.kron, [s if i == j else np.eye(2) for i in range(n)])
                      for s in pauli] for j in range(n)])


def bond(s, i, j):
    return sum(a @ b for a, b in zip(s[i], s[j]))


def molecule(xy, edges, rings=()):
    material = Material(np.diag([8., 8., 10.]), [Site("Cu", [x, y, 0], spin=.5) for x, y in xy])
    return SpinHamiltonian(material, [ExchangeBond(i, j, (0, 0, 0), 1000*np.eye(3)) for i, j in edges],
                           ring_exchanges=rings)


def reference(h, operators, kt, inelastic):
    e, v = np.linalg.eigh(h)
    p = np.exp(-(e-e[0])/kt) if kt else (abs(e-e[0]) < 1e-12).astype(float)
    p /= p.sum()
    amplitudes = np.stack([v.conj().T @ op @ v for op in operators], axis=-1)
    loss = e[:, None] - e
    if inelastic:
        amplitudes[abs(loss) < 1e-11] = 0
    weights = np.einsum("fia,fib,i->fiab", amplitudes.conj(), amplitudes, p)
    return weights.sum(axis=(0, 1)), np.einsum("fi,fiab->ab", loss, weights)


def test_dimer_scalar_dark_staggered_dipole_and_coherent_gram():
    h = molecule([(0, 0), (.5, 0)], [(0, 1)])
    scalar = SpinOperator(bonds={(0, 1, (0, 0, 0)): 1.})
    z = np.array([[0, 0, 1], [0, 0, -1]])
    operators = {"bond": scalar, "z": SpinOperator(z), "iz": SpinOperator(1j*z)}
    for q in ([0, 0, 0], [1, 0, 0], [.371, 0, .82]):
        spec = spin_lehmann(h, operators, q, temperature_k=0.)
        np.testing.assert_allclose(spec.poles_ev, [1.], atol=1e-13)
        np.testing.assert_allclose(spec.gram[0], [[0, 0, 0], [0, .5, .5j], [0, -.5j, .5]], atol=1e-13)
        np.testing.assert_allclose(spec.contract([1, 1, 1j]), 0, atol=1e-13)
        np.testing.assert_allclose(spec.contract([1, 1, -1j]), 2, atol=1e-13)
    s = spins(2)
    np.testing.assert_allclose(reference(bond(s, 0, 1), [(s[0, 2]-s[1, 2])/np.sqrt(2)], 0., True)[0], .5)


@pytest.mark.parametrize("hval", [0, 1/3, 1/2])
def test_periodic_six_site_ring_frozen_oracle(hval):
    n = 6
    s = spins(n)
    bonds = [bond(s, i, (i+1) % n) for i in range(n)]
    phase = np.exp(2j*np.pi*hval*np.arange(n))
    op = sum((phase[i] + phase[(i+1) % n]) * b for i, b in enumerate(bonds)) / np.sqrt(n)
    m0, m1 = reference(sum(bonds), [op], 0., True)
    expected = hval == 1/3
    np.testing.assert_allclose(m0, .2198895874 if expected else 0., atol=5e-11, rtol=0)
    np.testing.assert_allclose(m1, .5063563849 if expected else 0., atol=5e-11, rtol=0)
    ham = SpinHamiltonian.heisenberg_chain(1000., .5)
    # The stored chain representative may point to the previous unit cell.
    b = ham.bonds[0]
    operator = SpinOperator(bonds={(0, 0, b.dR): 1 + np.exp(2j*np.pi*hval*b.dR[0])})
    for backend in ("dense", "lanczos", "kpm"):
        result = spin_lehmann(ham, {"bond": operator}, (hval, 0, 0), shape=(6, 1, 1), backend=backend)
        np.testing.assert_allclose(result.moment(0), m0, atol=1e-12)
        np.testing.assert_allclose(result.metadata["m0"], m0, atol=1e-12)
        np.testing.assert_allclose(result.metadata["m1_ev"], m1, atol=1e-12)
        if backend == "kpm":
            assert result.metadata["kernel"] == "Jackson"
            np.testing.assert_allclose(result.moment(1), m1, atol=2e-4)
        elif expected:
            np.testing.assert_allclose(result.poles_ev, [2.30277564], atol=4e-9, rtol=0)
            np.testing.assert_allclose(result.moment(1), m1, atol=1e-12)
        else:
            np.testing.assert_allclose(result.moment(1), 0., atol=1e-12)


def test_four_edge_square_b1g_and_exact_oriented_permutation():
    s = spins(4)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    ops = [bond(s, *edge) for edge in edges]
    fl = (ops[0] - ops[1] + ops[2] - ops[3])/2
    b1g = SpinOperator(bonds={(*e, (0, 0, 0)): (-1)**i for i, e in enumerate(edges)})
    xy = [(0, 0), (.5, 0), (.5, .5), (0, .5)]
    spec = spin_lehmann(molecule(xy, edges), {"B1g": b1g}, [0, 0, 0])
    np.testing.assert_allclose(spec.poles_ev, [2.], atol=1e-12)
    np.testing.assert_allclose(spec.contract([1]), [.75], atol=1e-12)
    np.testing.assert_allclose(reference(sum(ops), [fl], 0, True)[1], 1.5, atol=1e-12)
    # Build P from three independent swaps, then probe a thermal joint bond/ring block.
    swap = [np.eye(16)/2 + 2*b for b in ops]
    p = swap[0] @ swap[1] @ swap[2]
    ring = p + p.conj().T
    for cycle in ((0, 1, 2, 3), (0, 3, 2, 1), (1, 2, 3, 0)):
        ham = molecule(xy, edges, (RingExchange(cycle, 173.),))
        result = spin_lehmann(ham, {"B1g": b1g, "ring": SpinOperator(rings={0: 1})}, [0, 0, 0],
                              temperature_k=4000., inelastic_only=False)
        expected = reference(sum(ops) + .173*ring, [fl, ring/2], 4000*8.617333262e-5, False)
        for order in (0, 1):
            np.testing.assert_allclose(result.moment(order), expected[order], atol=1e-12)


@pytest.mark.parametrize("inelastic", [True, False])
def test_thermal_trace_detailed_balance_and_degenerate_basis(inelastic):
    s = spins(3)
    ham = bond(s, 0, 1) + bond(s, 1, 2) + bond(s, 2, 0)
    phase = np.exp(2j*np.pi*np.arange(3)/3)
    ops = [sum(phase[i]*s[i, 2] for i in range(3))/np.sqrt(3), (s[0, 2]+.3j*s[1, 2])]
    kt = .8
    args = dict(temperature_k=kt/8.617333262e-5, inelastic_only=inelastic)
    spec = spin_lehmann(ham, dict(zip("ab", ops)), [1/3, 0, 0], **args)
    rev = spin_lehmann(ham, dict(zip("ab", [a.conj().T for a in ops])), [-1/3, 0, 0], **args)
    for loss, gram in zip(spec.poles_ev, spec.gram):
        idx = np.argmin(abs(rev.poles_ev + loss))
        assert abs(rev.poles_ev[idx] + loss) < 1e-12
        np.testing.assert_allclose(rev.gram[idx], np.exp(-loss/kt)*gram.T, atol=1e-12)
    expected = reference(ham, ops, kt, inelastic)
    for order in (0, 1):
        np.testing.assert_allclose(spec.moment(order), expected[order], atol=1e-12)
    rng = np.random.default_rng(13)
    u = np.linalg.qr(rng.normal(size=ham.shape) + 1j*rng.normal(size=ham.shape))[0]
    for backend in ("dense", "lanczos", "kpm"):
        rotated = spin_lehmann(u.conj().T @ ham @ u,
                               dict(zip("ab", [u.conj().T @ op @ u for op in ops])),
                               [1/3, 0, 0], backend=backend, **args)
        np.testing.assert_allclose(rotated.moment(0), expected[0], atol=1e-12)
        np.testing.assert_allclose(rotated.metadata["m1_ev"], expected[1], atol=1e-12)
        if backend != "kpm":
            np.testing.assert_allclose(rotated.gram, spec.gram, atol=1e-12)
    if inelastic:
        assert np.all(abs(spec.poles_ev) > 1e-10)


def test_contracts_reject_indefinite_or_ambiguous_measures_and_shim_identity():
    from mattercu.contracts import ChannelConfig, MissingMicroscopicParameterError, ScanCondition
    from mattercu.electronic import MissingMicroscopicParameterError as legacy_error
    from mattercu.rixs.prediction_config import ScanCondition as legacy_scan

    assert legacy_error is MissingMicroscopicParameterError and legacy_scan is ScanCondition
    assert ChannelConfig().required_channels == [] and ChannelConfig().magnetic_continuum_solver is None
    with pytest.raises(ValueError, match="positive semidefinite"):
        SpectralBlock(("a", "b"), "spin", [1], None, [[[1, 2], [2, 1]]], "per_absorber")
    with pytest.raises(ValueError, match="Hermitian"):
        SpectralBlock(("a", "b"), "spin", [1], None, [[[1, 1j], [1j, 1]]], "per_absorber")
    with pytest.raises(ValueError, match="exactly one"):
        SpectralBlock(("a",), "spin", [1], [0, 2], [[[1]]], "per_absorber")



def test_sparse_ground_multiplet_with_more_partners_than_a_krylov_seed():
    # The maximum-spin ferromagnet has nine equiprobable ground states.
    # Tr[(S_total^z)^2]/(2S+1) = S(S+1)/3 in this multiplet.
    ham = SpinHamiltonian.heisenberg_chain(-1000., .5)
    op = SpinOperator(site=np.array([[0., 0., 1.]]))
    for backend in ("lanczos", "kpm"):
        result = spin_lehmann(ham, {"z": op}, [0, 0, 0], shape=(8, 1, 1),
                              backend=backend, inelastic_only=False)
        assert result.metadata["ground_multiplicity"] == 9
        np.testing.assert_allclose(result.moment(0), 4*5/(3*8), atol=1e-12)
        np.testing.assert_allclose(result.metadata["m1_ev"], 0., atol=1e-12)
