"""Franck–Condon, core-force projection and reciprocal-photon oracles."""

from dataclasses import replace

import numpy as np
import pytest
import yaml
from scipy.constants import angstrom, atomic_mass, electron_volt, hbar

from mattercu.contracts import MissingMicroscopicParameterError, PhononCouplingData, ScanCondition
from mattercu.electronic import (compute_harmonic_phonons_from_force_constants, parse_phonopy_band_yaml,
                                 project_core_force_difference)
from mattercu.quantum import VibronicVertices, displacement_overlap, holstein_rixs
from mattercu.structure.crystal import Material, Site


def einstein(g=.036, omega=.072):
    return PhononCouplingData([[0, 0, 0]], [[omega]], [[[g]]], "Einstein", {})


def vertices(n=1):
    return VibronicVertices(np.ones(n), 930., .19, np.zeros((n, 3)))


def weight(spec, at):
    return spec.contract([1])[np.isclose(spec.poles_ev, at, atol=1e-11, rtol=0)].sum()


def oscillator_ed(omega, g, z, initial, dimension=70):
    create = np.diag(np.sqrt(np.arange(1, dimension)), -1)
    h = np.diag(omega*np.arange(dimension)) + g*create + g.conjugate()*create.T
    return np.linalg.solve((z + initial*omega)*np.eye(dimension) - h, np.eye(dimension)[:, initial])


@pytest.mark.parametrize("detuning", [-.15, .07, .22])
def test_displaced_amplitudes_vs_independent_number_basis_resolvent(detuning):
    g, omega = .057+.031j, .072
    scan = ScanCondition(930.+detuning, np.zeros(3))
    expected = abs(oscillator_ed(omega, g, detuning+.19j, 0)[:7])**2
    spec = holstein_rixs(einstein(g, omega), vertices(), scan, max_final_quanta=6, max_intermediate_quanta=38)
    np.testing.assert_allclose(spec.poles_ev, np.arange(7)*omega, atol=1e-14)
    np.testing.assert_allclose(spec.contract([1]), expected, rtol=1e-10, atol=1e-12)
    assert np.all(spec.poles_ev >= 0)
    assert spec.metadata["polaron_shift_ev"][0] == pytest.approx(abs(g)**2/omega)


def test_overlap_completeness_uncoupled_limit_and_independent_cutoffs():
    x = displacement_overlap(-.7+.38j, 9, 50)
    np.testing.assert_allclose(x @ x.conj().T, np.eye(9), atol=1e-12)
    scan = ScanCondition(930.03, np.zeros(3), temperature_k=600.)
    free = holstein_rixs(einstein(0.), vertices(), scan, max_final_quanta=0, max_intermediate_quanta=0)
    np.testing.assert_array_equal(free.poles_ev, [0.])
    np.testing.assert_allclose(free.contract([1]), [1/abs(.03+.19j)**2])
    omega, g = .072, .063
    z = .03+.19j
    src = einstein(g, omega)
    kt = 8.617333262e-5*scan.temperature_k
    r = np.exp(-omega/kt)
    expected = sum((1-r)*r**i * abs(oscillator_ed(omega, g, z, i)[i+1])**2 for i in range(34))

    def calculate(nfinal, ninter, tail):
        return holstein_rixs(src, vertices(), scan, max_final_quanta=nfinal, max_intermediate_quanta=ninter,
                             thermal_tail_tol=tail)

    fine = calculate(30, 48, 1e-12)
    assert abs(weight(fine, omega) - expected) < 2e-11
    assert fine.metadata["thermal_omitted_probability"] <= 1e-12
    for coarse in (calculate(2, 48, 1e-12), calculate(30, 2, 1e-12), calculate(30, 48, .1)):
        assert abs(weight(coarse, omega) - expected) > 1e-4


def test_weak_ucl_two_to_one_ratio():
    g, omega = .008, .04
    setup = replace(vertices(), gamma_ev=5.)
    scan = ScanCondition(930., [0., 0, 0])
    result = holstein_rixs(einstein(g, omega), setup, scan, max_final_quanta=2, max_intermediate_quanta=18)
    ratio = weight(result, 2*omega) / weight(result, omega)
    assert ratio == pytest.approx(2*(g/5.)**2, rel=.0005)


def test_mixed_momenta_and_multimode_resolvent():
    momenta = [[.25, 0, 0], [0, .25, 0]]
    en, g = np.array([.06, .085]), np.array([.035j, .029])
    modes = PhononCouplingData(momenta, en[:, None], g.reshape(1, 2, 1), "mixed", {"n_cells": 16})
    scan = ScanCondition(929.95, [.25, 1.25, 0])
    spec = holstein_rixs(modes, vertices(), scan, max_final_quanta=2, max_intermediate_quanta=24)
    np.testing.assert_allclose(spec.poles_ev, [en.sum()])
    # Direct truncated product Fock space in the undisplaced coordinates.
    n = 11
    adag = np.diag(np.sqrt(np.arange(1, n)), -1)
    h = np.zeros((n*n, n*n), complex)
    for j, op in enumerate((np.kron(adag, np.eye(n)), np.kron(np.eye(n), adag))):
        h += en[j]*(op @ op.T) + g[j]*op + g[j].conj()*op.T
    direct = np.linalg.solve((-.05+.19j)*np.eye(n*n)-h, np.eye(n*n)[:, 0])[n+1]
    np.testing.assert_allclose(spec.contract([1]), [16*abs(direct)**2], rtol=1e-8)
    forbidden = holstein_rixs(modes, vertices(), scan, max_final_quanta=1, max_intermediate_quanta=24)
    assert not len(forbidden.poles_ev)


def test_reverse_photon_detailed_balance_and_fixed_incident_gain():
    omega, temp = .072, 530.
    kt = 8.617333262e-5*temp
    ein, eout = np.array([1, 0, 0.]), np.array([0, 1, 0.])
    tensor = np.array([[[0, 1., 0], [1., 0, 0], [0, 0, .5]]])
    vertex = replace(vertices(), numerator=tensor)
    scan = ScanCondition(930.11, np.zeros(3), pol_in=ein, pol_out=eout, temperature_k=temp)
    def sticks(condition):
        return holstein_rixs(einstein(), vertex, condition, max_final_quanta=36,
                             max_intermediate_quanta=55, thermal_tail_tol=1e-13)
    forward = sticks(scan)
    reverse = sticks(replace(scan, ein_ev=scan.ein_ev-omega, pol_in=eout, pol_out=ein, q_rlu=-scan.q_rlu))
    ratio = np.exp(-omega/kt)
    assert weight(reverse, -omega)/weight(forward, omega) == pytest.approx(ratio, rel=2e-11)
    assert abs(weight(forward, -omega)/weight(forward, omega) - ratio) > .01


def phonons():
    mat = Material(np.diag([4., 4., 8.]), [Site("Cu", [0, 0, 0], spin=.5),
                                            Site("O", [.5, 0, 0], magnetic=False)])
    masses = np.array([63., 16.])
    springs = np.diag([2., 3., 4.])
    fc = np.array([[springs, -springs], [-springs, springs]])
    bands = compute_harmonic_phonons_from_force_constants(mat, fc[None], [[0, 0, 0]], [[0, 0, 0]],
                                                          masses_amu=masses)
    return bands, masses


def test_mass_projection_acoustic_stability_and_missing_inputs():
    modes, mass = phonons()
    force = np.array([[[.38, 0, 0], [-.38, 0, 0]]])
    project = lambda m, f, **kw: project_core_force_difference(m, f, mass, [[0, 0, 0]], {"core": "Cu L3"}, **kw)
    couplings = project(modes, force)
    active = couplings.energies_ev[0] > 1e-7
    assert active.sum() == 3
    np.testing.assert_equal(couplings.g_ev[0, 0, ~active], 0)
    # For the x stretching mode the relative coordinate has reduced mass M1*M2/(M1+M2).
    j = np.flatnonzero(active)[0]
    x0 = hbar/(angstrom*np.sqrt(2*atomic_mass*electron_volt*couplings.energies_ev[0, j] / np.sum(1/mass)))
    assert abs(couplings.g_ev[0, 0, j]) == pytest.approx(.38*x0, rel=1e-12)
    with pytest.raises(ValueError, match="translation"):
        project(modes, abs(force))
    unstable = modes.frequencies_mev.copy()
    unstable[0, -1] *= -1
    with pytest.raises(ValueError, match="unstable"):
        project(replace(modes, frequencies_mev=unstable), force)
    with pytest.raises(ValueError, match="Unstable"):
        holstein_rixs(einstein(omega=-.1), vertices(), ScanCondition(930., [0, 0, 0]),
                      max_final_quanta=1, max_intermediate_quanta=3)
    with pytest.raises(MissingMicroscopicParameterError, match="eigenvectors"):
        project(replace(modes, eigenvectors=None), force)
    with pytest.raises(MissingMicroscopicParameterError):
        project(modes, None)
    with pytest.raises(MissingMicroscopicParameterError, match="q="):
        project(modes, force, q_rlu=[.5, 0, 0])
    with pytest.raises(MissingMicroscopicParameterError, match="g_ev"):
        PhononCouplingData([[0, 0, 0]], [[.05]], None, "frequency_only", {})
    with pytest.raises(MissingMicroscopicParameterError):
        holstein_rixs(modes, vertices(), ScanCondition(930., [0, 0, 0]), max_final_quanta=1, max_intermediate_quanta=3)


def test_phonopy_complex_eigenvectors_cell_phase_and_absorber_interference(tmp_path):
    path = tmp_path / "band.yaml"
    data = {"points": [{"coordinates": [.25, 0, 0]}],
            "phonon": [{"q-position": [.25, 0, 0], "distance": 0.,
                        "band": [{"frequency": 12., "eigenvector": [[[0, 1], [0, 0], [0, 0]]]}]}]}
    path.write_text(yaml.safe_dump(data))
    band = parse_phonopy_band_yaml(path)
    e = 1j*np.exp(2j*np.pi*.25**2)
    np.testing.assert_allclose(band.eigenvectors[0, 0, 0], [e, 0, 0])
    forces = np.zeros((2, 2, 1, 3))
    forces[..., 0, 0] = [[2., -1.], [-1., .6]]
    def project(m):
        return project_core_force_difference(m, forces, [16.], [[0, 0, 0], [1, 0, 0]], {"n_cells": 4})
    coupling = project(band)
    factor = hbar/(angstrom*np.sqrt(2*4*16*atomic_mass*electron_volt*coupling.energies_ev[0, 0]))
    np.testing.assert_allclose(coupling.g_ev[:, 0, 0], -factor*np.conj(e)*np.array([2+1j, -1-.6j]))
    phase = np.exp(.89j)
    rotated = project(replace(band, eigenvectors=band.eigenvectors*phase))
    np.testing.assert_allclose(rotated.g_ev, coupling.g_ev*phase.conjugate())
    scan = ScanCondition(930.05, [.25, 0, 0])
    vertex = replace(vertices(2), positions_rlu=np.array([[0, 0, 0], [.5, 0, 0]]))
    def sticks(m, v):
        return holstein_rixs(m, v, scan, max_final_quanta=1, max_intermediate_quanta=35)
    np.testing.assert_allclose(sticks(coupling, vertex).gram, sticks(rotated, vertex).gram, atol=1e-12)
    exact = [oscillator_ed(coupling.energies_ev[0, 0], g, .05+.19j, 0)[1]
             for g in coupling.g_ev[:, 0, 0]]
    expected = 2*abs(exact[0] + np.exp(2j*np.pi*.125)*exact[1])**2
    np.testing.assert_allclose(sticks(coupling, vertex).contract([1]), [expected], rtol=2e-11)

