"""Offline correlated-electron checks in eV, using independent analytic and Fock references."""

import ast
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from typing import get_args

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.special import expit

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts import (
    AnalyticContinuationReport,
    ARPESConfig,
    ARPESResult,
    DMFTConfig,
    DoubleCountingSpec,
    DynamicalInteractionSpec,
    FrequencyGrid,
    GWBSEBoundarySpec,
    GreensFunctionContract,
    HighFrequencyMoments,
    ModelFamilyKind,
    OrbitalBasisConvention,
    ProvenanceRecord,
    TechniqueKind,
    TwoParticleRIXSBoundary,
)
from mattercu.correlated import (
    AndersonImpurityModel,
    DMFTLatticeProblem,
    DMFTSolver,
    EDImpuritySolver,
    IPTImpuritySolver,
    fit_bath_parameters,
)


def test_layer_boundaries_and_lazy_exports():
    root = Path(__file__).resolve().parents[1] / "src" / "mattercu"
    for package, allowed in [
        ("contracts", {"contracts", "constants"}),
        (
            "correlated",
            {
                "correlated",
                "contracts",
                "constants",
                "structure",
                "electronic",
                "hamiltonian",
                "quantum",
                "spectroscopy",
            },
        ),
    ]:
        for path in (root / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        assert node.level == 1, path
                    names = (
                        [f"mattercu.{a.name}" for a in node.names]
                        if node.module == "mattercu"
                        else [node.module or ""]
                    )
                else:
                    continue
                for name in names:
                    if name.startswith("mattercu."):
                        assert name.split(".")[1] in allowed, (path, name)
    script = """
import importlib.abc
import sys
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'triqs','edrixs','phonopy','matplotlib','numba','jax'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockOptional())
import mattercu as mc
assert 'mattercu.correlated' not in sys.modules
assert 'mattercu.contracts.correlated' not in sys.modules
assert 'numpy' not in sys.modules and 'scipy' not in sys.modules
c = mc.correlated
assert 'mattercu.correlated.dmft' not in sys.modules and 'scipy' not in sys.modules
exports = {s for s, (mod, _) in mc.contracts._LAZY_MAP.items() if mod == 'mattercu.contracts.correlated'}
assert exports == {s for s, (mod, _) in mc._LAZY_SYMBOLS.items() if mod == 'mattercu.contracts.correlated'}
assert len(exports) == 13 and all(getattr(mc,s) is getattr(mc.contracts,s) for s in exports)
assert 'mattercu.correlated.ed_impurity' not in sys.modules
assert mc.EDImpuritySolver is c.ed_impurity.EDImpuritySolver
assert mc.DMFTSolver is c.dmft.DMFTSolver
"""
    subprocess.run([sys.executable, "-c", script], check=True)
    assert {"arpes", "dmft_spectral", "rixs"} <= set(get_args(TechniqueKind))
    assert {"dmft_ed", "dmft_ipt", "dmft_external", "hubbard_ed"} <= set(get_args(ModelFamilyKind))


def test_grid_units_validation_and_retarded_wings():
    beta = 1 / (325 * KB_MEV_PER_K * 1e-3)
    assert DMFTConfig(temperature_k=325).beta_ev_inv == pytest.approx(beta)
    np.testing.assert_array_equal(
        FrequencyGrid.matsubara_bosonic(beta, 3).values_ev, 2 * np.pi * np.arange(3) / beta
    )
    f = FrequencyGrid.matsubara_fermionic(beta, 4)
    assert_allclose(f.complex_frequencies, 1j * np.pi * np.array([1, 3, 5, 7]) / beta)
    assert f.values_ev.dtype == np.float64 and not f.values_ev.flags.writeable
    for args in (
        ("real", [1, 0], None, 0.1),
        ("real", [0, 1]),
        ("matsubara_fermionic", [0.0], beta),
        ("matsubara_bosonic", [0.0], None),
        ("real", [np.nan], None, 0.1),
    ):
        with pytest.raises(ValueError):
            FrequencyGrid(*args)
    with pytest.raises(ValueError, match="Hermitian"):
        HighFrequencyMoments(np.eye(2), np.array([[0, 1j], [1j, 0]]))
    with pytest.raises(ValueError, match="finite"):
        GreensFunctionContract(f, OrbitalBasisConvention(("d",)), np.full((4, 1, 1), np.inf))
    real = FrequencyGrid.real_axis(-1, 1.5, 10001, 0.2)
    g = GreensFunctionContract(
        real, OrbitalBasisConvention(("d",)), (1 / (real.complex_frequencies - 0.3))[:, None, None]
    )
    rule = g.spectral_weight_sum_rule()
    assert rule["passed"] and rule["integrated_weight"][0] < 0.91
    assert_allclose(rule["weight_per_orbital"], 1, rtol=0, atol=1e-8)
    assert not replace(g, local_G=0.7 * g.local_G).spectral_weight_sum_rule()["passed"]


def test_full_matrix_causality_reflection_and_tail_diagnostics():
    f = FrequencyGrid.matsubara_fermionic(5.0, 64)
    signed = FrequencyGrid(f.kind, np.r_[-f.values_ev[::-1], f.values_ev], f.beta_ev_inv)
    basis = OrbitalBasisConvention(("x", "y"))
    h = np.array([[-0.3, 0.1 + 0.2j], [0.1 - 0.2j, 0.45]])
    g = np.linalg.inv(signed.complex_frequencies[:, None, None] * np.eye(2) - h)
    gf = GreensFunctionContract(signed, basis, g, moments_G=HighFrequencyMoments(np.eye(2), h, h @ h))
    assert gf.check_hermitian_symmetry()[0] and gf.check_causality()[0]
    broken = g.copy()
    broken[0, 0, 1] += 0.2j
    assert replace(gf, local_G=broken).check_hermitian_symmetry() == pytest.approx((False, 0.2))
    loss = np.array([[1, 2j], [-2j, 1]])
    bad = -1j * np.broadcast_to(np.eye(2), g.shape).copy()
    bad[-3] = -1j * loss
    for key in ("local_G", "self_energy_Sigma", "hybridization_Delta", "bath_G0"):
        report = replace(gf, **{key: bad}, sigma_inf_ev=h).check_causality()
        assert report[0] is False and report[1] == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="real grid"):
        gf.spectral_function_matrix()
    assert gf.check_high_frequency_tail()["passed"] and gf.spectral_weight_sum_rule()["passed"]
    assert not replace(gf, moments_G=HighFrequencyMoments(np.eye(2), h + 0.2)).check_high_frequency_tail()[
        "passed"
    ]
    imaginary_c1 = 0.02j * np.eye(2) / signed.complex_frequencies[:, None, None] ** 2
    assert not replace(gf, local_G=g + imaginary_c1).check_high_frequency_tail()["passed"]
    real = FrequencyGrid.real_axis(-2, 2, 201, 0.05)
    causal = np.linalg.inv(real.complex_frequencies[:, None, None] * np.eye(2) - h)
    retarded = GreensFunctionContract(real, basis, causal)
    assert_allclose(
        retarded.spectral_function_matrix(), causal @ causal.conj().swapaxes(1, 2) * 0.05 / np.pi, atol=3e-14
    )
    assert retarded.check_spectral_positivity()[0]
    assert not replace(retarded, local_G=-causal).check_spectral_positivity()[0]


@pytest.mark.parametrize("m", [1, 2, 5])
def test_double_counting(m):
    u, j, n = 4.3, 0.65, 1.4

    def fll(count):
        return u * (count - 0.5) - j * (count - 1) / 2

    held = (u + (m - 1) * (u - 2 * j) + (m - 1) * (u - 3 * j)) / (2 * m - 1)
    cases = [
        ("FLL", fll(n), {}),
        ("nominal", fll(2), {"n_nominal": 2}),
        ("nominal", fll(n), {}),
        ("Held", held * (n - 0.5), {}),
        ("AMF", u * (n - n / (2 * m)) - j * (n / 2 - n / (2 * m)), {}),
        ("custom", -0.7, {"custom_potential_ev": -0.7}),
        ("exact_zero", 0.0, {}),
    ]
    for scheme, expected, kwargs in cases:
        assert DoubleCountingSpec(scheme, u, j, **kwargs).compute_potential_ev(n, m) == pytest.approx(
            expected
        )


def test_screened_interaction_and_spectroscopy_boundaries():
    static = DynamicalInteractionSpec("static", 3, 3)
    assert_allclose(static.evaluate_matsubara([0, 7]), 3)
    pole = DynamicalInteractionSpec("plasmon_pole", 2, 8, 3.0, 9.0)
    w = np.array([0, 0.3, 3, 1e7])
    assert_allclose(pole.evaluate_matsubara(w), 8 - 54 / (w**2 + 9))
    pos = pole.evaluate_real_axis(w, 0.04)
    assert np.all(pos.imag[1:] < 0) and pole.check_causality()[0]
    assert_allclose(pole.evaluate_real_axis(-w, 0.04), pos.conj())
    r = FrequencyGrid.real_axis(0, 4, 9, 0.04)
    table = DynamicalInteractionSpec(
        "tabulated_crpa", 2, 8, grid=r, u_values_ev=pole.evaluate_real_axis(r.values_ev, 0.04)
    )
    assert table.check_causality()[0]
    assert_allclose(table.evaluate_real_axis(2.0, 0.04), table.u_values_ev[4])
    assert not replace(table, u_values_ev=table.u_values_ev.conj()).check_causality()[0]
    fine = FrequencyGrid.real_axis(0, 60, 24001, 0.04)
    dispersion = replace(table, grid=fine, u_values_ev=pole.evaluate_real_axis(fine.values_ev, 0.04))
    assert_allclose(dispersion.evaluate_matsubara(w), pole.evaluate_matsubara(w), rtol=0, atol=5e-6)
    b = FrequencyGrid.matsubara_bosonic(10, 12)
    tab_iw = replace(table, grid=b, u_values_ev=pole.evaluate_matsubara(b.values_ev))
    assert_allclose(tab_iw.evaluate_matsubara(b.values_ev), tab_iw.u_values_ev)
    with pytest.raises(ValueError, match="continuation"):
        tab_iw.evaluate_real_axis(w, 0.04)
    with pytest.raises(ValueError, match="real-frequency"):
        tab_iw.check_causality()
    prov = ProvenanceRecord("synthetic", "test", "synthetic_benchmark")
    inferred = AnalyticContinuationReport("MaxEnt", prov, "entropy prior", "bootstrap", 0.05)
    config = ARPESConfig(r, np.zeros((2, 3)), 100.0, prov)
    arpes = ARPESResult(config, np.ones((2, 9)), continuation=inferred)
    assert arpes.provenance is prov and arpes.continuation.epistemic_status == "ill_posed_inference"
    for source in ("single_particle_A", "bare_bubble_chi0"):
        with pytest.raises(ValueError, match="Kramers-Heisenberg"):
            TwoParticleRIXSBoundary(prov, source, True, True).assert_kramers_heisenberg()
    with pytest.raises(ValueError, match="core-hole"):
        TwoParticleRIXSBoundary(prov, "kramers_heisenberg", has_dipole_vertices=True)
    TwoParticleRIXSBoundary(prov, "kramers_heisenberg", True, True).assert_kramers_heisenberg()
    with pytest.raises(ValueError, match="kernel"):
        GWBSEBoundarySpec(prov, "bse_response")


@pytest.mark.parametrize("axis", ["matsubara", "real"])
def test_exact_free_anderson_resolvent(axis):
    beta = 14.0
    grid = (
        FrequencyGrid.matsubara_fermionic(beta, 97)
        if axis == "matsubara"
        else FrequencyGrid.real_axis(-3, 3, 307, 0.07)
    )
    model = AndersonImpurityModel(
        eps_d_ev=0.27,
        mu_ev=-0.07,
        bath_energies_ev=[-0.6, 0.21, 0.81],
        bath_hybridizations_ev=[0.32, 0.43j, -0.16],
    )
    result = EDImpuritySolver().solve(model, grid, beta_ev_inv=beta)
    z = grid.complex_frequencies
    delta = sum(
        abs(v) ** 2 / (z - e) for e, v in zip(model.bath_energies_ev, model.bath_hybridizations_ev[0])
    )
    exact = 1 / (z - 0.34 - delta)
    gf = result.greens_function
    assert_allclose(gf.local_G[:, 0, 0], exact, atol=1e-13, rtol=0)
    assert_allclose(gf.self_energy_Sigma, 0, atol=1e-13, rtol=0)
    assert_allclose(gf.moments_G.c2, 0.34**2 + np.sum(abs(model.bath_hybridizations_ev) ** 2), atol=1e-14)
    assert gf.check_causality()[0]


@pytest.mark.parametrize("mu", [1.2, 0.32, -0.55])
def test_atomic_hubbard_finite_temperature(mu):
    beta, u = 3.2, 2.4
    states = np.array([0, -mu, -mu, u - 2 * mu])
    weight = np.exp(-beta * states)
    weight /= weight.sum()
    n_spin = weight[1] + weight[3]
    model = AndersonImpurityModel(u_ev=u, mu_ev=mu)
    for grid in [FrequencyGrid.matsubara_fermionic(beta, 48), FrequencyGrid.real_axis(-4, 4, 401, 0.08)]:
        impurity = EDImpuritySolver().solve(model, grid, beta_ev_inv=beta)
        gf = impurity.greens_function
        z = grid.complex_frequencies
        exact = (1 - n_spin) / (z + mu) + n_spin / (z + mu - u)
        assert_allclose(gf.local_G[:, 0, 0], exact, rtol=0, atol=1e-13)
        assert_allclose(
            gf.self_energy_Sigma[:, 0, 0],
            u * n_spin + u * u * n_spin * (1 - n_spin) / (z + mu - u * (1 - n_spin)),
            rtol=0,
            atol=1e-13,
        )
        assert_allclose(impurity.occupancies, 2 * n_spin, atol=1e-14)
        assert_allclose(impurity.double_occupancies, weight[3], atol=1e-14)
        assert_allclose(gf.moments_G.c0, 1, atol=1e-14)
        assert_allclose(gf.moments_G.c1, u * n_spin - mu, atol=1e-14)
        assert_allclose(gf.moments_G.c2, (1 - n_spin) * mu**2 + n_spin * (u - mu) ** 2, atol=1e-14)


def test_atomic_kanamori_multiplets_and_partition_function():
    u, j, mu, beta = 3.2, 0.45, 1.4, 3.1
    model = AndersonImpurityModel(2, u_ev=u, j_ev=j)
    levels = np.concatenate([np.linalg.eigvalsh(model.sector_hamiltonian(i, 2 - i)) for i in range(3)])
    assert_allclose(np.sort(levels), [u - 3 * j] * 3 + [u - j] * 2 + [u + j], rtol=0, atol=1e-14)
    atomic_levels = [np.zeros(1), np.zeros(4), levels, np.full(4, 3 * u - 5 * j), np.array([6 * u - 10 * j])]
    partitions = np.array([np.exp(-beta * (en - n * mu)).sum() for n, en in enumerate(atomic_levels)])
    exact_n = np.arange(5) @ partitions / partitions.sum()
    result = EDImpuritySolver().solve(replace(model, mu_ev=mu), FrequencyGrid.matsubara_fermionic(beta, 128))
    real = result.on_grid(FrequencyGrid.real_axis(-10, 10, 2001, 0.08))
    total = real.spectral_weight_sum_rule()
    assert total["passed"] and real.check_spectral_positivity()[1] >= -1e-12
    assert_allclose(total["weight_per_orbital"], np.ones(2), rtol=0, atol=1e-13)
    assert_allclose(result.occupancies, exact_n / 2, rtol=0, atol=1e-13)
    assert real.check_causality()[1] >= -1e-12


def test_complex_interacting_lehmann_against_independent_fock_trace():
    # Direct tensor-product fermion operators use no sector or sign helpers from ED.
    lower = np.array([[0.0, 1.0], [0.0, 0.0]])
    parity = np.diag([1.0, -1.0])
    c = []
    for i in range(6):
        annihilator = np.ones((1, 1))
        for j in range(6):
            annihilator = np.kron(annihilator, parity if j < i else lower if j == i else np.eye(2))
        c.append(annihilator)
    h = np.array([[-0.2, 0.19j, 0.3 + 0.1j], [-0.19j, 0.12, -0.16j], [0.3 - 0.1j, 0.16j, 0.37]])
    u, j, beta = 1.3, 0.17, 3.0
    H = sum(h[a, b] * c[a + s].T @ c[b + s] for a in range(3) for b in range(3) for s in (0, 3))
    n = [a.T @ a for a in c]
    H += (
        u * (n[0] @ n[3] + n[1] @ n[4])
        + (u - 2 * j) * (n[0] @ n[4] + n[1] @ n[3])
        + (u - 3 * j) * (n[0] @ n[1] + n[3] @ n[4])
    )
    flip = c[0].T @ c[3] @ c[4].T @ c[1]
    pair = c[0].T @ c[3].T @ c[4] @ c[1]
    H += j * (pair + pair.T - flip - flip.T)
    e, v = np.linalg.eigh(H)
    p = np.exp(-beta * (e - e.min()))
    p /= p.sum()
    op = np.stack([v.conj().T @ a @ v for a in c[:2]])
    model = AndersonImpurityModel(
        2, h[:2, :2], u, j, bath_energies_ev=[0.37], bath_hybridizations_ev=h[:2, 2:]
    )
    grid = FrequencyGrid.real_axis(-2, 3, 61, 0.15)
    r = EDImpuritySolver().solve(model, grid, beta)
    expected = []
    for z in grid.complex_frequencies:
        factor = (p[:, None] + p) / (z + e[:, None] - e)
        expected.append(np.einsum("aij,bij,ij->ab", op, op.conj(), factor))
    assert_allclose(r.greens_function.local_G, expected, rtol=0, atol=1e-13)
    assert_allclose(r.occupation_matrix, np.einsum("aij,bij,j->ab", op, op.conj(), p), rtol=0, atol=1e-13)
    doubles = [p @ np.diag(v.conj().T @ (n[a] @ n[a + 3]) @ v) for a in range(2)]
    assert_allclose(r.double_occupancies, doubles, rtol=0, atol=1e-13)


@pytest.mark.parametrize("target_kind", ["delta", "weiss_inverse"])
def test_weighted_bath_fit(target_kind):
    model = AndersonImpurityModel(
        eps_d_ev=0.17, mu_ev=0.4, bath_energies_ev=[-0.7, 0.1, 0.82], bath_hybridizations_ev=[0.3, 0.2, 0.45]
    )
    grid = FrequencyGrid.matsubara_fermionic(28.0, 65)
    target = model.hybridization(grid) if target_kind == "delta" else model.weiss_inverse(grid)
    fit = fit_bath_parameters(target, grid.values_ev, 3, target_kind=target_kind, eps_d_ev=0.17, mu_ev=0.4)
    assert fit.residual_ev < 1e-10
    assert_allclose(fit.energies_ev, model.bath_energies_ev, atol=1e-8)
    assert_allclose(abs(fit.hybridizations_ev), abs(model.bath_hybridizations_ev), atol=1e-8)


def test_four_orbital_diagonal_bath_sites_and_matrix_bath_fit():
    energies = np.array([[-0.5, 0.23], [-0.8, 0.48]])
    hopping = np.array([[0.21, -0.18], [0.17j, 0.29]])
    model = AndersonImpurityModel(
        2, u_ev=1.7, j_ev=0.18, mu_ev=1.4, bath_energies_ev=energies, bath_hybridizations_ev=hopping
    )
    grid = FrequencyGrid.matsubara_fermionic(55.0, 64)
    assert model.sector_hamiltonian(3, 3).shape == (400, 400)
    ret = EDImpuritySolver().solve(model, grid)
    assert ret.greens_function.check_causality()[0]
    assert_allclose(ret.greens_function.moments_G.c0, np.eye(2), rtol=0, atol=1e-13)
    z = grid.complex_frequencies
    for i in (0, 1):
        delta = np.sum(abs(hopping[i]) ** 2 / (z[:, None] - energies[i]), axis=1)
        assert_allclose(ret.greens_function.hybridization_Delta[:, i, i], delta, atol=1e-14)
    v = np.array([[0.34, 0.12], [0.16j, 0.3]])
    shared = AndersonImpurityModel(2, bath_energies_ev=[-0.4, 0.52], bath_hybridizations_ev=v)
    target = shared.hybridization(grid)
    fit = fit_bath_parameters(target, grid.values_ev, n_bath=2)
    recovered = replace(
        shared, bath_energies_ev=fit.energies_ev, bath_hybridizations_ev=fit.hybridizations_ev
    )
    assert fit.residual_ev < 1e-9
    assert_allclose(recovered.hybridization(grid), target, atol=1e-9)


def test_sparse_thermal_sectors_keep_the_full_intermediate_resolvent():
    # Five spectator sites enlarge intermediate sectors past the dense threshold.
    # Their partition function factors out of every local impurity observable.
    from scipy.sparse import issparse

    model = AndersonImpurityModel(
        u_ev=1.4, mu_ev=0.33, eps_d_ev=-0.15, bath_energies_ev=[-0.28], bath_hybridizations_ev=[0.38]
    )
    larger = replace(
        model, bath_energies_ev=[-0.28, -3, -2, 1.3, 2.4, 3.1], bath_hybridizations_ev=[0.38, 0, 0, 0, 0, 0]
    )
    assert issparse(larger.sector_hamiltonian(3, 3))
    grid = FrequencyGrid.matsubara_fermionic(80.0, 64)
    real = FrequencyGrid.real_axis(-2, 2, 19, 0.13)
    small, big = [EDImpuritySolver().solve(m, grid) for m in (model, larger)]
    for a, b in ((small.greens_function, big.greens_function), (small.on_grid(real), big.on_grid(real))):
        assert_allclose(a.local_G, b.local_G, atol=1e-12, rtol=1e-11)
        assert_allclose(a.self_energy_Sigma, b.self_energy_Sigma, atol=1e-12, rtol=1e-11)
        assert_allclose(a.moments_G.c2, b.moments_G.c2, atol=1e-12, rtol=1e-11)
    assert_allclose(big.occupancies, small.occupancies, atol=1e-12)
    assert_allclose(big.double_occupancies, small.double_occupancies, atol=1e-12)
    with pytest.raises(ValueError, match="temperature"):
        big.on_grid(FrequencyGrid.matsubara_fermionic(20.0, 8))


def test_wannier_projection_and_double_counting_before_inversion():
    from mattercu.electronic import Wannier90Hamiltonian

    hr = Wannier90Hamiltonian(
        2,
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0]],
        [1, 1, 1],
        np.array([[[0.3, 0.4j], [-0.4j, -0.1]], [[-0.2, 0], [0, 0.1]], [[-0.2, 0], [0, 0.1]]]),
        orbital_labels=("d", "p"),
    )
    lattice = DMFTLatticeProblem.from_wannier(hr, (8, 1, 1), correlated_orbitals=(1,))
    grid = FrequencyGrid.matsubara_fermionic(18.0, 48)
    z = grid.complex_frequencies
    sigma = (0.33 + 0.17 / (z - 0.28))[:, None, None]
    mu, dc = -0.17, 0.24
    reference = []
    for point, s in zip(z, sigma[:, 0, 0]):
        g = [np.linalg.inv((point + mu) * np.eye(2) - hk - np.diag([0, s - dc])) for hk in lattice.h_k_ev]
        reference.append(np.mean(g, axis=0)[1, 1])
    assert_allclose(lattice.local_green(grid, sigma, mu, dc)[:, 0, 0], reference, rtol=0, atol=1e-13)
    config = DMFTConfig(mu_ev=mu, double_counting=DoubleCountingSpec("custom", 0, custom_potential_ev=dc))
    solved = DMFTSolver(lattice, config).solve()
    assert_allclose(
        solved.greens_function.local_G, lattice.local_green(solved.greens_function.grid, mu_ev=mu, v_dc_ev=dc)
    )
    assert solved.diagnostics.converged and solved.greens_function.basis.orbital_labels == ("p",)


def test_bilayer_bonding_channels_and_intersite_interactions():
    perp, t = 0.55, 0.12
    lattice = DMFTLatticeProblem.bilayer(perp, t, (4, 4, 1))
    assert lattice.basis.site_indices == (0, 1)
    grid = FrequencyGrid.real_axis(-2, 2, 101, 0.05)
    z = grid.complex_frequencies
    g = lattice.local_green(grid)
    eps = lattice.h_k_ev[:, 0, 0].real
    for sign in (-1, 1):
        expected = np.mean(1 / (z[:, None] - eps + sign * perp), axis=1)
        assert_allclose(g[:, 0, 0] + sign * g[:, 0, 1], expected, atol=1e-13)
    # Two electrons of the same spin on separate layers have zero Hubbard energy.
    model = AndersonImpurityModel(2, u_ev=1.4, basis=lattice.basis)
    assert_allclose(model.sector_hamiltonian(2, 0), 0.0)
    result = DMFTSolver(
        lattice,
        DMFTConfig(
            u_ev=0.8, n_matsubara=40, n_bath=2, tol=1e-5, double_counting=DoubleCountingSpec("FLL", 0.8)
        ),
    ).solve()
    assert result.diagnostics.converged and result.diagnostics.causality[0]
    assert_allclose(result.occupancies, [1, 1], atol=1e-6)
    assert result.v_dc_ev == pytest.approx(0.4, abs=1e-6)


def test_bethe_noninteracting_dos_and_retarded_branch():
    lattice = DMFTLatticeProblem.bethe()
    r = DMFTSolver(lattice, DMFTConfig()).solve()
    assert r.diagnostics.converged and r.diagnostics.spectral_sum_rule["passed"]
    assert_allclose(r.occupancies, [1.0], atol=1e-13)
    assert_allclose(r.quasiparticle_weights, [1.0], atol=1e-13)
    assert_allclose(r.double_occupancies, [0.25], atol=1e-13)

    # The semicircular DOS has exact integral one. The broadened spectrum is
    # independently compared with its Stieltjes integral, including both wings.
    def dos(e):
        return (2 / np.pi) * np.sqrt(1 - e**2)

    assert quad(dos, -1, 1)[0] == pytest.approx(1, abs=1e-13)
    grid = FrequencyGrid.real_axis(-4, 4, 1601, 0.03)
    gf = r.on_grid(grid)
    for i in (0, 601, 800, 941, 1600):
        z = grid.complex_frequencies[i]
        expected = (
            quad(lambda e: (dos(e) / (z - e)).real, -1, 1)[0]
            + 1j * quad(lambda e: (dos(e) / (z - e)).imag, -1, 1)[0]
        )
        assert_allclose(gf.local_G[i, 0, 0], expected, atol=1e-10)
    report = gf.spectral_weight_sum_rule()
    assert gf.check_causality()[0] and gf.check_spectral_positivity()[0] and report["quadrature_passed"]
    assert abs(report["corrected_window_weight"][0] - 1) < 1e-4


def test_independent_ipt_atomic_fft_and_bethe_mott_crossover():
    g = FrequencyGrid.matsubara_fermionic(35.0, 96)
    z = g.complex_frequencies
    ipt = IPTImpuritySolver()
    atom = ipt.solve(g, 1 / (z + 0.7), 1.4)
    assert_allclose(atom.greens_function.self_energy_Sigma[:, 0, 0], 0.7 + 0.49 / z, rtol=0, atol=1e-13)
    assert_allclose(atom.double_occupancies, 0.5 * expit(-35 * 0.7), rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="symmetric"):
        ipt.solve(g, 1 / (z + 0.2), 1.4)
    lattice = DMFTLatticeProblem.bethe()
    branches = []
    for solver in (EDImpuritySolver(), ipt):
        branch = [DMFTSolver(lattice, DMFTConfig(u_ev=u), solver).solve() for u in (1.0, 2.0, 4.0)]
        for item in branch:
            d = item.diagnostics
            assert d.converged and d.residual < 1e-5
            assert (
                d.causality[0]
                and d.hermitian_symmetry[0]
                and d.spectral_sum_rule["passed"]
                and d.high_frequency_tail["passed"]
            )
            assert_allclose(item.occupancies, 1, atol=1e-11)
        z1, z2, z4 = [r.quasiparticle_weights[0] for r in branch]
        assert 1 > z1 > 0.5 > z2 > 0.1
        assert 0 < z4 < 0.01
        d1, d2, d4 = [r.double_occupancies[0] for r in branch]
        assert 0.25 > d1 > d2 > d4 > 0
        branches.append(branch)
    assert_allclose(
        [r.quasiparticle_weights for r in branches[0]],
        [r.quasiparticle_weights for r in branches[1]],
        atol=0.1,
    )
    grid = FrequencyGrid.real_axis(-4, 4, 321, 0.025)
    metal, _, insulator = branches[0]
    a = insulator.on_grid(grid).spectral_function_matrix()[:, 0, 0].real
    assert a[np.abs(grid.values_ev) < 0.5].max() < 0.02 * a.max()
    assert a[grid.values_ev < -1].max() > 0.3 and a[grid.values_ev > 1].max() > 0.3
    assert metal.on_grid(grid).spectral_function_matrix()[160, 0, 0].real > 0.3
    for u, coarse in zip((1.0, 2.0, 4.0), branches[0]):
        finer = DMFTSolver(lattice, DMFTConfig(u_ev=u, n_bath=5)).solve()
        assert finer.diagnostics.converged
        assert finer.bath_parameters.residual_ev < 0.1 * coarse.bath_parameters.residual_ev
        assert_allclose(finer.quasiparticle_weights, coarse.quasiparticle_weights, atol=0.01)
        assert_allclose(finer.double_occupancies, coarse.double_occupancies, atol=0.003)


def test_doped_lattice_and_impurity_density_on_refined_matsubara_grid():
    cfg = DMFTConfig(u_ev=1.0, n_bath=5, target_occupancy=0.85, tol=2e-7)
    lattice = DMFTLatticeProblem.bethe()
    result = DMFTSolver(lattice, cfg).solve()
    assert result.diagnostics.converged and result.diagnostics.occupancy_error < 1e-5
    assert abs(sum(result.occupancies) - 0.85) < 1e-4
    # Re-evaluate the *same* thermal self-energy on a much longer Matsubara
    # grid. This density includes the analytic single-pole reference exactly.
    grid = FrequencyGrid.matsubara_fermionic(cfg.beta_ev_inv, 1024)
    gf = result.on_grid(grid)
    a = gf.moments_G.c1[0, 0].real
    correction = (gf.local_G[:, 0, 0] - 1 / (grid.complex_frequencies - a)).real.sum()
    density = 2 * expit(-cfg.beta_ev_inv * a) + 4 * correction / cfg.beta_ev_inv
    assert abs(density - 0.85) < 1e-4
    assert abs(sum(result.impurity.occupancies) - 0.85) < 1e-4
    truncated = DMFTSolver(lattice, replace(cfg, n_bath=2, max_iter=1)).solve()
    assert not truncated.diagnostics.converged and truncated.diagnostics.iterations == 1
