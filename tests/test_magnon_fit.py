"""Analytical benchmarks and synthetic magnetic RIXS scans. No experimental fits."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import voigt_profile

from mattercu.inference import fit_magnon_spectra
from mattercu.rixs import MagnonScan, compute_dynamical_magnetic_rixs
from mattercu.rixs.secno_closure import _lswt, _square
from mattercu.spectroscopy import UnstableMagneticStateError, hubbard_magnons, square_magnons

Q = np.array([[0.12, 0], [0.25, 0], [0.4, 0], [0.18, 0.18], [0.25, 0.25]])
SUBTRACTED = dict(elastic_hwhm_mev=None, background_order=-1)


def _scans(poles, widths, *, noise=False, elastic=False):
    # data_category = synthetic. Use the public forward model in eV on distinct grids.
    rng = np.random.default_rng(2026)
    scans = []
    for i, (q, pole, gamma) in enumerate(zip(Q, poles, widths)):
        x = np.linspace(-100, 420, 91 + i)
        magnetic = compute_dynamical_magnetic_rixs(x / 1000, pole, gamma)["convolved_intensity"]
        y = (1 + 0.1 * i) * magnetic / magnetic.max()
        if elastic:
            y += (100 + i) * voigt_profile(x, 67 / np.sqrt(8 * np.log(2)), 4)
            y += 0.2 + 1e-4 * x + 2e-6 * x**2
        if noise:
            y += rng.normal(0, 0.01, size=len(x))
        scans.append(MagnonScan(tuple(q), x, y, 67, 30, sigma=0.01))
    return scans


def test_square_analytic_limits_and_colpa():
    q = [[0, 0], [0.5, 0.5], [0.25, 0.25], [0.5, 0]]
    modes = square_magnons(q, 100)
    assert_allclose(modes.bare_mev, [0, 0, 200, 200])
    assert_allclose(modes.z_q, 1.157947, atol=2e-6)
    assert modes.iterations > 0
    ref = _lswt(_square(85, -12), np.column_stack([Q, np.zeros(len(Q))]))
    assert_allclose(square_magnons(Q, 85, -12, zc=1).omega0_mev, ref, atol=1e-8)


def test_ring_reference_and_mesh_convergence():
    # data_category = analytical_benchmark. Katanin & Kampf, arXiv:cond-mat/0111533,
    # Eqs. (18)-(19). Published coefficients are rounded.
    j = 151.9
    modes = square_magnons(Q, j, j * 0.025, j * 0.025, j * 0.24)
    expected = j * np.array([1.158 - 0.12 * 1.971, 0.025 * 0.909 - 0.06 * 1.721, 0.025 * 0.852])
    assert_allclose(modes.effective_mev, expected, atol=0.15)
    a = hubbard_magnons(Q, 247, 8.1)
    b = hubbard_magnons(Q, 247, 8.1, mesh=128)
    assert_allclose(a.omega0_mev, b.omega0_mev, atol=0.002)
    assert np.ptp(a.z_q) > 0.05
    assert a.exchange_mev[3] == pytest.approx(80 * 247 / 8.1**3)


def test_exchange_damping_and_elastic_recovery():
    poles = 1.18 * _lswt(_square(85, -12), np.column_stack([Q, np.zeros(len(Q))]))
    gamma = 24 + 30 * ((np.cos(2 * np.pi * Q[:, 0]) - np.cos(2 * np.pi * Q[:, 1])) / 2) ** 2
    scans = _scans(poles, gamma, elastic=True)
    fit = fit_magnon_spectra(
        scans, model="j1j2", initial=(80, -9), zc=1.18, damping="lattice", elastic_hwhm_mev="fit"
    )
    assert not fit.issues
    assert_allclose(list(fit.parameters.values()), [85, -12, 24, 54, 4], atol=1e-5)
    assert_allclose(fit.secno_gamma_mev, 2 * gamma, atol=1e-5)
    assert fit.dof == sum(len(s.loss_mev) - 5 for s in scans) - 5
    assert np.all(np.linalg.eigvalsh(fit.covariance) > 0)
    for s, parts in zip(scans, fit.spectra):
        assert_allclose(parts.magnetic + parts.elastic + parts.background, s.intensity, atol=1e-7)
        assert_allclose(parts.residual, 0, atol=1e-7)
        assert_allclose(parts.background, 0.2 + 1e-4 * s.loss_mev + 2e-6 * s.loss_mev**2, atol=1e-7)


def test_noisy_hubbard_and_propagated_error():
    modes = hubbard_magnons(Q, 247, 8.1)
    scans = _scans(modes.omega0_mev, [32] * len(Q), noise=True)
    fit = fit_magnon_spectra(scans, model="hubbard", initial=(280, 7.3), **SUBTRACTED)
    assert not fit.issues
    assert 0.75 < fit.rss / fit.dof < 1.25
    assert_allclose(list(fit.parameters.values()), [247, 8.1, 32], rtol=0.02)
    t, ratio = fit.parameters["t_mev"], fit.parameters["u_over_t"]
    assert fit.derived_mev["U"] == pytest.approx(t * ratio)
    assert fit.derived_mev["tp"] == pytest.approx(-0.4 * t)
    gradient = np.array([ratio, t, 0])
    assert fit.derived_stderr_mev["U"] ** 2 == pytest.approx(gradient @ fit.covariance @ gradient)
    assert np.all(fit.omega0_stderr_mev > 0)
    assert np.all(fit.gamma_stderr_mev > 0)


def test_shared_poles_across_repeat_scans_and_weight_scaling():
    scans = _scans([96, 172], [11, 35])
    scans.append(replace(scans[0], intensity=0.2 * scans[0].intensity))
    opts = dict(model="free", initial=[100, 155], damping="per_q", **SUBTRACTED)
    fit = fit_magnon_spectra(scans, **opts)
    assert fit.z_q is None and not fit.issues
    assert_allclose(fit.omega0_mev, [96, 172, 96], atol=1e-5)
    assert_allclose(fit.gamma_mev, [11, 35, 11], atol=1e-5)
    scaled = fit_magnon_spectra([replace(s, sigma=0.02) for s in scans], **opts)
    assert_allclose(scaled.covariance, 4 * fit.covariance, atol=1e-7)


def test_unidentifiable_and_invalid_inputs():
    scans = _scans([100], [12])
    s = scans[0]
    opts = dict(model="free", initial=110, **SUBTRACTED)
    with pytest.raises(ValueError, match="coverage"):
        fit_magnon_spectra(scans, damping="lattice", **opts)
    with pytest.raises(ValueError, match="sigma"):
        fit_magnon_spectra([replace(s, sigma=0)], **opts)
    with pytest.raises(ValueError, match="increasing"):
        fit_magnon_spectra([replace(s, loss_mev=s.loss_mev[::-1])], **opts)
    with pytest.raises(ValueError, match="Goldstone"):
        fit_magnon_spectra([s, replace(s, q_rlu=(0, 0))], model="j1j2", initial=(80, 0))
    with pytest.raises(UnstableMagneticStateError):
        square_magnons(Q, 100, 51)
    with pytest.raises(RuntimeError, match="converge"):
        square_magnons(Q, 100, max_iter=1)
    with pytest.raises(RuntimeError, match="fit failed"):
        fit_magnon_spectra(scans, max_nfev=1, **opts)
    zero = fit_magnon_spectra([replace(s, intensity=s.intensity * 0)], **opts)
    assert zero.issues and np.isnan(zero.covariance).all()


def test_unweighted_irregular_scans_are_invariant_to_intensity_units():
    s = _scans([111], [25], noise=True)[0]
    keep = np.arange(len(s.loss_mev)) % 7 != 0
    scan = replace(s, loss_mev=s.loss_mev[keep], intensity=s.intensity[keep], sigma=None)
    small = replace(scan, intensity=scan.intensity * 1e-7)
    opts = dict(model="free", initial=90, **SUBTRACTED)
    a = fit_magnon_spectra([scan], **opts)
    b = fit_magnon_spectra([small], **opts)
    assert_allclose(a.omega0_mev, b.omega0_mev, atol=1e-5)
    assert_allclose(a.covariance, b.covariance, atol=1e-6)
    assert_allclose(a.rss, b.rss * 1e14, rtol=1e-6)
