"""Tests for INS/RIXS scattering observables, high-level Simulation API, and CLI."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

import nickelsim as ns
from nickelsim.spectroscopy import convolve_resolution, ins_intensity, magnetic_form_factor, rixs_sqw_approximation


def test_ins_polarization_form_factor_and_resolution() -> None:
    # Form factor monotonic decay from 1.0 at Q=0
    q_vals = np.array([0.0, 1.0, 3.0, 6.0])
    for ion in ("Cu2+", "Ni2+", "Fe3+"):
        f_q = magnetic_form_factor(q_vals, ion=ion)
        assert np.isclose(f_q[0], 1.0, atol=2e-3)
        assert np.all(np.diff(f_q) < 0.0)

    # Polarization factor kills longitudinal component along Q || z
    B = np.diag([1.0, 1.0, 1.0])
    s_ab = np.zeros((1, 3, 3), dtype=np.complex128)
    s_ab[0, 2, 2] = 5.0  # Pure S^zz
    i_z = ins_intensity(s_ab, np.array([[0.0, 0.0, 1.0]]), B, ion=None)
    assert np.isclose(i_z[0], 0.0, atol=1e-12)
    i_x = ins_intensity(s_ab, np.array([[1.0, 0.0, 0.0]]), B, ion=None)
    assert np.isclose(i_x[0], 5.0, atol=1e-12)

    # Resolution convolution preserves integrated spectral area
    w = np.linspace(0.0, 100.0, 501)
    dw = w[1] - w[0]
    spec = np.exp(-0.5 * ((w - 40.0) / 1.5) ** 2)
    conv = convolve_resolution(w, spec, fwhm_mev=6.0, kernel="gaussian")
    assert np.isclose(np.sum(conv) * dw, np.sum(spec) * dw, rtol=1e-5)

    with pytest.warns(UserWarning, match="fast-collision"):
        rixs = rixs_sqw_approximation(s_ab)
        assert np.isclose(rixs[0], 5.0)


def test_high_level_section7_api_and_stubs(tmp_path: Path) -> None:
    cif_path = Path(__file__).resolve().parents[1] / "data" / "structures" / "La3Ni2O7.cif"
    material = ns.Material.from_cif(cif_path)
    model = ns.SpinHamiltonian.from_parameters(
        material,
        exchange_parameters={"J_parallel": 3.5, "J_perp": 64.0},
        data_category="published_experiment",
        reference="Chen et al., Nat. Commun. 15, 9597 (2024)",
    )
    simulation = ns.Simulation(model, backend="auto", temperature=100.0)
    result = simulation.run()
    sqw = result.structure_factor()
    assert sqw.ndim == 2
    assert sqw.shape[1] == 200
    assert np.max(sqw) > 0.0

    out_png = tmp_path / "api_plot.png"
    result.plot(save_path=out_png)
    assert out_png.exists() and out_png.stat().st_size > 5000

    # Explicit Phase 2-4 backend / stub checks
    if not ns.backends.HAS_JAX:
        with pytest.raises((ImportError, NotImplementedError)):
            ns.Simulation(model, backend="jax")
    with pytest.raises(NotImplementedError):
        ns.Simulation(model, backend="cuda")

    from nickelsim.electronic import run_edrixs_spectrum
    from nickelsim.rixs import HAS_EDRIXS

    if not HAS_EDRIXS:
        with pytest.raises(ImportError):
            run_edrixs_spectrum()


def test_cli_info_and_validate() -> None:
    from nickelsim.cli import main

    assert main(["info"]) == 0
    assert main(["validate"]) == 0
