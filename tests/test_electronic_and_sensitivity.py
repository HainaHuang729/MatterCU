"""Tests for Module B (Wannier90, TB2J, QE), ModelDownfolding, HamiltonianBuilder, and RIXS sensitivity."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import nickelsim as ns
from nickelsim.electronic import (
    HamiltonianBuilder,
    MissingMicroscopicParameterError,
    ModelDownfolding,
    TB2JBond,
    TB2JData,
    Wannier90Hamiltonian,
    generate_qe_scf_input,
    parse_qe_scf_output,
    parse_tb2j_exchange,
    parse_wannier90_hr,
    write_wannier90_hr,
)
from nickelsim.hamiltonian.spin import dm_matrix
from nickelsim.rixs import (
    AtomicRIXSModel,
    CollectiveResponse,
    RIXSGeometry,
    ScatteringOperator,
    VirtualSpectrometer,
    compare_ab_initio_vs_fitted,
    quantify_rixs_sensitivity,
)
from nickelsim.spectroscopy import LSWTSolver


def test_wannier90_hr_roundtrip_and_bloch_dispersion(tmp_path: Path) -> None:
    """Verify Wannier90 *_hr.dat parser/writer and exact 2D tight-binding dispersion."""
    r_vecs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=int)
    degen = np.ones(5, dtype=int)
    h_r = np.zeros((5, 5, 5), dtype=np.complex128)
    # Electron on-site energies [dz2, dxz, dyz, dx2-y2, dxy] (dx2-y2 highest in electron picture)
    e_el = np.array([-1.9, -2.2, -2.2, 0.0, -2.0])
    h_r[0] = np.diag(e_el)
    t_nn = -0.37
    for idx in range(1, 5):
        h_r[idx, 3, 3] = t_nn

    orbs = ("dz2", "dxz", "dyz", "dx2-y2", "dxy")
    hr = Wannier90Hamiltonian(5, r_vecs, degen, h_r, orbital_labels=orbs, header="Test 5-orb 3d")
    hr_path = tmp_path / "test_hr.dat"
    write_wannier90_hr(hr_path, hr)
    hr2 = parse_wannier90_hr(hr_path)

    assert hr2.orbital_labels == orbs
    assert np.allclose(hr2.h_r, hr.h_r, atol=1e-7)

    # Check exact Bloch band energy E_{dx2-y2}(k) = 2 * t_nn * (cos kx + cos ky)
    k_pts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0], [0.25, 0.15, 0.0]])
    bands = hr2.band_energies(k_pts)
    expected_dx2y2 = 2.0 * t_nn * (np.cos(2 * np.pi * k_pts[:, 0]) + np.cos(2 * np.pi * k_pts[:, 1]))
    assert np.allclose(bands[:, 4], expected_dx2y2, atol=1e-7)

    # Extract hole crystal-field matrix (dx2-y2 lowest hole at 0.0 eV)
    cf_hole = ModelDownfolding.extract_crystal_field_from_wannier(hr2, hole_picture=True)
    assert np.isclose(cf_hole[3, 3], 0.0, atol=1e-7)
    assert np.isclose(cf_hole[0, 0], 1.9, atol=1e-7)


def test_tb2j_parser_and_exact_energy_equivalence(tmp_path: Path) -> None:
    """Verify TB2J exchange.out parser and exact energy equivalence (isotropic + anisotropic + DM)."""
    mat = ns.structure.square_lattice_2d(a=3.92, c=3.28, spin=0.5, magnetic_cell="sqrt2", ion_type="Ni1+")
    # Build synthetic TB2J exchange.out with 2 magnetic sites in sqrt2 cell, anisotropic J and DMI
    # Each undirected bond has two directed entries in TB2J: (0->1, dR) and (1->0, -dR)
    j_iso = -4.2  # meV (AFM in TB2J since -J_iso * e_i.e_j > 0 when parallel)
    dmi = np.array([0.25, -0.15, 0.40])
    j_ani = np.diag([0.1, -0.1, -0.3])

    lines = [
        "# reference: Synthetic TB2J verification fixture",
        "Exchange:",
        "i   j   R   J_iso(meV)   distance(A)",
    ]
    nbrs = mat.find_neighbors(3.8, 4.1, magnetic_only=True, unique_undirected=False)
    for nb in nbrs:
        # Antisymmetric DMI flips sign on reverse bond
        d_vec = dmi if nb.sub_a == 0 else -dmi
        lines.append(
            f"Ni{nb.sub_a + 1}  Ni{nb.sub_b + 1}  ({nb.dR[0]:2d}, {nb.dR[1]:2d}, {nb.dR[2]:2d})  "
            f"{j_iso:10.6f}  {nb.distance:8.4f}"
        )
        lines.append(f"DMI: ({d_vec[0]:.6f}, {d_vec[1]:.6f}, {d_vec[2]:.6f})")
        lines.append(
            f"J_ani: {j_ani[0,0]:.6f} {j_ani[0,1]:.6f} {j_ani[0,2]:.6f} "
            f"{j_ani[1,0]:.6f} {j_ani[1,1]:.6f} {j_ani[1,2]:.6f} "
            f"{j_ani[2,0]:.6f} {j_ani[2,1]:.6f} {j_ani[2,2]:.6f}"
        )

    tb2j_path = tmp_path / "exchange.out"
    tb2j_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tb2j_data = parse_tb2j_exchange(tb2j_path)
    assert len(tb2j_data.bonds) == len(nbrs)

    ham = HamiltonianBuilder.from_tb2j(mat, tb2j_data)
    assert ham.metadata["data_category"] == "dft_computed"
    assert ham.metadata["parameter_source"] == "ab_initio"

    # Verify exact energy equivalence on a random (3, 3, 1) supercell spin configuration
    spins = ns.random_spins(ham, supercell_size=(3, 3, 1), seed=77)
    e_ns = ham.energy(spins)

    # Direct TB2J energy formula over all directed bonds:
    # E_TB2J = -sum_{i != j} [ J_iso (e_i . e_j) + e_i^T J_ani e_j + D_{ij} . (e_i x e_j) ]
    lx, ly, lz, n_sub, _ = spins.shape
    unit_spins = spins / ham.spins_mag[None, None, None, :, None]
    e_tb2j = 0.0
    for b in tb2j_data.bonds:
        shifted_j = np.roll(unit_spins, shift=(-b.dR[0], -b.dR[1], -b.dR[2]), axis=(0, 1, 2))
        ei = unit_spins[:, :, :, b.sub_a, :]
        ej = shifted_j[:, :, :, b.sub_b, :]
        term_iso = b.j_iso_mev * np.sum(ei * ej)
        term_ani = np.einsum("xyzi,ij,xyzj->", ei, b.j_ani_mev, ej)
        term_dm = np.sum(np.cross(ei, ej) * b.dmi_mev[None, None, None, :])
        e_tb2j -= float(term_iso + term_ani + term_dm)

    assert np.isclose(e_ns, e_tb2j, rtol=1e-12, atol=1e-12)


def test_downfolding_missing_params_and_itinerant_warning() -> None:
    """ModelDownfolding refuses silent defaults and flags t/U >= 0.25 invalidity."""
    r_vecs = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=int)
    degen = np.ones(3, dtype=int)
    h_r = np.zeros((3, 5, 5), dtype=np.complex128)
    h_r[0] = np.diag([-1.9, -2.2, -2.2, 0.0, -2.0])
    h_r[1, 3, 3] = -0.40
    h_r[2, 3, 3] = -0.40
    hr = Wannier90Hamiltonian(5, r_vecs, degen, h_r, orbital_labels=("dz2", "dxz", "dyz", "dx2-y2", "dxy"))

    # Missing atomic/Hubbard parameters must raise MissingMicroscopicParameterError
    with pytest.raises(MissingMicroscopicParameterError):
        ModelDownfolding.build_atomic_rixs_model(hr, configuration="3d9")
    with pytest.raises(MissingMicroscopicParameterError):
        ModelDownfolding.build_atomic_rixs_model(
            hr, configuration="3d8", edge_energy_ev=853.0, zeta_2p_ev=11.5, zeta_3d_ev=0.08, gamma_ev=0.3
        )
    with pytest.raises(MissingMicroscopicParameterError):
        ModelDownfolding.superexchange_from_wannier(hr, U_eff_ev=None)

    # Strong-coupling U_eff = 5.0 eV => t/U = 0.08 < 0.25 => valid, J = 4*(0.4^2)/5.0 = 128 meV
    dx_valid = ModelDownfolding.superexchange_from_wannier(hr, U_eff_ev=5.0)
    assert dx_valid["localized_spin_valid"] is True
    assert np.isclose(dx_valid["couplings"][0]["j_mev"], 128.0, atol=1e-12)

    # Weak U_eff = 1.0 eV => t/U = 0.40 >= 0.25 => explicitly flagged invalid
    dx_bad = ModelDownfolding.superexchange_from_wannier(hr, U_eff_ev=1.0)
    assert dx_bad["localized_spin_valid"] is False
    assert len(dx_bad["validity_warnings"]) > 0


def test_qe_input_and_output_parsers(tmp_path: Path) -> None:
    mat = ns.structure.ndnio2()
    qe_in = generate_qe_scf_input(
        mat,
        prefix="ndnio2",
        pseudopotentials={"Nd": "Nd.upf", "Ni": "Ni.upf", "O": "O.upf"},
        hubbard_u={"Ni-3d": 4.0},
    )
    assert "calculation = 'scf'" in qe_in
    assert "HUBBARD (ortho-atomic)" in qe_in

    fake_out = tmp_path / "pw.out"
    fake_out.write_text(
        "     the Fermi energy is    11.4210 ev\n"
        "!    total energy              =    -245.12345678 Ry\n"
        "     total magnetization       =     0.98 Bohr mag/cell\n"
        "     absolute magnetization    =     1.04 Bohr mag/cell\n"
        "     convergence has been achieved in  14 iterations\n",
        encoding="utf-8",
    )
    parsed = parse_qe_scf_output(fake_out)
    assert parsed["converged"] is True
    assert np.isclose(parsed["fermi_energy_ev"], 11.4210)
    assert np.isclose(parsed["total_energy_ry"], -245.12345678)


def test_ab_initio_pipeline_sensitivity_and_comparison() -> None:
    """End-to-end bundled NdNiO2 Wannier90 + TB2J -> RIXS sensitivity & fitted-model comparison."""
    root = Path(__file__).resolve().parents[1]
    hr = parse_wannier90_hr(root / "data" / "electronic" / "ndnio2_wannier90_hr.dat")
    mat_prim = ns.structure.square_lattice_2d(a=3.92, c=3.281, spin=0.5, magnetic_cell="primitive", ion_type="Ni1+")
    tb2j_data = parse_tb2j_exchange(root / "data" / "electronic" / "ndnio2_tb2j_exchange.out")
    sc_mat = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=int)

    q_struct = np.array([[0.15, 0.0, 0.0], [0.35, 0.0, 0.0]])
    q_mag = q_struct @ sc_mat.T
    geoms = [RIXSGeometry(853.0, 150.0, th) for th in (65.0, 50.0)]
    w_loss = np.linspace(0.0, 260.0, 131)

    def eval_ab_initio(params: dict[str, float]) -> ns.RIXSSpectrum:
        # Scale TB2J J_iso by dimensionless scale_j, and vary zeta_3d & gamma
        scaled_bonds = [
            TB2JBond(
                sub_a=b.sub_a,
                sub_b=b.sub_b,
                dR=b.dR,
                j_iso_mev=b.j_iso_mev * params["j_scale"],
                dmi_mev=b.dmi_mev,
                j_ani_mev=b.j_ani_mev,
                distance_ang=b.distance_ang,
            )
            for b in tb2j_data.bonds
        ]
        scaled_tb2j = TB2JData(bonds=scaled_bonds, metadata=tb2j_data.metadata)
        ham_p = HamiltonianBuilder.from_tb2j(mat_prim, scaled_tb2j)
        ham_m = ham_p.to_magnetic_supercell(sc_mat)
        gs_x = ns.neel_state(ham_m, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
        lswt = LSWTSolver(ham_m, ground_state_sublattices=gs_x).solve(q_mag)
        resp = CollectiveResponse.from_lswt(lswt, ham_m.material)
        atomic_m = ModelDownfolding.build_atomic_rixs_model(
            hr,
            configuration="3d9",
            edge_energy_ev=853.0,
            zeta_2p_ev=11.5,
            zeta_3d_ev=params["zeta_3d_ev"],
            gamma_ev=0.30,
        )
        op = ScatteringOperator(atomic_m, n_sublattices=ham_m.n_sub)
        spec = VirtualSpectrometer(op, resp, ham_m.material, 853.0, 150.0, resolution_fwhm_mev=25.0)
        return spec.measure_map(q_mag, w_loss, pol_in="sigma", pol_out="unpolarized", geometries=geoms)

    sens = quantify_rixs_sensitivity(
        eval_ab_initio,
        base_params={"j_scale": 1.0, "zeta_3d_ev": 0.08},
        param_uncertainties={"j_scale": 0.15, "zeta_3d_ev": 0.02},
    )
    assert np.all(sens.peak_energy_band_mev[1] >= sens.peak_energy_band_mev[0])
    assert np.all(sens.jacobian_peak_energy["j_scale"] > 0.0)

    # Compare against fitted Lu et al. 2021 model
    ham_fit_p = ns.SpinHamiltonian.from_parameters(
        mat_prim, {"J_parallel": 63.6, "J2": -10.3, "J_perp": 0.0, "r_max": 5.8},
        data_category="published_experiment",
    )
    ham_fit_m = ham_fit_p.to_magnetic_supercell(sc_mat)
    gs_fit = ns.neel_state(ham_fit_m, (1, 1, 1), axis=(1.0, 0.0, 0.0))[0, 0, 0]
    resp_fit = CollectiveResponse.from_lswt(LSWTSolver(ham_fit_m, gs_fit).solve(q_mag), ham_fit_m.material)
    op_fit = ScatteringOperator(AtomicRIXSModel.ni_l3_d9(), n_sublattices=ham_fit_m.n_sub)
    fit_spec = VirtualSpectrometer(op_fit, resp_fit, ham_fit_m.material, 853.0, 150.0, 25.0).measure_map(
        q_mag, w_loss, pol_in="sigma", pol_out="unpolarized", geometries=geoms
    )
    cmp = compare_ab_initio_vs_fitted(sens.baseline_spectrum, fit_spec)
    assert cmp["ab_initio_source"] == "ab_initio"
    assert cmp["fitted_source"] == "fitted_model"
    assert cmp["max_abs_peak_energy_diff_mev"] > 20.0  # ab-initio (~30 meV J1) < fitted (63.6 meV J1)
