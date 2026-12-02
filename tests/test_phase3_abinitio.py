"""Tests for Phase 3: Full ab-initio workflows, EDRIXS interface, coupling, Phonopy, and altermagnetism."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import nickelsim as ns
from nickelsim.electronic import (
    AbInitioCouplingTable,
    AbInitioPipeline,
    AbInitioWorkflowConfig,
    BirchMurnaghanEOS,
    HarrisonSuperexchangeModel,
    MissingMicroscopicParameterError,
    PhononBandResult,
    PressureStrainWorkflow,
    SlurmConfig,
    Wannier90Hamiltonian,
    apply_epitaxial_biaxial_strain,
    bond_geometry_with_bridging_oxygen,
    compute_harmonic_phonons_from_force_constants,
    generate_phonopy_supercell_inputs,
    generate_pw2wannier90_input,
    generate_qe_nscf_input,
    generate_qe_vc_relax_input,
    generate_wannier90_win,
    parse_phonopy_band_yaml,
    parse_phonopy_thermal_yaml,
    parse_qe_scf_output,
    parse_qe_vc_relax_output,
    parse_tb2j_exchange,
)
from nickelsim.hamiltonian import ExchangeBond, SpinHamiltonian, relax_ground_state
from nickelsim.phase import PhaseDiagramEngine
from nickelsim.rixs import (
    HAS_EDRIXS,
    AtomicRIXSModel,
    EDRIXSConfig,
    RIXSGeometry,
    build_edrixs_hopping_matrix,
    edrixs_config_from_atomic_model,
    edrixs_config_from_wannier,
    export_edrixs_inputs,
    parse_edrixs_output,
    run_edrixs_spectrum,
)
from nickelsim.spectroscopy import LSWTSolver, altermagnetic_magnon_chirality
from nickelsim.structure import (
    Material,
    Site,
    alpha_fe2o3,
    chain_1d,
    eual4,
    la2cuo4,
    la3ni2o7,
    la4ni3o10,
    ndnio2,
    prnio2,
    smnio2,
)


def test_all_eight_target_material_presets() -> None:
    presets = [
        (la2cuo4(), "Cu", 2),
        (ndnio2(), "Ni", 1),
        (prnio2(), "Ni", 1),
        (smnio2(), "Ni", 1),
        (la3ni2o7(), "Ni", 4),
        (la4ni3o10(), "Ni", 6),
        (alpha_fe2o3(), "Fe", 4),
        (eual4(), "Eu", 2),
    ]
    for mat, mag_species, expected_n_mag in presets:
        assert mat.n_magnetic == expected_n_mag
        assert all(s.species == mag_species for s in mat.magnetic_sites)
        assert mat.volume > 20.0
        assert mat.metadata["data_category"] == "published_experiment"


def test_qe_vc_relax_nscf_and_wannier_dos(tmp_path: Path) -> None:
    mat = ndnio2()
    pseudo = {"Ni": "Ni.upf", "Nd": "Nd.upf", "O": "O.upf"}
    vc_in = generate_qe_vc_relax_input(
        mat, prefix="ndnio2", pseudopotentials=pseudo, press_gpa=12.5, kgrid=(6, 6, 6)
    )
    assert "calculation = 'vc-relax'" in vc_in
    assert "press = 125.0000" in vc_in

    nscf_in = generate_qe_nscf_input(mat, prefix="ndnio2", pseudopotentials=pseudo, kgrid=(2, 2, 2), nbnd=16)
    assert "calculation = 'nscf'" in nscf_in
    assert "nosym = .true." in nscf_in
    assert "K_POINTS crystal\n8\n" in nscf_in

    pw2w = generate_pw2wannier90_input("ndnio2", "ndnio2", spin_component="up")
    assert "spin_component = 'up'" in pw2w

    win = generate_wannier90_win(
        mat,
        seedname="ndnio2",
        num_wann=2,
        num_bands=12,
        projections=["Ni:dx2-y2;dz2"],
        mp_grid=(2, 2, 2),
    )
    assert "num_wann = 2" in win
    assert "mp_grid = 2 2 2" in win
    assert "Ni:dx2-y2;dz2" in win

    # vc-relax output round-trip
    vc_out = tmp_path / "vc_relax.out"
    vc_out.write_text(
        "\n".join(
            [
                "     celldm(1) =   7.4000",
                "     bfgs converged in  5 scf cycles and  6 bfgs steps",
                "     Final enthalpy =   -210.50000000 Ry",
                "!    total energy              =    -210.80000000 Ry",
                "     P=   125.00",
                "CELL_PARAMETERS (angstrom)",
                "   3.8200000000   0.0000000000   0.0000000000",
                "   0.0000000000   3.8200000000   0.0000000000",
                "   0.0000000000   0.0000000000   3.1800000000",
                "ATOMIC_POSITIONS (crystal)",
                "Ni  0.00000000  0.00000000  0.00000000",
                "Nd  0.50000000  0.50000000  0.50000000",
                "O   0.50000000  0.00000000  0.00000000",
                "O   0.00000000  0.50000000  0.00000000",
                "     JOB DONE.",
            ]
        ),
        encoding="utf-8",
    )
    parsed = parse_qe_vc_relax_output(vc_out, template_material=mat)
    assert parsed["converged"] is True
    assert np.isclose(parsed["pressure_gpa"], 12.5, atol=1e-6)
    rel = parsed["relaxed_material"]
    assert isinstance(rel, Material)
    assert np.isclose(rel.lattice[0, 0], 3.82, atol=1e-8)
    assert rel.metadata["data_category"] == "dft_computed"
    assert rel.n_magnetic == 1

    # Wannier90 1-orbital tight-binding DOS normalization: H(k) = -2t (cos 2pi kx + cos 2pi ky)
    r_vecs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=int)
    degen = np.ones(5, dtype=int)
    h_r = np.zeros((5, 1, 1), dtype=np.complex128)
    h_r[1:, 0, 0] = -0.4  # t = 0.4 eV -> bandwidth [-1.6, 1.6] eV
    hr = Wannier90Hamiltonian(num_wann=1, r_vectors=r_vecs, degeneracies=degen, h_r=h_r, orbital_labels=("dx2-y2",))
    e_grid = np.linspace(-2.5, 2.5, 501)
    dos_out = hr.dos(e_grid, kgrid=(24, 24, 1), sigma_ev=0.08)
    integral = float(np.trapezoid(dos_out["dos_total"], e_grid) if hasattr(np, "trapezoid") else 0.0)
    if integral == 0.0:
        from scipy.integrate import trapezoid

        integral = float(trapezoid(dos_out["dos_total"], e_grid))
    assert np.isclose(integral, 1.0, atol=1e-2)
    assert np.isclose(dos_out["pdos"].sum(), dos_out["dos_total"].sum(), rtol=1e-6)


def test_phonopy_analytical_1d_chain_stability_and_yaml(tmp_path: Path) -> None:
    # Exact 1D harmonic monatomic chain along a with spring constant K = 2.0 eV/A^2
    c1d = chain_1d(a=4.0, spin=1.0)
    k_spring = 2.0
    mass = 58.693
    r_vecs = np.array([[-1, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=int)
    phi = np.zeros((3, 1, 1, 3, 3), dtype=np.float64)
    # Only x-axis coupled with K; y,z uncoupled -> zero modes unless weak transverse spring
    phi[0, 0, 0, 0, 0] = -k_spring
    phi[2, 0, 0, 0, 0] = -k_spring
    phi[1, 0, 0, 0, 0] = 2.0 * k_spring
    # Add small transverse optical stabilization to isolate longitudinal branch
    phi[1, 0, 0, 1, 1] = 0.05
    phi[1, 0, 0, 2, 2] = 0.05

    q_pts = np.column_stack([np.linspace(0.0, 0.5, 21), np.zeros((21, 2))])
    res = compute_harmonic_phonons_from_force_constants(c1d, phi, r_vecs, q_pts, masses_amu=[mass])
    exact_thz = 15.633302 * 2.0 * np.sqrt(k_spring / mass) * np.abs(np.sin(np.pi * q_pts[:, 0]))
    lon_thz = np.max(res.frequencies_thz, axis=1)
    # Match longitudinal branch (at q near 0 transverse is flat at ~0.456 THz, so take the sin branch matching highest above crossing)
    mask_hi = q_pts[:, 0] > 0.1
    assert np.max(np.abs(lon_thz[mask_hi] - exact_thz[mask_hi])) < 1e-10
    assert np.isclose(res.frequencies_thz[0, 0], 0.0, atol=1e-10)  # Acoustic sum rule
    assert res.stability_report(imaginary_tol_thz=0.05).is_stable is True

    # Negative (soft) eigenvalue triggers dynamical instability report
    phi_bad = phi.copy()
    phi_bad[1, 0, 0, 0, 0] = -0.2
    res_bad = compute_harmonic_phonons_from_force_constants(c1d, phi_bad, r_vecs, q_pts, masses_amu=[mass])
    rep_bad = res_bad.stability_report(imaginary_tol_thz=0.1)
    assert rep_bad.is_stable is False
    assert rep_bad.min_frequency_thz < -0.5

    # Displaced supercell inputs + band.yaml / thermal_properties.yaml parsing
    sc_dir = tmp_path / "ph_sc"
    recs = generate_phonopy_supercell_inputs(
        ndnio2(),
        supercell_matrix=(2, 2, 1),
        workdir=sc_dir,
        pseudopotentials={"Ni": "Ni.upf", "Nd": "Nd.upf", "O": "O.upf"},
        kgrid=(2, 2, 2),
    )
    assert len(recs) >= 1
    assert (sc_dir / "phonopy_manifest.json").exists()

    band_yaml = tmp_path / "band.yaml"
    band_yaml.write_text(
        "\n".join(
            [
                "nqpoint: 2",
                "phonon:",
                "- q-position: [0.0, 0.0, 0.0]",
                "  distance: 0.0",
                "  label: Gamma",
                "  band:",
                "  - frequency: 0.000",
                "  - frequency: 5.100",
                "- q-position: [0.5, 0.0, 0.0]",
                "  distance: 0.801",
                "  label: X",
                "  band:",
                "  - frequency: -0.600",
                "  - frequency: 6.200",
            ]
        ),
        encoding="utf-8",
    )
    pb = parse_phonopy_band_yaml(band_yaml)
    assert isinstance(pb, PhononBandResult)
    assert pb.stability_report(imaginary_tol_thz=0.1).is_stable is False
    assert pb.labels == [(0, "Gamma"), (1, "X")]

    therm_yaml = tmp_path / "thermal_properties.yaml"
    therm_yaml.write_text(
        "\n".join(
            [
                "thermal_properties:",
                "- temperature: 100.0",
                "  free_energy: 12.3",
                "  entropy: 24.5",
                "  heat_capacity: 18.2",
                "- temperature: 300.0",
                "  free_energy: 5.4",
                "  entropy: 52.1",
                "  heat_capacity: 44.0",
            ]
        ),
        encoding="utf-8",
    )
    th = parse_phonopy_thermal_yaml(therm_yaml)
    assert np.allclose(th["temperatures_k"], [100.0, 300.0])
    assert np.allclose(th["heat_capacity_j_k_mol"], [18.2, 44.0])


def test_ab_initio_pipeline_roundtrip(tmp_path: Path) -> None:
    mat = ndnio2()
    cfg = AbInitioWorkflowConfig(
        prefix="ndnio2",
        pseudopotentials={"Ni": "Ni.upf", "Nd": "Nd.upf", "O": "O.upf"},
        num_wann=1,
        num_bands=12,
        projections=["Ni:dx2-y2"],
        scf_kgrid=(4, 4, 4),
        nscf_kgrid=(2, 2, 2),
        run_vc_relax=True,
        press_gpa=10.0,
        run_phonopy=True,
        phonopy_supercell=(1, 1, 1),
        slurm=SlurmConfig(job_name="nd_test", account="tkcastrosim"),
    )
    pipe = AbInitioPipeline(mat, cfg)
    files = pipe.prepare_workdir(tmp_path)
    assert files["vc_relax_in"].exists()
    assert files["scf_in"].exists()
    assert files["nscf_in"].exists()
    assert files["wannier_win"].exists()
    assert files["pw2wan_in"].exists()
    assert files["tb2j_sh"].exists()
    assert files["submit_slurm_sh"].exists()
    assert "sbatch" in files["submit_slurm_sh"].read_text(encoding="utf-8").lower()

    # Populate synthetic completed TB2J JSON + SCF output and reload
    (tmp_path / "02_scf" / "scf.out").write_text(
        "     convergence has been achieved in  11 iterations\n"
        "!    total energy              =    -210.12340000 Ry\n"
        "     the Fermi energy is     9.2100 ev\n",
        encoding="utf-8",
    )
    (tmp_path / "05_tb2j" / "exchange.json").write_text(
        json.dumps(
            {
                "spin_convention": "unit_vector",
                "summation_convention": "double_count",
                "bonds": [
                    {"sub_a": "Ni1", "sub_b": "Ni1", "dR": [1, 0, 0], "J_iso_mev": -8.0, "distance": 3.92},
                    {"sub_a": "Ni1", "sub_b": "Ni1", "dR": [0, 1, 0], "J_iso_mev": -8.0, "distance": 3.92},
                ],
            }
        ),
        encoding="utf-8",
    )
    res = pipe.load_results(tmp_path, site_label_to_sublattice={"Ni1": 0})
    assert res.scf_info is not None and res.scf_info["converged"] is True
    assert res.spin_hamiltonian is not None
    # J_NS = -(2 / 0.25) * (-8.0) = +64.0 meV
    assert np.isclose(res.spin_hamiltonian.bonds[0].matrix[0, 0], 64.0, atol=1e-10)
    assert res.spin_hamiltonian.metadata["data_category"] == "dft_computed"
    assert res.metadata["parameter_source"] == "ab_initio"


def test_edrixs_interface_config_export_and_parse(tmp_path: Path) -> None:
    atomic = AtomicRIXSModel(
        configuration="3d9",
        crystal_field_ev=np.diag([1.2, 2.0, 2.0, 0.0, 1.8]),
        zeta_3d_ev=0.08,
        zeta_2p_ev=11.5,
        edge_energy_ev=853.0,
        gamma_ev=0.3,
        data_category="published_experiment",
        parameter_source="fitted_model",
    )
    slater = {
        "F0_dd": 5.0,
        "F2_dd": 8.0,
        "F4_dd": 5.0,
        "F0_dp": 6.0,
        "F2_dp": 4.8,
        "G1_dp": 3.5,
        "G3_dp": 2.0,
    }
    with pytest.raises(MissingMicroscopicParameterError):
        edrixs_config_from_atomic_model(atomic, [853.0], np.linspace(-0.2, 3.0, 65), slater_params=None)

    cfg = edrixs_config_from_atomic_model(
        atomic,
        ominc_ev=np.array([853.0]),
        eloss_ev=np.linspace(-0.2, 3.0, 65),
        slater_params=slater,
        delta_ct_ev=4.0,
        t_pd_ev=1.1,
    )
    assert isinstance(cfg, EDRIXSConfig)
    h20 = build_edrixs_hopping_matrix(cfg)
    assert h20.shape == (20, 20)
    assert np.allclose(h20, h20.conj().T, atol=1e-12)

    # Wannier90 -> EDRIXS bridge preserves explicit parameter requirement
    r_vecs = np.array([[0, 0, 0]], dtype=int)
    h_r = np.zeros((1, 5, 5), dtype=np.complex128)
    h_r[0] = np.diag([-1.2, -2.0, -2.0, 0.0, -1.8])
    hr = Wannier90Hamiltonian(
        num_wann=5,
        r_vectors=r_vecs,
        degeneracies=np.ones(1, dtype=int),
        h_r=h_r,
        orbital_labels=("dz2", "dxz", "dyz", "dx2-y2", "dxy"),
    )
    cfg_w = edrixs_config_from_wannier(
        hr,
        n_electrons=9,
        slater_params=slater,
        zeta_3d_ev=0.08,
        zeta_2p_ev=11.5,
        edge_energy_ev=853.0,
        gamma_ev=0.3,
        ominc_ev=[853.0],
        eloss_ev=np.linspace(0.0, 2.5, 51),
    )
    assert cfg_w.data_category == "dft_computed"
    assert cfg_w.parameter_source == "ab_initio"

    geom = RIXSGeometry(omega_in_ev=853.0, two_theta_deg=90.0, theta_deg=45.0)
    exported = export_edrixs_inputs(cfg, tmp_path / "edrixs_case", geometry=geom)
    assert exported["config"].exists()
    assert exported["hopping"].exists()
    assert exported["driver"].exists()

    # Round-trip output parser from .npz
    out_npz = tmp_path / "edrixs_output.npz"
    eloss = np.linspace(0.0, 2.0, 41)
    inten = np.exp(-((eloss - 0.35) / 0.1) ** 2)[None, :]
    np.savez(out_npz, ominc_ev=np.array([853.0]), eloss_ev=eloss, intensity=inten)
    spec = parse_edrixs_output(out_npz, geometry=geom, config=cfg)
    assert spec.omega_loss_mev.shape == (41,)
    assert np.isclose(spec.omega_loss_mev[-1], 2000.0)
    assert "full_kramers_heisenberg_edrixs" in spec.metadata["approximations"]

    if not HAS_EDRIXS:
        with pytest.raises(ImportError, match="edrixs"):
            run_edrixs_spectrum(cfg, geometry=geom, workdir=tmp_path)


@pytest.mark.skipif(not HAS_EDRIXS, reason="Optional external `edrixs` package not installed")
def test_live_edrixs_execution_matches_atomic_eigenvalues(tmp_path: Path) -> None:
    atomic = AtomicRIXSModel(
        configuration="3d9",
        crystal_field_ev=np.diag([1.8024, 1.5408, 1.5408, 0.0, 1.4654]),
        zeta_3d_ev=0.08,
        zeta_2p_ev=11.5,
        edge_energy_ev=853.0,
        gamma_ev=0.30,
        data_category="dft_computed",
        parameter_source="ab_initio",
    )
    slater = {
        "F0_dd": 5.0,
        "F2_dd": 8.0,
        "F4_dd": 5.0,
        "F0_dp": 6.0,
        "F2_dp": 4.8,
        "G1_dp": 3.5,
        "G3_dp": 2.0,
    }
    eloss = np.linspace(-0.1, 2.5, 131)
    cfg = edrixs_config_from_atomic_model(
        atomic,
        ominc_ev=np.array([853.0]),
        eloss_ev=eloss,
        slater_params=slater,
        pol_in="pi",
        pol_out="all",
        resolution_fwhm_mev=40.0,
    )
    geom = RIXSGeometry(omega_in_ev=853.0, two_theta_deg=150.0, theta_deg=20.0)
    res = run_edrixs_spectrum(cfg, geometry=geom, workdir=tmp_path / "live_edrixs")
    assert np.allclose(res.eigenvalues_initial_ev, atomic.evals_init_ev, atol=1e-5)
    assert np.max(res.spectrum.intensity) > 0.0
    assert np.all(np.isfinite(res.spectrum.intensity))


def test_real_qe_afm_species_forces_and_tb2j_v09_parser(tmp_path: Path) -> None:
    base = ndnio2()
    sc = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=int)
    mat_afm = base.make_supercell(sc)
    idx = 0
    for s in mat_afm.sites:
        if s.species == "Ni":
            idx += 1
            s.label = f"Ni{idx}"

    pseudo = {"Ni": "Ni.upf", "Nd": "Nd.upf", "O": "O.upf"}
    scf_txt = ns.electronic.generate_qe_scf_input(
        mat_afm,
        prefix="nd_afm",
        pseudopotentials=pseudo,
        hubbard_u={"Ni-3d": 5.0},
        spin_polarized=True,
        starting_magnetization={"Ni1": 0.6, "Ni2": -0.6, "Nd": 0.0, "O": 0.0},
        outdir="../tmp",
        pseudo_dir="../pseudo",
    )
    assert "ntyp = 4" in scf_txt
    assert "Ni1  " in scf_txt and "Ni2  " in scf_txt
    assert "U Ni1-3d 5.0000" in scf_txt
    assert "U Ni2-3d 5.0000" in scf_txt

    cfg = AbInitioWorkflowConfig(
        prefix="nd_afm",
        pseudopotentials=pseudo,
        num_wann=32,
        num_bands=90,
        projections=["Ni:d", "Nd:d", "O:p"],
        scf_kgrid=(6, 6, 6),
        nscf_kgrid=(4, 4, 4),
        exclude_bands="1-20",
        spin_polarized=True,
    )
    created = AbInitioPipeline(mat_afm, cfg).prepare_workdir(tmp_path / "wf")
    assert created["poscar"].exists()
    assert created["wannier_win_dn"].exists()
    assert "num_bands = 70" in created["wannier_win"].read_text(encoding="utf-8")
    assert "--posfile ../POSCAR" in created["tb2j_sh"].read_text(encoding="utf-8")

    # Force parsing check
    out_p = tmp_path / "scf.out"
    out_p.write_text(
        "     number of atoms/cell      =            2\n"
        "     atom    1 type  1   force =     0.01234500   -0.00100000    0.00000000\n"
        "     atom    2 type  2   force =    -0.01234500    0.00100000    0.00000000\n"
        "!    total energy              =   -2024.01668375 Ry\n"
        "     the Fermi energy is    13.7195 ev\n"
        "     convergence has been achieved in  20 iterations\n",
        encoding="utf-8",
    )
    parsed_scf = parse_qe_scf_output(out_p)
    assert parsed_scf["forces_ry_bohr"] is not None
    assert np.allclose(parsed_scf["forces_ry_bohr"][0], [0.012345, -0.001, 0.0])

    # Verbatim TB2J v0.9.22 exchange.out excerpt with vector + J_iso + Combined J tensor + DMI + J_ani
    tb_p = tmp_path / "exchange_v09.out"
    tb_p.write_text(
        "Exchange: \n"
        "    i      j          R        J_iso(meV)          vector          distance(A) \n"
        "----------------------------------------------------------------------------------------\n"
        "   Ni1   Ni2   (  0,   0,   0) -5.5854   ( 0.000, -3.920,  0.000)  3.920 \n"
        "J_iso: -5.5854 \n"
        "[Testing!] DMI: ( 0.1200 -0.0500  0.0000)\n"
        "[Testing!]J_ani:\n"
        "[[ 0.100  0.000  0.000]\n"
        " [ 0.000 -0.100  0.000]\n"
        " [ 0.000  0.000  0.000]]\n"
        "Combined J tensor (meV) [J = Jiso*I + DMI_antisymmetric + Jani_symmetric]:\n"
        "[[-5.485  0.     0.05 ]\n"
        " [ 0.    -5.685  0.12 ]\n"
        " [-0.05  -0.12  -5.585]]\n"
        "----------------------------------------------------------------------------------------\n"
        "   Ni2   Ni1   (  0,   0,   0) -5.5854   ( 0.000,  3.920,  0.000)  3.920 \n"
        "J_iso: -5.5854 \n"
        "Combined J tensor (meV) [J = Jiso*I + DMI_antisymmetric + Jani_symmetric]:\n"
        "[[-5.585  0.     0.   ]\n"
        " [ 0.    -5.585  0.   ]\n"
        " [ 0.     0.    -5.585]]\n",
        encoding="utf-8",
    )
    tb = parse_tb2j_exchange(tb_p, site_label_to_sublattice={"Ni1": 0, "Ni2": 1})
    assert len(tb.bonds) == 2
    assert np.isclose(tb.bonds[0].j_iso_mev, -5.5854)
    assert np.isclose(tb.bonds[0].distance_ang, 3.920)
    assert np.allclose(tb.bonds[0].dmi_mev, [0.12, -0.05, 0.0])
    assert np.allclose(tb.bonds[0].j_ani_mev, np.diag([0.1, -0.1, 0.0]))


def test_eos_strain_coupling_and_phase_diagram() -> None:
    bilayer = la3ni2o7()
    eos = BirchMurnaghanEOS(v0_ang3=bilayer.volume, b0_gpa=140.0, b0_prime=4.2)
    for p_target in (0.0, 10.0, 25.0, 40.0):
        v_p = eos.volume_at_pressure(p_target)
        assert abs(eos.pressure_gpa(v_p) - p_target) < 1e-9

    strained = apply_epitaxial_biaxial_strain(bilayer, inplane_strain=-0.02, poisson_ratio=0.25)
    # ezz = -(2*0.25 / 0.75) * (-0.02) = +0.0133333...
    expected_c = bilayer.lattice[2, 2] * (1.0 + 0.04 / 3.0)
    assert np.isclose(strained.lattice[2, 2], expected_c, rtol=1e-10)

    # Check M-O-M angle extraction on La3Ni2O7 c-axis apical oxygen bridge
    bond_perp = ExchangeBond(sub_a=0, sub_b=1, dR=(0, 0, 0), matrix=np.eye(3), label="J_perp")
    geom_info = bond_geometry_with_bridging_oxygen(bilayer, bond_perp, bridging_species="O", max_mo_dist=2.5)
    assert geom_info["bridging_label"] is not None
    assert geom_info["angle_deg"] > 160.0

    # AbInitioCouplingTable interpolation + out-of-range check + Harrison calibration
    sq0 = ns.structure.square_lattice_2d(a=3.90, spin=0.5, magnetic_cell="sqrt2")
    sq1 = sq0.apply_strain((-0.03, -0.03, -0.02))
    h0 = SpinHamiltonian.heisenberg_square(J1=100.0, spin=0.5, Kz=-5.0, magnetic_cell="sqrt2")
    # Build matching compressed Hamiltonian scaled by exact (3.90 / (3.90*0.97))^10
    ratio = (1.0 / 0.97) ** 10
    h1 = SpinHamiltonian(
        material=sq1,
        bonds=[ExchangeBond(b.sub_a, b.sub_b, b.dR, ratio * b.matrix, label=b.label) for b in h0.bonds],
        anisotropy=h0.anisotropy,
        data_category="dft_computed",
    )
    table = AbInitioCouplingTable(
        parameter_name="pressure_gpa",
        control_values=np.array([0.0, 20.0]),
        materials=[sq0, sq1],
        hamiltonians=[h0, h1],
    )
    with pytest.raises(ValueError, match="outside tabulated"):
        table.hamiltonian_at(25.0)
    h_mid = table.hamiltonian_at(10.0)
    assert np.isclose(h_mid.bonds[0].matrix[0, 0], 0.5 * (100.0 + 100.0 * ratio), rtol=1e-10)
    assert h_mid.metadata["data_category"] == "dft_computed"

    harrison = HarrisonSuperexchangeModel.calibrate_from_ab_initio_table(table, use_angle_cos2=False)
    assert np.isclose(float(harrison.exponent_n), 10.0, atol=1e-4)

    wf = PressureStrainWorkflow(
        mode="pressure",
        eos=BirchMurnaghanEOS(v0_ang3=sq0.volume, b0_gpa=150.0, b0_prime=4.0),
        harrison_model=HarrisonSuperexchangeModel(
            material_ref=sq0, base_hamiltonian=h0, exponent_n=10.0, use_angle_cos2=False
        ),
    )
    builder = wf.hamiltonian_builder()
    assert builder(20.0).bonds[0].matrix[0, 0] > builder(0.0).bonds[0].matrix[0, 0]

    # Small PhaseDiagramEngine run driven by PressureStrainWorkflow
    pd_engine = PhaseDiagramEngine(
        hamiltonian_builder=builder,
        supercell_size=(6, 6, 1),
        spin_type="heisenberg",
        seed=7,
    )
    temps_K = np.linspace(150.0, 450.0, 7)
    pd = pd_engine.scan_2d(
        param_name="Pressure (GPa)",
        param_values=np.array([0.0, 25.0]),
        temperatures_K=temps_K,
        n_therm=150,
        n_measure=300,
    )
    assert pd.boundaries[1].tc_K >= pd.boundaries[0].tc_K


def test_altermagnetic_magnon_chirality_and_alpha_fe2o3() -> None:
    # 2-sublattice checkerboard square lattice in crystal (a, a) axes:
    # Site 0 (A) at (0,0,0), Site 1 (B) at (0.5,0.5,0)
    lat = np.diag([4.0, 4.0, 12.0])
    sites = [
        Site("M", np.array([0.0, 0.0, 0.0]), spin=1.0, magnetic=True, label="M_A"),
        Site("M", np.array([0.5, 0.5, 0.0]), spin=1.0, magnetic=True, label="M_B"),
    ]
    mat = Material(lattice=lat, sites=sites, name="DWave_Altermagnet", metadata={"data_category": "analytical_benchmark"})
    gs = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])

    def build_model(jx_intra: float, jy_intra: float) -> SpinHamiltonian:
        j_ab = 10.0 * np.eye(3)
        bonds = [
            ExchangeBond(0, 1, (0, 0, 0), j_ab, label="J_AB"),
            ExchangeBond(0, 1, (-1, 0, 0), j_ab, label="J_AB"),
            ExchangeBond(0, 1, (0, -1, 0), j_ab, label="J_AB"),
            ExchangeBond(0, 1, (-1, -1, 0), j_ab, label="J_AB"),
            # Intra-sublattice d_{x^2-y^2} bonds (swapped x <-> y on B sublattice)
            ExchangeBond(0, 0, (1, 0, 0), jx_intra * np.eye(3), label="J_x_A"),
            ExchangeBond(0, 0, (0, 1, 0), jy_intra * np.eye(3), label="J_y_A"),
            ExchangeBond(1, 1, (1, 0, 0), jy_intra * np.eye(3), label="J_x_B"),
            ExchangeBond(1, 1, (0, 1, 0), jx_intra * np.eye(3), label="J_y_B"),
        ]
        # Small easy-axis Kz for stability
        ani = np.diag([0.0, 0.0, -0.2])
        return SpinHamiltonian(mat, bonds=bonds, anisotropy=ani, data_category="analytical_benchmark")

    q_grid = np.array(
        [
            [0.25, 0.00, 0.0],  # along x: (kx, ky)
            [0.00, 0.25, 0.0],  # along y: (ky, kx)
            [0.20, 0.10, 0.0],
            [0.10, 0.20, 0.0],
            [0.25, 0.25, 0.0],  # nodal line kx == ky
        ]
    )

    # 1. Conventional isotropic Neel AFM (Jx == Jy) has ZERO magnon chiral splitting everywhere
    res_neel = LSWTSolver(build_model(-2.0, -2.0), ground_state_sublattices=gs).solve(q_grid)
    ch_neel = altermagnetic_magnon_chirality(res_neel)
    assert ch_neel["max_abs_splitting_mev"] < 1e-8

    # 2. d-wave altermagnet (Jx != Jy) exhibits exact Delta_w(kx, ky) = -Delta_w(ky, kx)
    res_am = LSWTSolver(build_model(-3.0, -0.5), ground_state_sublattices=gs).solve(q_grid)
    ch_am = altermagnetic_magnon_chirality(res_am)
    split = ch_am["chiral_splitting_mev"]
    assert abs(split[0]) > 2.0
    assert np.isclose(split[0], -split[1], rtol=1e-6, atol=1e-6)
    assert np.isclose(split[2], -split[3], rtol=1e-6, atol=1e-6)
    assert abs(split[4]) < 1e-8  # Nodal plane kx == ky

    # 3. alpha-Fe2O3 corundum altermagnetic model exhibits non-zero magnon splitting
    hem = alpha_fe2o3()
    # Magnetic ground state (+, -, -, +) along z for the 4 Fe sublattices
    gs_hem = np.array([[0.0, 0.0, 2.5], [0.0, 0.0, -2.5], [0.0, 0.0, -2.5], [0.0, 0.0, 2.5]])
    hem_bonds = [
        ExchangeBond(0, 1, (0, 0, 0), 8.0 * np.eye(3), label="J_AB_12"),
        ExchangeBond(2, 3, (0, 0, 1), 8.0 * np.eye(3), label="J_AB_34"),
        ExchangeBond(0, 2, (0, 0, 0), 4.0 * np.eye(3), label="J_AB_13"),
        ExchangeBond(1, 3, (0, 0, 0), 4.0 * np.eye(3), label="J_AB_24"),
        # C3/hexagonal symmetry-breaking altermagnetic intra-sublattice pair (A vs B reversed)
        ExchangeBond(0, 0, (1, 0, 0), -1.2 * np.eye(3), label="J_alt_A1"),
        ExchangeBond(3, 3, (1, 0, 0), -1.2 * np.eye(3), label="J_alt_A2"),
        ExchangeBond(1, 1, (0, 1, 0), -1.2 * np.eye(3), label="J_alt_B1"),
        ExchangeBond(2, 2, (0, 1, 0), -1.2 * np.eye(3), label="J_alt_B2"),
    ]
    hem_ham = SpinHamiltonian(
        hem,
        bonds=hem_bonds,
        anisotropy=np.diag([0.0, 0.0, -0.5]),
        data_category="synthetic",
        reference="Synthetic corundum altermagnetic test Hamiltonian on alpha-Fe2O3 cell",
    )
    # Verify stability via relax_ground_state tolerance check and solve LSWT
    gs_rel, _ = relax_ground_state(hem_ham, gs_hem[None, None, None, :, :], max_steps=5)
    q_hem = np.array([[0.25, 0.0, 0.0], [0.0, 0.25, 0.0], [0.15, 0.15, 0.0]])
    res_hem = LSWTSolver(hem_ham, ground_state_sublattices=gs_rel[0, 0, 0]).solve(q_hem)
    ch_hem = altermagnetic_magnon_chirality(res_hem)
    assert ch_hem["max_abs_splitting_mev"] > 1.0
    assert np.isclose(ch_hem["chiral_splitting_mev"][0], -ch_hem["chiral_splitting_mev"][1], atol=1e-6)
