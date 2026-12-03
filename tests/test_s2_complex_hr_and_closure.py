"""Wave 2 S2 (#11) tests: complex H(R) forwarding, gauge/SO(3) invariance, QE ph.x/dynmat.x, cRPA, and NdNiO2 audit."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pytest

from mattercu.contracts import (
    ChannelConfig,
    GeometryConfig,
    InstrumentConfig,
    ParameterSpec,
    PredictionConfig,
    UncertaintyConfig,
)
from mattercu.contracts.geometry import RIXSGeometry
from mattercu.electronic import (
    SlurmConfig,
    Wannier90Hamiltonian,
    audit_ndnio2_chpc_archive,
    extract_dp_cluster_parameters_from_wannier,
    generate_qe_dynmat_input,
    generate_qe_ph_input,
    parse_crpa_uj,
    parse_qe_dynmat_output,
    parse_qe_ph_output,
    write_wannier90_hr,
    assemble_ab_initio_rixs_parameters,
)
from mattercu.electronic.phonopy_io import EV_A2_AMU_TO_THZ
from mattercu.electronic.qe import CM1_TO_THZ, RY_TO_EV, THZ_TO_MEV
from mattercu.quantum import (
    D_ORBITALS,
    Ni2O11ClusterConfig,
    Ni2O11ClusterModel,
    NiOClusterRIXSModel,
    build_ni2o11_config_from_parameters,
    wigner_d_real_d_orbitals,
    wigner_d_real_p_orbitals,
)
from mattercu.quantum.matrix_free_fock import MatrixFreeKrylovRIXSSolver
from mattercu.rixs import UnifiedRIXSPredictor


def _random_complex_hermitian(rng: np.random.Generator, n: int, scale: float = 0.5) -> np.ndarray:
    a = scale * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    return 0.5 * (a + a.conj().T)


def _random_unitary(rng: np.random.Generator, n: int) -> np.ndarray:
    z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, _ = np.linalg.qr(z)
    return np.asarray(q, dtype=np.complex128)


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return np.asarray(q, dtype=np.float64)


def test_wannier90_hermiticity_and_basis_transform_invariance() -> None:
    rng = np.random.default_rng(11)
    labels = tuple(D_ORBITALS) + ("L_dz2", "L_dxz", "L_dyz", "L_dx2-y2", "L_dxy")
    r_vecs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=int)
    h0 = _random_complex_hermitian(rng, 10, scale=0.8)
    hx = rng.standard_normal((10, 10)) + 1j * rng.standard_normal((10, 10))
    hy = rng.standard_normal((10, 10)) + 1j * rng.standard_normal((10, 10))
    h_r = np.array([h0, 0.3 * hx, 0.3 * hx.conj().T, 0.25 * hy, 0.25 * hy.conj().T], dtype=np.complex128)
    hr = Wannier90Hamiltonian(
        num_wann=10,
        r_vectors=r_vecs,
        degeneracies=np.ones(5, dtype=int),
        h_r=h_r,
        orbital_labels=labels,
    )
    assert hr.check_hermiticity() < 1e-13

    u = _random_unitary(rng, 10)
    hr_rot = hr.transform_basis(u)
    assert hr_rot.check_hermiticity() < 1e-12

    k_pts = rng.uniform(-0.5, 0.5, size=(12, 3))
    evals_orig = hr.band_energies(k_pts)
    evals_rot = hr_rot.band_energies(k_pts)
    assert np.max(np.abs(evals_orig - evals_rot)) < 1e-12
    u_d = np.eye(10, dtype=complex)
    u_d[:5, :5] = _random_unitary(rng, 5)
    hr_d = hr.transform_basis(u_d)
    np.testing.assert_allclose(hr_d.h_r, u_d.conj().T @ h_r @ u_d, atol=1e-13, rtol=0)
    np.testing.assert_allclose(hr_d.band_energies(k_pts), evals_orig, atol=1e-12, rtol=0)

    unpaired = Wannier90Hamiltonian(10, r_vecs[:2], [1, 2], h_r[:2])
    assert unpaired.check_hermiticity() == np.max(np.abs(h_r[1])) / 2

    extracted = extract_dp_cluster_parameters_from_wannier(
        hr,
        d_orbitals=D_ORBITALS,
        p_orbitals=("L_dz2", "L_dxz", "L_dyz", "L_dx2-y2", "L_dxy"),
    )
    assert extracted["hr_hermiticity_error_ev"] < 1e-13
    assert extracted["cf_hermiticity_error_ev"] < 1e-13
    assert np.max(np.abs(np.imag(extracted["crystal_field_hole_matrix_ev"]))) > 0.05
    assert np.max(np.abs(np.imag(extracted["v_pd_5x5_ev"]))) > 0.05
    assert "1,0,0" in extracted["t_dd_nn_ev"]


@pytest.mark.parametrize("model_type", ["atomic_3d9", "atomic_3d8", "nio6_3d9_ct", "nio6_3d8_ct"])
def test_cluster_complex_gauge_and_so3_invariance(model_type: str) -> None:
    rng = np.random.default_rng(101)
    cf = _random_complex_hermitian(rng, 5, scale=0.4)
    cf -= np.min(np.linalg.eigvalsh(cf)) * np.eye(5)
    v_pd = 0.35 * (rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5)))
    h_lig = _random_complex_hermitian(rng, 5, scale=0.2)
    h_lig -= (np.trace(h_lig).real / 5.0) * np.eye(5)

    kw = dict(
        model_type=model_type,
        zeta_3d_ev=0.083,
        zeta_2p_ev=11.51,
        edge_energy_ev=853.0,
        gamma_ev=0.35,
        zeeman_splitting_ev=0.0,
    )
    m0 = NiOClusterRIXSModel(crystal_field_ev=cf, v_pd_ev=v_pd, ligand_onsite_ev=h_lig, **kw)
    assert np.max(np.abs(m0._H_init - m0._H_init.conj().T)) < 1e-13
    assert np.max(np.abs(m0._H_inter - m0._H_inter.conj().T)) < 1e-13

    om = np.linspace(851.0, 855.0, 9)
    el = np.linspace(-0.1, 3.5, 45)
    eps_in = np.array([0.75, 0.25j, 0.61237244], dtype=np.complex128)
    eps_in /= np.linalg.norm(eps_in)
    eps_out = np.array([-0.2, 0.85, 0.48733972], dtype=np.complex128)
    eps_out /= np.linalg.norm(eps_out)
    x0 = m0.compute_xas(om, eps_in)
    r0 = m0.compute_rixs_2d(om, el, eps_in, eps_out)

    # 1. Full 5x5 complex Wannier orbital basis unitary invariance U_d in U(5)
    u_d = _random_unitary(rng, 5)
    m_ud = NiOClusterRIXSModel(
        crystal_field_ev=u_d.conj().T @ cf @ u_d,
        v_pd_ev=u_d.conj().T @ v_pd,
        ligand_onsite_ev=h_lig,
        orbital_basis_unitary=u_d,
        **kw,
    )
    assert np.max(np.abs(m_ud.evals_init_ev - m0.evals_init_ev)) < 1e-12
    assert np.max(np.abs(m_ud.compute_xas(om, eps_in) - x0)) < 1e-12
    assert np.max(np.abs(m_ud.compute_rixs_2d(om, el, eps_in, eps_out) - r0)) < 1e-11

    # 2. Ligand U_L(5) gauge invariance
    u_l = _random_unitary(rng, 5)
    m_ul = NiOClusterRIXSModel(
        crystal_field_ev=cf,
        v_pd_ev=v_pd @ u_l,
        ligand_onsite_ev=u_l.conj().T @ h_lig @ u_l,
        **kw,
    )
    assert np.max(np.abs(m_ul.evals_init_ev - m0.evals_init_ev)) < 1e-12
    assert np.max(np.abs(m_ul.compute_rixs_2d(om, el, eps_in, eps_out) - r0)) < 1e-11

    # 3. Physical SO(3) local-frame rotation invariance (both via dipole & via explicit Wigner-D)
    rot = _random_so3(rng)
    dd = wigner_d_real_d_orbitals(rot)
    np.testing.assert_allclose(wigner_d_real_p_orbitals(rot), rot, rtol=0, atol=1e-13)
    np.testing.assert_allclose(dd.T @ dd, np.eye(5), rtol=0, atol=1e-13)
    m_loc = NiOClusterRIXSModel(
        crystal_field_ev=cf, v_pd_ev=v_pd, ligand_onsite_ev=h_lig, local_frame_rotation=rot, **kw
    )
    assert np.max(np.abs(m_loc.compute_xas(om, rot @ eps_in) - x0)) < 1e-12
    assert np.max(np.abs(m_loc.compute_rixs_2d(om, el, rot @ eps_in, rot @ eps_out) - r0)) < 1e-12

    m_dd = NiOClusterRIXSModel(
        crystal_field_ev=dd @ cf @ dd.T,
        v_pd_ev=dd @ v_pd @ dd.T,
        ligand_onsite_ev=dd @ h_lig @ dd.T,
        **kw,
    )
    assert np.max(np.abs(m_dd.evals_init_ev - m0.evals_init_ev)) < 1e-12
    assert np.max(np.abs(m_dd.compute_xas(om, rot @ eps_in) - x0)) < 1e-12
    assert np.max(np.abs(m_dd.compute_rixs_2d(om, el, rot @ eps_in, rot @ eps_out) - r0)) < 1e-11

    # 4. MatrixFreeKrylovRIXSSolver preserves complex gauge invariance
    mf_96_0 = MatrixFreeKrylovRIXSSolver.from_cluster_model(m0, max_krylov_steps=96)
    mf_96_ud = MatrixFreeKrylovRIXSSolver.from_cluster_model(m_ud, max_krylov_steps=96)
    assert np.max(np.abs(mf_96_ud.compute_rixs_2d(om, el, eps_in, eps_out) - mf_96_0.compute_rixs_2d(om, el, eps_in, eps_out))) < 1e-11
    mf_full = MatrixFreeKrylovRIXSSolver.from_cluster_model(m_ud, max_krylov_steps=200)
    assert np.max(np.abs(mf_full.compute_rixs_2d(om, el, eps_in, eps_out) - r0)) < 1e-11


def test_ni2o11_complex_matrix_fields_hermiticity_and_ligand_gauge() -> None:
    rng = np.random.default_rng(77)
    eps_d = _random_complex_hermitian(rng, 5, scale=0.2)
    eps_l = _random_complex_hermitian(rng, 5, scale=0.15)
    t_intra = rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5))
    t_inter = 0.3 * (rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5)))
    t_ll = _random_complex_hermitian(rng, 5, scale=0.1)

    cfg0 = Ni2O11ClusterConfig(
        eps_d_matrix_ev=eps_d,
        eps_L_matrix_ev=eps_l,
        t_dL_intra_matrix_ev=t_intra,
        t_dL_inter_matrix_ev=t_inter,
        t_LL_inter_matrix_ev=t_ll,
    )
    h40_0 = Ni2O11ClusterModel(cfg0).build_valence_one_body_real()
    assert h40_0.shape == (40, 40)
    assert np.max(np.abs(h40_0 - h40_0.conj().T)) < 1e-13

    u_l = _random_unitary(rng, 5)
    cfg1 = Ni2O11ClusterConfig(
        eps_d_matrix_ev=eps_d,
        eps_L_matrix_ev=u_l.conj().T @ eps_l @ u_l,
        t_dL_intra_matrix_ev=t_intra @ u_l,
        t_dL_inter_matrix_ev=t_inter @ u_l,
        t_LL_inter_matrix_ev=u_l.conj().T @ t_ll @ u_l,
    )
    h40_1 = Ni2O11ClusterModel(cfg1).build_valence_one_body_real()
    evals0 = np.linalg.eigvalsh(h40_0)
    evals1 = np.linalg.eigvalsh(h40_1)
    assert np.max(np.abs(evals0 - evals1)) < 1e-12

    # Exercise the predictor's strict parameter-to-config path with matrix-only orbital inputs.
    params = {
        key: ParameterSpec(getattr(cfg0, key), "eV")
        for key in ("U_dd_ev", "U_pd_ev", "F2_dd_ev", "F4_dd_ev", "F2_dp_ev", "G1_dp_ev", "G3_dp_ev", "delta_ct_ev")
    }
    for key in ("eps_d_matrix_ev", "eps_L_matrix_ev", "t_dL_intra_matrix_ev", "t_dL_inter_matrix_ev", "t_LL_inter_matrix_ev"):
        mat = getattr(cfg0, key)
        params[key] = ParameterSpec({"real": mat.real.tolist(), "imag": mat.imag.tolist()}, "eV")
    assembled = build_ni2o11_config_from_parameters(params, strict_physics=True)
    np.testing.assert_allclose(Ni2O11ClusterModel(assembled).build_valence_one_body_real(), h40_0, rtol=0, atol=1e-13)


def test_unified_predictor_forwards_complex_hr_and_crpa_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    labels = tuple(D_ORBITALS) + ("L_dz2", "L_dxz", "L_dyz", "L_dx2-y2", "L_dxy")
    h0 = np.zeros((10, 10), dtype=np.complex128)
    cf_el = -np.diag([0.35, 1.45, 1.45, 0.0, 1.30]) + _random_complex_hermitian(rng, 5, scale=0.05)
    h0[:5, :5] = cf_el
    h0[5:, 5:] = -2.5 * np.eye(5) + _random_complex_hermitian(rng, 5, scale=0.05)
    v_pd = np.diag([1.2, 0.7, 0.7, 1.5, 0.7]) + 0.05j * np.ones((5, 5))
    h0[:5, 5:] = v_pd
    h0[5:, :5] = v_pd.conj().T
    h0 = h0.round(8)  # Precision of the written hr.dat fixture.
    hr = Wannier90Hamiltonian(
        num_wann=10,
        r_vectors=np.array([[0, 0, 0]], dtype=int),
        degeneracies=np.array([1], dtype=int),
        h_r=h0[None, :, :],
        orbital_labels=labels,
    )
    hr_path = tmp_path / "wannier90_hr.dat"
    write_wannier90_hr(hr_path, hr)

    crpa_path = tmp_path / "crpa_uj.json"
    crpa_path.write_text(
        json.dumps(
            {
                "F0_dd": 6.0,
                "F2_dd": 9.1,
                "F4_dd": 5.7,
                "F0_dp": 7.0,
                "F2_dp": 5.8,
                "G1_dp": 4.3,
                "G3_dp": 2.5,
                "omega_grid_ev": [0.0, 2.0, 10.0],
                "U_omega_ev": [6.0, 6.2, 7.8],
                "J_omega_ev": [(9.1 + 5.7) / 14, 1.07, 1.15],
                "screening_channels": ["O_2p", "La_5d"],
                "code_name": "RESPACK",
                "double_counting": "FLL",
            }
        ),
        encoding="utf-8",
    )
    crpa_parsed = parse_crpa_uj(crpa_path)
    assert crpa_parsed["omega_grid_ev"] == [0.0, 2.0, 10.0]
    assert crpa_parsed["U_omega_ev"] == [6.0, 6.2, 7.8]
    assert crpa_parsed["J_omega_ev"] == [crpa_parsed["JH_dd_ev"], 1.07, 1.15]
    assert crpa_parsed["static_limit_ev"] == crpa_parsed["F0_dd"] == 6.0
    assert crpa_parsed["screening_channels"] == ["O_2p", "La_5d"]
    assert crpa_parsed["double_counting"] == "FLL"
    assert crpa_parsed["code_name"] == "RESPACK"

    params = assemble_ab_initio_rixs_parameters(
        edge="Ni_L3",
        hr_path=hr_path,
        crpa_path=crpa_path,
        strict_physics=True,
        p_orbitals=("L_dz2", "L_dxz", "L_dyz", "L_dx2-y2", "L_dxy"),
    )
    assert "crystal_field_hole_matrix_ev" in params
    assert "v_pd_matrix_ev" in params
    assert "ligand_onsite_matrix_ev" in params

    cfg = PredictionConfig(
        mode="ab_initio",
        material="La3Ni2O7",
        edge="Ni_L3",
        strict_physics=True,
        dry_run=False,
        parameters=params,
        geometry=GeometryConfig(
            ominc_ev=np.linspace(851.5, 854.5, 7),
            eloss_ev=np.linspace(-0.1, 3.0, 41),
        ),
        instrument=InstrumentConfig(resolution_fwhm_mev=150.0),
        channels=ChannelConfig(
            local_model_type="nio6_3d8_ct",
            quantum_backend="matrix_free_fock",
            include_collective_magnon=False,
        ),
        uncertainty=UncertaintyConfig(n_mc_samples=3, seed=7, vector_uncertainty_enabled=True),
    )
    res = UnifiedRIXSPredictor().predict(cfg)
    assert res.evaluation_class == "blind_prediction"
    assert np.max(res.rixs_map_instrument) > 0.0
    assert res.channel_breakdown["solver_diagnostics"]["backend"] == "matrix_free_fock"

    # Independent assembly from the written Wannier blocks and the fixture's static Slater integrals.
    cf = -h0[:5, :5]
    cf -= np.linalg.eigvalsh(cf)[0] * np.eye(5)
    h_lig = -h0[5:, 5:]
    h_lig -= np.trace(h_lig) / 5 * np.eye(5)
    ed = NiOClusterRIXSModel(
        model_type="nio6_3d8_ct", crystal_field_ev=cf, v_pd_ev=h0[:5, 5:], ligand_onsite_ev=h_lig,
        delta_ct_ev=float((np.trace(h0[:5, :5]) - np.trace(h0[5:, 5:])).real / 5),
        F0_dd_ev=6.0, F2_dd_ev=9.1, F4_dd_ev=5.7, F0_dp_ev=7.0, F2_dp_ev=5.8, G1_dp_ev=4.3, G3_dp_ev=2.5,
        zeta_2p_ev=params["zeta_2p_ev"].value, zeta_3d_ev=params["zeta_3d_ev"].value,
        edge_energy_ev=params["edge_energy_ev"].value, gamma_ev=cfg.instrument.core_hole_gamma_ev,
    )
    geom = RIXSGeometry(
        omega_in_ev=float(np.mean(cfg.geometry.ominc_ev)), two_theta_deg=cfg.geometry.two_theta_deg,
        theta_deg=cfg.geometry.theta_deg, phi_deg=cfg.geometry.phi_deg,
    )
    reference = ed.compute_rixs_2d(
        cfg.geometry.ominc_ev, cfg.geometry.eloss_ev, geom.polarization_in(cfg.geometry.pol_in),
        [geom.polarization_out(p) for p in ("pi", "sigma")], temperature_k=cfg.temperature_k,
        intrinsic_fwhm_ev=cfg.instrument.intrinsic_broadening_mev / 1000,
    )
    cfg.channels.max_krylov_steps = 192
    cfg.uncertainty.propagate_parameter_uq = False
    full_krylov = UnifiedRIXSPredictor().predict(cfg)
    np.testing.assert_allclose(full_krylov.rixs_map_intrinsic, reference, rtol=0, atol=1e-11)

    # A raw p subspace of another size does not define a five-ligand onsite matrix.
    shell = assemble_ab_initio_rixs_parameters(
        edge="Ni_L3", hr_path=hr_path, crpa_path=crpa_path, strict_physics=True, p_orbitals=labels[5:9],
    )
    assert len(shell["v_pd_mean_ev"].value) == 5
    assert "ligand_onsite_matrix_ev" not in shell and "v_pd_matrix_ev" not in shell

    partial = json.loads(crpa_path.read_text())
    partial["J_omega_ev"] = partial["J_omega_ev"][:1]
    crpa_path.write_text(json.dumps(partial))
    with pytest.raises(ValueError, match="J_omega_ev"):
        parse_crpa_uj(crpa_path)
    del partial["omega_grid_ev"]
    crpa_path.write_text(json.dumps(partial))
    with pytest.raises(ValueError, match="omega_grid_ev"):
        parse_crpa_uj(crpa_path)


def test_qe_phonon_parsers_and_slurm_array_and_ndnio2_audit(tmp_path: Path) -> None:
    ph_in = generate_qe_ph_input("srcuo2_ph", outdir="../tmp", tr2_ph=1e-14)
    assert "&INPUTPH" in ph_in and "fildyn = 'srcuo2_ph.dyn'" in ph_in
    dyn_in = generate_qe_dynmat_input("srcuo2.dynG", filout="srcuo2.dynmat.modes")
    assert "asr = 'crystal'" in dyn_in

    ph_out = tmp_path / "ph.out"
    for optical_thz in (5.12, -1.2):
        # Two atoms at Gamma: three numerical translations and three optical modes.
        freqs = sorted([-0.025, -0.021, 0.015, optical_thz, 10.0, 15.25])
        rows = [
            f"     freq ({i:5d}) = {f:12.6f} [THz] = {f / CM1_TO_THZ:12.6f} [cm-1]"
            for i, f in enumerate(freqs, start=1)
        ]
        ph_out.write_text("\n".join([*rows, "     JOB DONE."]), encoding="utf-8")
        parsed_ph = parse_qe_ph_output(ph_out)
        assert parsed_ph["n_modes"] == 6
        assert parsed_ph["dynamically_stable_gamma"] is (optical_thz > 0)
        assert parsed_ph["n_imaginary_optical"] == int(optical_thz < 0)
        assert parsed_ph["converged"] is True
        np.testing.assert_allclose(parsed_ph["frequencies_mev"], np.array(freqs) * THZ_TO_MEV, rtol=0, atol=1e-13)

    dyn_out = tmp_path / "dynmat.out"
    dyn_out.write_text(
        "\n".join(
            [
                "# mode   [cm-1]    [THz]      IR",
                "    1   -40.03   -1.2000",
                "    2     0.00    0.0000",
                "    3     0.00    0.0000    0.0000",
                "    4     0.00    0.0000    0.0000",
                "    5   170.78    5.1200    1.2345",
                "    6   508.69   15.2500    0.0000",
            ]
        ),
        encoding="utf-8",
    )
    parsed_dyn = parse_qe_dynmat_output(dyn_out)
    assert parsed_dyn["n_modes"] == 6
    assert parsed_dyn["n_imaginary_optical"] == 1
    assert parsed_dyn["dynamically_stable_gamma"] is False

    slurm = SlurmConfig(
        job_name="s2_array",
        partition="a",
        ntasks_per_node=32,
        mem_gb=64,
        conda_env="mattercu_abinitio",
        max_retries=2,
    )
    script = slurm.render_array_script(["pw.x < a.in > a.out", "pw.x < b.in > b.out"])
    assert "#SBATCH --array=0-1" in script
    assert "MAX_RETRIES=2" in script
    assert "conda activate mattercu_abinitio" in script

    job = tmp_path / "array.sh"
    job.write_text(SlurmConfig(modules=(), max_retries=2).render_array_script([
        "unused=$(touch wrong-task)",
        "echo attempt >> attempts\ntest $(wc -l < attempts) -eq 3",
        "echo failure >> failures\nfalse",
    ]))
    run_args = {"cwd": tmp_path, "env": {**os.environ, "SLURM_ARRAY_TASK_ID": "1"}}
    subprocess.run(["bash", job], check=True, **run_args)
    subprocess.run(["bash", job], check=True, **run_args)
    assert (tmp_path / "attempts").read_text().splitlines() == ["attempt"] * 3
    assert not (tmp_path / "wrong-task").exists()
    run_args["env"]["SLURM_ARRAY_TASK_ID"] = "2"
    assert subprocess.run(["bash", job], **run_args).returncode == 1
    assert (tmp_path / "failures").read_text().splitlines() == ["failure"] * 3
    assert not (tmp_path / ".task_2.done").exists()

    nd_path = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "abinitio_ndnio2_chpc_summary.json"
    nd_audit = audit_ndnio2_chpc_archive(nd_path)
    assert nd_audit["hubbard_u_is_assumption"] is True
    assert nd_audit["hubbard_u_origin"] == "explicit_assumption"
    assert nd_audit["hubbard_u_ni3d_ev"] == pytest.approx(5.0)
    assert nd_audit["afm_ground_state_stable"] is False
    assert nd_audit["e_fm_minus_e_afm_mev"] < 0.0
    missing_u = tmp_path / "missing_u.json"
    missing_u.write_text(json.dumps({
        "qe_afm_vs_fm": {"e_fm_minus_e_afm_mev": nd_audit["e_fm_minus_e_afm_mev"]},
        "tb2j_afm_32wf": {"j1_ns_mev": nd_audit["j1_ns_mev"]},
    }))
    with pytest.raises(KeyError, match="hubbard_u_ni3d_ev"):
        audit_ndnio2_chpc_archive(missing_u)


def test_s2_closure_archive_provenance_and_propagation() -> None:
    root = Path(__file__).resolve().parents[1]
    s2_path = root / "benchmarks" / "results" / "abinitio_s2_closure_summary.json"
    assert s2_path.exists(), "Run benchmarks/run_s2_closure_analysis.py to produce S2 summary archive."
    data = json.loads(s2_path.read_text(encoding="utf-8"))

    assert data["data_category"] == "dft_computed"
    assert data["software"] == {"qe": "7.6", "wannier90": "3.1.0"}
    upfs = data["pseudopotentials_sha256"]
    assert len(upfs) == 5
    assert {name.split(".")[0] for name in upfs} == {"Cu", "La", "Ni", "O", "Sr"}
    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in upfs.values())
    nd = data["ndnio2_chpc_audit"]
    nd_bytes = (root / nd["source_file"]).read_bytes()
    assert hashlib.sha256(nd_bytes).hexdigest() == nd["source_sha256"]
    nd_archive = json.loads(nd_bytes)
    for name in nd_archive["pseudopotentials_sha256"].keys() & upfs.keys():
        assert upfs[name] == nd_archive["pseudopotentials_sha256"][name]
    nd_qe = nd_archive["qe_afm_vs_fm"]
    nd_delta = (nd_qe["fm_total_energy_ry"] - nd_qe["afm_total_energy_ry"]) * RY_TO_EV * 1000
    assert nd["e_fm_minus_e_afm_mev"] == pytest.approx(nd_delta, rel=0, abs=1e-10)
    assert nd["hubbard_u_origin"] == "explicit_assumption" and nd["hubbard_u_ni3d_ev"] == 5.0

    # SrCuO2 Gamma DFPT phonons and exchange scaling
    src = data["srcuo2"]
    src_ph = src["gamma_dfpt_phonons"]
    assert src_ph["n_modes"] == len(src_ph["modes"]) == 12
    assert src_ph["dynamically_stable_gamma"] is True
    assert src_ph["n_imaginary_optical"] == 0
    assert [m["freq_thz"] for m in src_ph["modes"][:3]] == [0.0] * 3
    assert all(m["freq_thz"] > 0 for m in src_ph["modes"][3:])
    for mode in src_ph["modes"]:
        # dynmat prints four decimals in THz and two in wavenumbers.
        assert mode["freq_thz"] == pytest.approx(mode["freq_cm1"] * CM1_TO_THZ, rel=0, abs=0.00005 + 0.005 * CM1_TO_THZ)
        assert mode["freq_mev"] == pytest.approx(mode["freq_thz"] * THZ_TO_MEV, rel=0, abs=1e-12)
    assert 170.0 < data["srcuo2"]["j1_u10p2581_mev"] < 180.0
    assert 190.0 < data["srcuo2"]["j1_u8_mev"] < 205.0
    assert src["fm_u8_unconstrained"]["converged"] is False
    assert src["fm_u8_unconstrained"]["total_energy_ry"] is None
    assert src["fm_u8_m2"]["total_magnetization_bohr"] == 2.0
    for fm, afm, j1 in [("fm_u8_m2", "afm_u8", "j1_u8_mev"), ("fm_u10p2581", "afm_u10p2581", "j1_u10p2581_mev")]:
        assert src[fm]["converged"] and src[afm]["converged"]
        delta_mev = (src[fm]["total_energy_ry"] - src[afm]["total_energy_ry"]) * RY_TO_EV * 1000
        assert src[j1] == pytest.approx(delta_mev / 2, rel=0, abs=1e-10)

    # SLCO x=0.25 frozen supercell Wannier90 complex H(R), hp.x, and AFM stability
    slco = data["slco_x025"]
    assert "x_La=0.25" in slco["structure_note"]
    assert slco["wannier_20wf"]["hr_hermiticity_error_ev"] < 1e-12
    assert slco["wannier_20wf"]["max_offdiag_cf_ev"] == 0.033464
    assert slco["wannier_20wf"]["max_imag_hr_ev"] == 0.0
    assert slco["wannier_44wf"]["hr_hermiticity_error_ev"] < 1e-12
    assert slco["wannier_44wf"]["max_imag_hr_ev"] == 0.000286
    for name in ("wannier_20wf", "wannier_44wf"):
        wf = slco[name]
        cf = np.array(wf["cf_hole_matrix_real_ev"]) + 1j * np.array(wf["cf_hole_matrix_imag_ev"])
        np.testing.assert_allclose(cf, cf.conj().T, rtol=0, atol=1e-13)
        np.testing.assert_allclose(np.diag(cf), wf["cf_hole_diag_ev"], rtol=0, atol=1e-13)
        assert np.max(np.abs(cf - np.diag(np.diag(cf)))) == wf["max_offdiag_cf_ev"]
    sr_u = json.loads(s2_path.with_name("abinitio_srcuo2_phy_summary.json").read_bytes())["hp_x"]["u_ev"]
    hp = slco["hp_x"]
    assert hp["u_cu3d_ev"] == 9.785634 and hp["u_cu3d_table_ev"] == 9.7856
    assert hp["u_shift_vs_srcuo2_ev"] == pytest.approx(hp["u_cu3d_ev"] - sr_u, rel=0, abs=1e-13)
    nm, afm = slco["fm_started_u8"], slco["afm_u8"]
    assert nm["converged"] and afm["converged"]
    assert nm["absolute_magnetization_bohr"] == 0.0 and afm["absolute_magnetization_bohr"] == 1.44
    nm_delta = (nm["total_energy_ry"] - afm["total_energy_ry"]) * RY_TO_EV * 1000
    assert slco["e_nm_minus_e_afm_mev"] == pytest.approx(nm_delta, rel=0, abs=1e-10)
    assert nm_delta > 50.0

    # La3Ni2O7 c-axis phonons, U=4.0 magnetic result, and honest blockers
    lno = data["la3ni2o7"]
    fd = lno["gamma_c_axis_fd_phonons"]
    assert fd["n_c_axis_modes"] == len(fd["modes"]) == 12
    assert fd["n_imaginary_optical"] == 0
    assert abs(fd["modes"][0]["energy_mev"]) < 1e-6
    assert all(m["energy_mev"] > 0 for m in fd["modes"][1:])
    for mode in fd["modes"]:
        freq_thz = EV_A2_AMU_TO_THZ * np.sqrt(mode["eigenvalue_ev_a2_amu"])
        assert mode["freq_thz"] == pytest.approx(freq_thz, rel=1e-14, abs=0)
        assert mode["energy_mev"] == pytest.approx(freq_thz * THZ_TO_MEV, rel=1e-14, abs=0)
    assert fd["reference_scf"]["total_force_ry_au"] == 0.070512
    assert len(fd["displacements"]) == 6 and all(t["converged"] for t in fd["displacements"].values())
    assert "continuation" in fd["equilibrium_residual_force_note"]
    assert "sloshing" in lno["u9p4721_negative_convergence_note"]
    fm, afm = lno["bilayer_fm_u4"], lno["bilayer_afm_u4"]
    assert fm["converged"] and afm["converged"]
    lno_delta = (fm["total_energy_ry"] - afm["total_energy_ry"]) * RY_TO_EV * 1000
    assert lno["e_fm_minus_e_afm_u4_mev"] == pytest.approx(lno_delta, rel=0, abs=1e-10)
    assert lno_delta < -200.0
    assert {b["tool"] for b in data["external_tool_blockers"]} >= {
        "RESPACK / qe-crpa", "TB2J / phonopy on phy-gpus", "CUHK CHPC (NdNiO2 re-runs)",
    }

    # Parameter propagation and Krylov parity
    prop = data["parameter_propagation"]
    cu = prop["cuprate_srcuo2_vs_slco_x025"]
    sr_peak = cu["srcuo2_5wf_peaks"][0]["energy_ev"]
    slco_peak = cu["slco_20wf_full_matrix_peaks"][0]["energy_ev"]
    np.testing.assert_allclose([sr_peak, slco_peak], [1.435, 1.265], rtol=0, atol=1e-14)
    assert cu["dominant_peak_shift_slco_minus_srcuo2_mev"] == (slco_peak - sr_peak) * 1000
    assert cu["offdiagonal_cf_max_spectrum_diff"] == pytest.approx(0.1116259794237068, rel=0, abs=1e-11)
    ni = prop["nickelate_la3ni2o7_u_sensitivity"]
    assert {v["U_dd_ev"] for v in ni.values()} == {4.0, 6.0, 9.4721}
    for variant in ni.values():
        assert 0.0 <= variant["krylov_vs_ed_max_diff"] < 1e-9
        assert "0.75*Cowan_HF" in variant["slater_multipole_note"]
    lr = ni["U_9p47_hp_lr"]
    lr_bytes = (root / lr["source_file"]).read_bytes()
    assert hashlib.sha256(lr_bytes).hexdigest() == lr["source_sha256"]
    assert lr["U_dd_ev"] == json.loads(lr_bytes)["hp_x"]["u_ev"]
