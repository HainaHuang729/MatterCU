"""Tests for Issue #25 MatterCU-SIS (Symmetry & Invariant Solver)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from mattercu.cli import main as cli_main
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.sis import (
    KB_EV_PER_K,
    InvariantDiscovery,
    PairingKernelSolver,
    PhaseCoherenceSolver,
    SymbolicInvariantEngine,
    SymmetryProjector,
    TightBindingBand,
    build_sis_plan,
    integrate_kt_rg,
    k_mesh_fractional,
    real_orbital_rotation,
    run_issue25_sis_pilot,
    spin_half_rotation,
)
from mattercu.aac.levels import build_wannier_hamiltonian_from_shell_entry, load_wannier_shells_archive
from mattercu.electronic.wannier90 import parse_wannier90_hr
from mattercu.structure.crystal import Site
from mattercu.structure.presets import smnio2

ROOT = Path(__file__).resolve().parents[1]


def test_p0_symbolic_units_invariances_anisotropy_gl_and_singular() -> None:
    eng = SymbolicInvariantEngine
    # Unit conversions
    assert abs(eng.convert_energy(1.0, "eV", "meV") - 1000.0) < 1e-12
    assert abs(eng.convert_energy(1.0, "eV", "J") - 1.602176634e-19) < 1e-32
    assert abs(eng.convert_length(3.86, "A", "nm") - 0.386) < 1e-14

    # Dimensional homogeneity
    for d in (1, 2, 3):
        dim = eng.check_dimensional_consistency(d)
        assert dim["n_cp_dimensionless"] is True
        assert dim["alpha_dimensionless"] is True
        assert dim["gl_flux_over_b_is_area"] is True
        assert dim["bc2_elimination_dimensionless"] is True

    # Length rescaling & (U->s^D U, xi->s xi) degeneracy
    inv = eng.verify_scaling_invariances(
        u_ev=3.2, tc_k=40.0, xi_ang=20.0, a_ang=3.86, dimension_d=2, scale_factor=3.1
    )
    assert inv["length_rescaling_rel_err"] < 1e-14
    assert inv["parameter_degeneracy_rel_err"] < 1e-14

    # Active-site counting vs crystallographic cell & anisotropic coherence tensor
    rec_z1 = eng.evaluate_scaling(
        material_label="z1",
        u_ev=3.2,
        tc_k=40.0,
        xi_components_ang=(24.0, 16.0),
        lattice_cell_measure_ang_pow_d=3.86 * 3.86,
        active_sites_per_cell=1.0,
        anisotropy_mode="anisotropic_2d",
        blind_mode=False,
    )
    rec_z2 = eng.evaluate_scaling(
        material_label="z2",
        u_ev=3.2,
        tc_k=40.0,
        xi_components_ang=(24.0, 16.0),
        lattice_cell_measure_ang_pow_d=3.86 * 3.86 * 2.0,
        active_sites_per_cell=2.0,
        anisotropy_mode="anisotropic_2d",
        blind_mode=False,
    )
    assert abs(rec_z1.n_cp - rec_z2.n_cp) < 1e-13
    assert abs(rec_z1.alpha_computed - rec_z2.alpha_computed) < 1e-15

    # Conditional GL Bc2 elimination & forward/inverse parity
    fwd = eng.eliminate_bc2_orbital_gl(u_ev=3.2, a_ang=3.86, bc2_perp_t=30.0)
    assert fwd["canonical_1_over_16pi_residual"] < 1e-13
    assert fwd["forward_inverse_rel_err"] < 1e-13
    inv_u = eng.eliminate_bc2_orbital_gl(bc2_perp_t=30.0, a_ang=3.86, tc_star_k=fwd["tc_star_k"])
    assert abs(inv_u["u_ev"] - 3.2) < 1e-12
    assert len(fwd["applicability_limits"]) >= 5

    # Blind-mode circular leakage rejection
    with pytest.raises(ProvenanceViolationError):
        eng.evaluate_scaling(
            material_label="leaky",
            u_ev=3.2,
            tc_k=40.0,
            xi_components_ang=(20.0,),
            lattice_cell_measure_ang_pow_d=3.86**2,
            anisotropy_mode="isotropic",
            blind_mode=True,
            inputs_derived_from_tc=True,
        )
    audit_leaky = eng.evaluate_scaling(
        material_label="leaky",
        u_ev=3.2,
        tc_k=40.0,
        xi_components_ang=(20.0,),
        lattice_cell_measure_ang_pow_d=3.86**2,
        anisotropy_mode="isotropic",
        blind_mode=True,
        inputs_derived_from_tc=True,
        audit_mode=True,
    )
    assert audit_leaky.status == "circular_leakage_rejected"

    # Singular inputs & dimension mismatches rejected
    with pytest.raises(ValueError):
        eng.evaluate_scaling(
            material_label="bad_u",
            u_ev=0.0,
            tc_k=40.0,
            xi_components_ang=(20.0,),
            lattice_cell_measure_ang_pow_d=3.86**2,
            anisotropy_mode="isotropic",
        )
    with pytest.raises(ValueError):
        eng.evaluate_scaling(
            material_label="bad_dim",
            u_ev=3.2,
            tc_k=40.0,
            xi_components_ang=(20.0,),
            lattice_cell_measure_ang_pow_d=3.86**2,
            anisotropy_mode="anisotropic_2d",
        )

    # Identifiability null space & Fisher SVD
    ident = eng.analyze_identifiability(
        parameter_names=("U_ev", "xi_0_ang", "Tc_star_K"),
        nominal={"U_ev": 3.2, "xi_0_ang": 20.0, "Tc_star_K": 40.0},
        bounds={"U_ev": (1.5, 6.0), "xi_0_ang": (8.0, 45.0), "Tc_star_K": (5.0, 120.0)},
        forward_fn=lambda p: np.array(
            [math.log(((p["xi_0_ang"] / 3.86) ** 2) * KB_EV_PER_K * p["Tc_star_K"] / p["U_ev"])]
        ),
        symbolic_jacobian=[[-1, 2, 1]],
    )
    assert ident.jacobian_rank == 1
    assert len(ident.null_space_basis) == 2
    assert all(not ident.profile_bounds[k]["identifiable"] for k in ident.parameter_names)


def test_p0_optional_sympy_verification() -> None:
    pytest.importorskip("sympy")
    res = SymbolicInvariantEngine.verify_with_sympy()
    assert res["sympy_available"] is True
    assert res["verified"] is True


def test_p0_symmetry_detection_projectors_and_parity() -> None:
    # Orbital + SU(2) homomorphism & orthogonality
    c4 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    inv_m = -np.eye(3)
    ud_c4 = real_orbital_rotation(c4, "d")
    ud_inv = real_orbital_rotation(inv_m, "d")
    assert np.allclose(ud_c4.T @ ud_c4, np.eye(5), atol=1e-13)
    assert np.allclose(np.linalg.matrix_power(ud_c4, 4), np.eye(5), atol=1e-13)
    assert np.allclose(ud_inv, np.eye(5), atol=1e-13)
    up_c4 = real_orbital_rotation(c4, "p")
    assert np.allclose(np.linalg.matrix_power(up_c4, 4), np.eye(3), atol=1e-13)
    uspin = spin_half_rotation(c4)
    assert np.allclose(uspin.conj().T @ uspin, np.eye(2), atol=1e-13)
    assert np.allclose(np.linalg.matrix_power(uspin, 4), -np.eye(2), atol=1e-13)

    # Crystal & symmetry-breaking detection (never impose D4h blindly)
    sm = smnio2()
    sm.lattice = np.diag([3.91, 3.91, 3.25])
    assert SymmetryProjector.from_material(sm).report.point_group == "D4h"

    sm_strain = smnio2()
    sm_strain.lattice = np.diag([3.88, 3.84, 3.27])
    p_d2h = SymmetryProjector.from_material(sm_strain)
    assert p_d2h.report.point_group == "D2h"
    assert "orthorhombic_inplane_anisotropy" in p_d2h.report.symmetry_breaking_sources

    assert SymmetryProjector.from_material(sm, interface_z_broken=True).report.point_group == "C4v"

    # Disordered 2x2x2 Sm6Eu1Ca1Ni8O16 supercell drops to C1
    sc = sm_strain.make_supercell([[2, 0, 0], [0, 2, 0], [0, 0, 2]])
    r_idx = [i for i, s in enumerate(sc.sites) if s.species == "Sm"]
    sites = list(sc.sites)
    sites[r_idx[0]] = Site("Eu", sites[r_idx[0]].frac_coords.copy(), spin=0.0, magnetic=False)
    sites[r_idx[-1]] = Site("Ca", sites[r_idx[-1]].frac_coords.copy(), spin=0.0, magnetic=False)
    sc.sites = sites
    assert SymmetryProjector.from_material(sc).report.point_group == "C1"

    # Real Wannier90 Bloch invariance (NdNiO2 5WF & Dec4 SmNiO2 5WF)
    nd_hr = parse_wannier90_hr(ROOT / "data/electronic/ndnio2_wannier90_hr.dat")
    p_nd_w90 = SymmetryProjector.from_material(sm, wannier=nd_hr, ham_tol=1e-5)
    assert p_nd_w90.report.point_group == "D4h"
    assert p_nd_w90.report.max_hamiltonian_error is not None and p_nd_w90.report.max_hamiltonian_error < 1e-12

    shells = load_wannier_shells_archive(ROOT)
    op_5wf = build_wannier_hamiltonian_from_shell_entry(shells["materials"]["op_secno"]["models"]["5wf"])
    p_op_w90 = SymmetryProjector.from_material(sm, wannier=op_5wf, ham_tol=1e-2)
    assert p_op_w90.report.point_group == "D4h"

    # Projector algebra + full-vs-block eigenvalue parity + FFT matvec parity + Lanczos parity
    p_sm = SymmetryProjector.from_material(sm)
    band = TightBindingBand.from_square_layered(model_id="test_audit", u_ev=3.2, target_filling=0.84)
    k_frac = k_mesh_fractional(10, 10, 1)
    solver = PairingKernelSolver(band, p_sm, mesh_shape=(10, 10, 1))
    vq, _ = solver.rpa_pairing_interaction(50.0, u_eff_ev=0.75, channel="singlet")
    k_dense = solver.dense_rpa_kernel(vq, 50.0)
    projs = p_sm.k_space_pair_projectors(k_frac, parity="all")
    audit, _ = p_sm.audit_projectors(projs, k_dense)
    assert audit.hermiticity_error < 1e-12
    assert audit.idempotence_error < 1e-12
    assert audit.orthogonality_error < 1e-12
    assert audit.completeness_error < 1e-12
    assert audit.commutation_error < 1e-12
    assert audit.full_vs_block_eigen_error < 1e-12

    rng = np.random.default_rng(11)
    v_probe = rng.normal(size=k_dense.shape[0])
    assert np.max(np.abs(solver.kernel_matvec_rpa(vq, 50.0, v_probe) - k_dense @ v_probe)) < 1e-12

    q_b1g = p_sm.irrep_basis(projs["B1g"])
    sol_krylov = p_sm.blocked_lanczos_largest(lambda x: solver.kernel_matvec_rpa(vq, 50.0, x), q_b1g)
    e_blk_exact = float(np.max(np.linalg.eigvalsh(q_b1g.T @ k_dense @ q_b1g)))
    assert abs(sol_krylov["eigenvalue"] - e_blk_exact) < 1e-10
    assert sol_krylov["residual"] < 1e-10

    # Check 2D irrep Eu degeneracy is tagged symmetry_protected
    k_odd = k_dense @ k_dense  # Commutes with all D4h ops including odd Eu parity
    audit_eu, _ = p_sm.audit_projectors(projs, k_odd, near_deg_tol=1e-6)
    assert any(
        d["irrep_a"] == "Eu" and d["classification"] == "symmetry_protected"
        for d in audit_eu.near_degeneracies
    )

    # Blocked vs unblocked speedup / memory reduction tracking
    bench = p_sm.benchmark_blocked_vs_unblocked(k_dense, projs)
    assert bench["memory_reduction_ratio"] > 2.5
    assert bench["eigenvalue_parity_error"] < 1e-12


def test_p1_pairing_analytic_bcs_and_phase_coherence() -> None:
    sm = smnio2()
    sm.lattice = np.diag([3.86, 3.86, 3.27])
    proj = SymmetryProjector.from_material(sm)
    band = TightBindingBand.from_square_layered(t_ev=0.35, t_prime_ev=-0.09, u_ev=3.2, target_filling=0.82)
    solver = PairingKernelSolver(band, proj, mesh_shape=(16, 16, 1))

    # Separable BCS exact validation
    bcs = solver.separable_bcs_analytic_check(irrep="B1g", v0_ev=0.45)
    assert bcs["max_rel_err"] < 1e-10

    # Paramagnetic RPA crossing in B1g + distinct xi_pair vs xi_GL
    uc = 1.0 / float(np.max(solver.bare_lindhard_chi0(15.0)))
    chans = solver.scan_channels(
        temperatures_k=(15.0, 35.0, 70.0, 130.0), u_eff_ev=0.73 * uc, irreps=("B1g", "A1g")
    )
    b1g = chans["B1g"]
    assert b1g.status == "crossing_found"
    assert b1g.t_pair_k is not None and 15.0 < b1g.t_pair_k < 130.0
    assert max(b1g.lambdas) > max(chans["A1g"].lambdas)
    assert b1g.coherence_lengths is not None
    assert abs(b1g.coherence_lengths.xi_gl_ang["a"] - b1g.coherence_lengths.xi_pair_ang["a"]) > 1.0

    # Stoner exceeded flag & nonmonotonic multi-crossing flag
    stoner_res = solver.scan_channels(temperatures_k=(20.0, 60.0), u_eff_ev=1.15 * uc, irreps=("B1g",))["B1g"]
    assert stoner_res.status == "magnetic_instability_exceeded"
    nonmono = solver.scan_channels(
        temperatures_k=(20.0, 40.0, 60.0, 80.0),
        u_eff_ev=0.7 * uc,
        irreps=("B1g",),
        nonmonotonic_curve_override={"B1g": [0.85, 1.15, 0.90, 0.70]},
    )["B1g"]
    assert nonmono.status == "nonmonotonic_multi_crossing"
    assert len(nonmono.crossings_k) == 2

    # Phase coherence: Ward identity, twist parity, KT-RG < bare <= T_pair
    k_inf_lo, _, sf_lo = integrate_kt_rg(0.45)
    assert sf_lo is False and k_inf_lo == 0.0
    k_inf_hi, _, sf_hi = integrate_kt_rg(1.2)
    assert sf_hi is True and math.pi * k_inf_hi >= 2.0

    form = solver.leading_form_factor(irrep="B1g", u_eff_ev=0.73 * uc, temp_k=b1g.t_pair_k)
    pcs = PhaseCoherenceSolver(band, mesh_shape=(24, 24, 1))
    coh_rep = pcs.evaluate_phase_ordering(
        form_factor=form, form_mesh_shape=(16, 16, 1), t_pair_k=b1g.t_pair_k
    )
    assert coh_rep.normal_state_ward_error < 1e-8
    assert coh_rep.twist_vs_response_error < 1e-4
    assert coh_rep.t_bkt_rg_k is not None and coh_rep.t_bkt_bare_k is not None
    assert coh_rep.t_bkt_rg_k < coh_rep.t_bkt_bare_k <= coh_rep.t_pair_k

    # Insufficient pairing -> no_pairing_instability
    no_pair = pcs.evaluate_phase_ordering(form_factor=form, form_mesh_shape=(16, 16, 1), t_pair_k=None)
    assert no_pair.status == "no_pairing_instability"


def test_p1_p2_discovery_buckingham_checkpoint_cli_and_archive(tmp_path: Path) -> None:
    pi_lib = InvariantDiscovery.build_buckingham_library()
    assert pi_lib["max_dimensional_residual"] == 0.0
    assert pi_lib["num_pi_groups"] == 5

    # Checkpoint write & warm resume hit
    ck_dir = tmp_path / "sis_cache"
    rep1 = run_issue25_sis_pilot(cache_dir=ck_dir, blind_mode=True)
    rep2 = run_issue25_sis_pilot(cache_dir=ck_dir, blind_mode=True)
    assert rep1.scientific_payload_sha256 == rep2.scientific_payload_sha256
    assert all(v is False for v in rep1.runtime_telemetry["stage_cache_hits"].values())
    assert all(v is True for v in rep2.runtime_telemetry["stage_cache_hits"].values())

    # Weak-coupling BCS control must falsify constant alpha=1/(16*pi)
    bcs_pts = [
        p for p in rep1.p1_p2_discovery.sweep_summary["points"] if p["family"] == "holdout_bcs_control"
    ]
    assert len(bcs_pts) >= 2
    bcs_alphas = [p["alpha_gl"] for p in bcs_pts]
    assert max(bcs_alphas) / min(bcs_alphas) > 1.3

    # CLI smoke checks
    plan_out = tmp_path / "sis_plan.json"
    scale_out = tmp_path / "sis_scale.json"
    assert cli_main(["sis", "plan", "--out-json", str(plan_out)]) == 0
    assert cli_main(["sis", "check-scaling", "--out-json", str(scale_out)]) == 0
    assert json.loads(plan_out.read_text())["plan_id"] == build_sis_plan().plan_id
    assert json.loads(scale_out.read_text())["invariances"]["parameter_degeneracy_rel_err"] < 1e-14

    # Sealed archive integrity & numerical parity if present in checkout (cross-platform tolerant)
    arch = ROOT / "benchmarks/results/issue25_sis_pilot_summary.json"
    fig_path = ROOT / "benchmarks/results/fig23_issue25_sis_summary.png"
    if arch.is_file():
        assert fig_path.is_file() and fig_path.stat().st_size > 10_000
        archived = json.loads(arch.read_text(encoding="utf-8"))
        assert archived["blind_mode"] is True
        assert archived["plan"]["plan_sha256"] == rep1.plan.plan_sha256
        assert (
            abs(
                archived["p1_pairing"]["nickelate_pairing_pilots"]["OP_SECNO_5wf_DMFT_Z_RPA"]["channels"][
                    "B1g"
                ]["t_pair_k"]
                - rep1.p1_pairing["nickelate_pairing_pilots"]["OP_SECNO_5wf_DMFT_Z_RPA"]["channels"]["B1g"][
                    "t_pair_k"
                ]
            )
            < 1e-8
        )
        assert (
            abs(
                archived["p1_phase_coherence"]["NdNiO2_5wf_RPA"]["t_bkt_rg_k"]
                - rep1.p1_phase_coherence["NdNiO2_5wf_RPA"]["t_bkt_rg_k"]
            )
            < 1e-8
        )
        assert (
            isinstance(archived["scientific_payload_sha256"], str)
            and len(archived["scientific_payload_sha256"]) == 64
        )


@pytest.mark.skipif(
    os.environ.get("MATTERCU_LIVE_HPC") != "1",
    reason="Live HPC SIS cRPA/BSE tests run only when MATTERCU_LIVE_HPC=1.",
)
def test_optional_live_hpc_sis_plan_smoke() -> None:  # pragma: no cover - opt-in live HPC smoke
    assert "chpc" in build_sis_plan().slurm_preview["partition"]
