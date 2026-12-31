"""Command-line interface for MatterCU (formerly NickelSim)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import mattercu as mc


def _spectral_input(relative_path):
    """Find the checked-in material input or its installed wheel data file."""
    from importlib.metadata import distribution

    path = Path(__file__).resolve().parents[2] / relative_path
    if path.is_file():
        return path
    dist = distribution("mattercu")
    suffix = f"share/mattercu/spectral/{path.name}"
    for entry in dist.files or ():
        if entry.as_posix().endswith(suffix):
            return dist.locate_file(entry)
    raise FileNotFoundError(f"Missing spectral material input {relative_path}")


def _spectral_summary(model, u_ev, temperature_k):
    from mattercu.contracts import ProvenanceRecord
    from mattercu.spectroscopy.kpath import square_2d_path

    if model == "bethe":
        lattice = mc.DMFTLatticeProblem.bethe()
        k = np.zeros((65, 3))
        k[:, 0] = np.linspace(0, 1, len(k))
        source = "Semicircular Bethe band, D = 1 eV"
    else:
        k = square_2d_path(n_per_segment=16).q_rlu
        if model == "ndnio2":
            source = "data/electronic/ndnio2_wannier90_hr.dat"
            hr = mc.parse_wannier90_hr(_spectral_input(source))
            lattice = mc.DMFTLatticeProblem.from_wannier(hr, (6, 6, 2), correlated_orbitals=(0, 3))
        else:
            filename = "benchmarks/results/abinitio_la3ni2o7_phy_summary.json"
            bands = json.loads(_spectral_input(filename).read_text(encoding="utf-8"))["wannier_10wf"]
            lattice = mc.DMFTLatticeProblem.bilayer(
                -bands["t_perp_diag_ev"][0], -bands["t_parallel_dx2y2_ev"], (8, 8, 1)
            )
            source = (
                f"{filename}, effective two-layer band using dz2 interlayer and "
                "dx2-y2 in-plane hopping amplitudes"
            )
    provenance = ProvenanceRecord("unverified_prediction", source, notes="User-selected static Hubbard U")
    config = mc.DMFTConfig(
        u_ev=u_ev,
        temperature_k=temperature_k,
        n_matsubara=64,
        n_bath=3 if model == "bethe" else 2,
        tol=1e-5,
        provenance=provenance,
    )
    dmft = mc.DMFTSolver(lattice, config).solve()
    window = max(4.0, 2 * abs(u_ev) + 2.0)
    grid = mc.FrequencyGrid.real_axis(-window, window, 401, max(0.04, window / 100))
    gf = dmft.on_grid(grid)
    spectral = mc.compute_lattice_spectral_function(lattice, k, grid, gf, dmft.mu_ev, dmft.v_dc_ev)
    dos = mc.compute_local_dos(gf)
    photo = mc.ARPESForwardModel().simulate(
        spectral,
        temperature_k=temperature_k,
        energy_fwhm_ev=0.08,
        momentum_fwhm_rlu=0.0 if model == "bethe" else 0.02,
        provenance=provenance,
    )
    return dict(
        model=model,
        epistemic_status=photo.epistemic_status,
        provenance=provenance.to_dict(),
        u_ev=u_ev,
        temperature_k=temperature_k,
        solver="dmft_ed",
        real_axis_method="finite_bath_ed_lehmann",
        dmft=dict(
            converged=dmft.diagnostics.converged,
            iterations=dmft.diagnostics.iterations,
            residual_ev=dmft.diagnostics.residual,
            bath_sites=config.n_bath,
            bath_fit_residual_ev=dmft.diagnostics.bath_fit_residual_ev,
            mu_ev=dmft.mu_ev,
            v_dc_ev=dmft.v_dc_ev,
            quasiparticle_weights=dmft.quasiparticle_weights.tolist(),
        ),
        spectral=dict(
            shape=list(spectral.spectral_function.shape),
            coordinate_kind=spectral.coordinate_kind,
            fermi_level_intensity=spectral.fermi_surface.tolist(),
            energy_window_ev=[-window, window],
            broadening_eta_ev=grid.broadening_eta_ev,
        ),
        dos=dict(
            orbital_labels=list(lattice.basis.orbital_labels),
            integrated_weight=dos.integrated_weight.tolist(),
            low_energy_window_ev=dos.low_energy_window_ev,
            low_energy_weight=dos.low_energy_weight.tolist(),
            lower_hubbard_weight=dos.lower_hubbard_weight.tolist(),
            upper_hubbard_weight=dos.upper_hubbard_weight.tolist(),
        ),
        arpes=dict(
            mode=photo.mode,
            approximate_spectral_function_only=photo.approximate_spectral_function_only,
            warning=photo.warning,
            energy_fwhm_ev=photo.energy_fwhm_ev,
            momentum_fwhm_rlu=photo.momentum_fwhm_rlu,
            occupied_weight_before_resolution=photo.occupied_weight_before_resolution,
            occupied_weight_after_resolution=photo.occupied_weight_after_resolution,
        ),
    )


def _xrd_parser(sub):
    from mattercu.constants import VALID_DATA_CATEGORIES

    xrd = sub.add_parser("xrd", help="Simulate, index, fit and refine powder XRD profiles.")
    actions = xrd.add_subparsers(dest="xrd_action", required=True)
    simulate = actions.add_parser("simulate", help="Write a synthetic XY pattern and reflection table.")
    simulate.add_argument("--two-theta", nargs=2, type=float, default=(10.0, 90.0), metavar=("MIN", "MAX"))
    simulate.add_argument("--step", type=float, default=0.02, help="Grid step in degrees.")
    simulate.add_argument("--zero", type=float, default=0.0, help="Offset of simulated peaks in degrees.")
    fit = actions.add_parser("fit", help="Fit a known single phase with fixed atomic sites.")
    for action in (simulate, fit):
        action.add_argument("cif", type=Path, help="Input crystal structure.")
        action.add_argument("--wavelength", type=float, default=1.5406, help="Wavelength in angstroms.")
        action.add_argument("--fwhm", type=float, default=0.15, help="Initial Gaussian FWHM in degrees.")
        action.add_argument("--out-dir", type=Path, required=True, help="New output directory.")
    fit.add_argument("pattern", type=Path, help="Whitespace-separated XY or XYE data.")
    fit.add_argument("--data-category", choices=VALID_DATA_CATEGORIES, help="Observed pattern provenance.")
    fit.add_argument("--refine", choices=("zero_deg", "lattice_scale"), default="zero_deg")

    index = actions.add_parser("index", help="Detect peaks and rank supplied or unknown cells.")
    index.add_argument("--prominence", type=float, help="Minimum peak prominence in intensity units.")
    index.add_argument("--separation", type=float, default=0.1, help="Minimum peak separation in degrees.")
    index.add_argument("--zero", type=float, default=0.0, help="Known 2θ shift in degrees.")
    index.add_argument("--tolerance", type=float, default=0.1, help="Assignment tolerance in degrees.")
    index.add_argument("--systems", nargs="+", choices=("cubic","bcc","fcc","diamond","tetragonal","bct"))
    index.add_argument("--a-range", nargs=2, type=float, metavar=("MIN","MAX"))
    index.add_argument("--c-range", nargs=2, type=float, metavar=("MIN","MAX"))
    quantify = actions.add_parser("quantify", help="Fit a mixture of candidate crystal structures.")
    quantify.add_argument("--profile", choices=("constant", "bragg-brentano"), default="constant")
    quantify.add_argument("--monochromator-two-theta", type=float, default=0.)
    quantify.add_argument("--fwhm", type=float, help="Initial FWHM or width floor in degrees.")
    quantify.add_argument("--secondary-wavelength", type=float, help="Kα2 wavelength in angstroms.")
    quantify.add_argument("--secondary-ratio", type=float, default=0.5)
    quantify.add_argument("--lorentz-fraction", type=float, help="Constant profiles only.")
    quantify.add_argument("--background-degree", type=int)
    quantify.add_argument("--satellite-wavelength", type=float)
    index.add_argument("--secondary-wavelength", type=float)
    index.add_argument("--satellite-wavelength", type=float)
    index.add_argument("--companion-tolerance", type=float, default=.02)
    cubic = actions.add_parser("cubic", help="Refine an indexed primitive cubic cell.")
    cubic.add_argument("--a-start", type=float, required=True)
    cubic.add_argument("--wavelength", type=float, required=True)
    cubic.add_argument("--secondary-wavelength", type=float)
    cubic.add_argument("--secondary-ratio", type=float, default=.5)
    cubic.add_argument("--fwhm", type=float, default=.11)
    offset = cubic.add_mutually_exclusive_group()
    offset.add_argument("--displacement", action="store_true", help="Fit a D cos θ term.")
    offset.add_argument("--refine-zero", action="store_true", help="Fit a constant 2θ offset.")
    cubic.add_argument("--estimate-scatter", action="store_true", help="Fit excess line-center scatter.")
    cubic.add_argument("--axial", action="store_true")
    for action in (quantify, cubic):
        action.add_argument("--standards", type=Path, help="JSON manifest of independent standard scans.")
        action.add_argument("--instrument-id", help="Acquisition ID, checked against --standards.")
        action.add_argument("--sample-id", help="Target ID, excluded from calibration.")
    refine = actions.add_parser("rietveld", help="Stage one CW X-ray refinement with external GSAS-II.")
    refine.add_argument("cif", type=Path)
    refine.add_argument("--instrument", type=Path, required=True, help="GSAS-II instrument parameters.")
    refine.add_argument("--two-theta", nargs=2, type=float, metavar=("MIN","MAX"))
    refine.add_argument("--refine-shift", action="store_true", help="Fit Bragg-Brentano specimen shift.")
    refine.add_argument("--occupancy-site", help="Optionally refine a single CIF site label with U fixed.")
    for action in (index, quantify, refine, cubic):
        action.add_argument("pattern", type=Path)
        action.add_argument("--out-dir", type=Path, required=True)
        action.add_argument("--data-category", choices=VALID_DATA_CATEGORIES)
        if action in (index, quantify):
            action.add_argument("--cif", nargs="+", type=Path, required=action is quantify,
                                help="Candidate CIFs with unique file stems.")
            action.add_argument("--wavelength", type=float, default=1.5406, help="Wavelength in angstroms.")


def _mpf_parser(sub):
    mpf = sub.add_parser("mpf", help="Audit SECNO physics inputs and evaluate grouped predictions.")
    actions = mpf.add_subparsers(dest="mpf_action", required=True)
    audit = actions.add_parser("audit", help="Verify the bundled plotting tables and optional MOESM3 mount.")
    audit.add_argument("--data-root", type=Path, help="Mounted directory containing the 25 workbooks.")
    ident = actions.add_parser(
        "identifiability", help="Estimate probe rank, global sensitivity and likelihood profiles."
    )
    ident.add_argument("--level", choices=("H1", "H2", "H3"), default="H1")
    evaluate = actions.add_parser("evaluate", help="Evaluate all input tiers and grouped transfers.")
    for action in (audit, ident, evaluate):
        action.add_argument("--json", action="store_true", help="Print the complete machine-readable report.")


def _run_mpf(args):
    from mattercu import mpf

    if args.mpf_action == "audit":
        result = mpf.audit_source_data_directory(args.data_root)
        summary = (
            f"{result['status']} | {result['workbook_count']} workbooks | bundled CSV checksums verified"
        )
    elif args.mpf_action == "identifiability":
        from mattercu.mpf.evaluation import PROBE_DESIGN

        model = mpf.MPFForwardModel()
        specimen = mpf.secno_specimen_catalog()["OP_SECNO"]
        report = mpf.analyze_identifiability(
            model, args.level, specimen, model.nominal_params(args.level, specimen), PROBE_DESIGN
        )
        result = report.to_dict()
        summary = f"{args.level} | effective rank {report.effective_rank}/{len(report.parameter_names)} | {len(report.null_space_directions)} sloppy directions"
    else:
        study = mpf.run_mpf_cross_experiment_study()
        result = study.to_dict()
        frontier = ", ".join(p.model_id for p in study.pareto_frontier)
        summary = (
            f"{study.tier_a_conclusion}\nPareto frontier | {frontier}\nStudy SHA-256 | {study.study_sha256}"
        )
    print(json.dumps(result, indent=2, allow_nan=False) if args.json else summary)
    return 0


def _aac_parser(sub):
    aac = sub.add_parser("aac", help="Plan, run, and verify Adaptive Ab-initio Convergence (Issue #23).")
    actions = aac.add_subparsers(dest="aac_action", required=True)
    plan_p = actions.add_parser("plan", help="Emit a dry-run AAC convergence and Slurm execution plan.")
    plan_p.add_argument(
        "--material", default="OP_SECNO", choices=("OP_SECNO", "SmNiO2", "OD_SECNO", "PSNO_OP")
    )
    plan_p.add_argument(
        "--mode",
        default="ab_initio",
        choices=("ab_initio", "literature_constrained", "sample_constrained"),
    )
    plan_p.add_argument("--no-slurm", action="store_true", help="Omit Slurm array script preview.")
    plan_p.add_argument("--out-json", type=Path, help="Optional output path for the AAC plan JSON.")

    run_p = actions.add_parser(
        "run", help="Run the SECNO L0-L6 AAC pilot with optional checkpoint cache and plot."
    )
    run_p.add_argument(
        "--mode",
        default="ab_initio",
        choices=("ab_initio", "literature_constrained", "sample_constrained"),
    )
    run_p.add_argument(
        "--cache-dir", type=Path, help="Optional TaskStore cache directory for checkpoint/restart."
    )
    run_p.add_argument("--out-json", type=Path, help="Optional output path for the AAC pilot report JSON.")
    run_p.add_argument("--plot", type=Path, help="Optional path to save the 4-panel AAC convergence figure.")

    ver_p = actions.add_parser("verify-baseline", help="Verify frozen #21/#22 SECNO baseline reproduction.")
    ver_p.add_argument("--out-json", type=Path, help="Optional output path for baseline metrics JSON.")

    for action in (plan_p, run_p, ver_p):
        action.add_argument("--json", action="store_true", help="Print complete machine-readable JSON.")


def _run_aac(args):
    from mattercu import aac

    if args.aac_action == "plan":
        payload = aac.build_aac_plan(
            material=args.material,
            mode=args.mode,
            include_slurm=not args.no_slurm,
        )
        summary = (
            f"AAC plan | material={payload['material']} | mode={payload['mode']} | "
            f"levels={','.join(payload['fidelity_levels'])} | est_steps={payload['estimated_steps']} | "
            f"plan_sha256={payload['plan_sha256']}"
        )
    elif args.aac_action == "verify-baseline":
        payload = aac.verify_frozen_issue21_22_baseline()
        summary = (
            f"#21/#22 baseline | mode_c=({payload['issue21_mode_c_j1_mev']:.3f}, {payload['issue21_mode_c_j2_mev']:.3f}) meV | "
            f"mode_a_anchor_mae={payload['issue22_mode_a_anchor_mae_mev']:.3f} meV | "
            f"dd_ablation={payload['issue22_dd_ni_o_sm_self_energy_ev']:.3f} eV"
        )
    else:
        report = aac.run_secno_aac_pilot(
            cache_dir=args.cache_dir,
            mode=args.mode,
            plot_path=args.plot,
        )
        payload = report.to_dict()
        summary = (
            f"AAC pilot | status={report.frozen_snapshot.exit_status} | "
            f"steps={len(report.history)} | snapshot={report.frozen_snapshot.snapshot_sha256[:12]} | "
            f"scientific_sha256={report.scientific_payload_sha256}"
        )

    if getattr(args, "out_json", None) is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False) if args.json else summary)
    return 0


def _epi_parser(sub):
    epi = sub.add_parser(
        "epi", help="Epistemic Physics Inference: evidence DAG, consistency & discrepancy audits (Issue #27)."
    )
    actions = epi.add_subparsers(dest="epi_action", required=True)

    aud_p = actions.add_parser(
        "audit", help="Audit estimands, evidence DAG independence, and error taxonomy."
    )
    aud_p.add_argument("--case", choices=("secno", "pairing", "all"), default="all")
    aud_p.add_argument("--out-json", type=Path, help="Optional path to write audit JSON.")

    cmp_p = actions.add_parser(
        "compare", help="Run EPI1 physics consistency checks (with bug injections) & matched-method registry."
    )
    cmp_p.add_argument("--case", choices=("secno", "pairing", "all"), default="all")
    cmp_p.add_argument("--out-json", type=Path, help="Optional path to write comparison JSON.")

    diag_p = actions.add_parser(
        "diagnose", help="Execute or dry-run the full Issue #27 EPI SECNO + Pairing diagnostic cycle."
    )
    diag_p.add_argument("--case", choices=("secno", "pairing", "all"), default="all")
    diag_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Emit predeclared plan, DAG & Slurm/compute bounds without full replay.",
    )
    diag_p.add_argument("--checkpoint-dir", type=Path, help="Optional TaskStore cache directory.")
    diag_p.add_argument("--out-json", type=Path, help="Optional path to write full EPI report JSON.")
    diag_p.add_argument(
        "--compare-scientific",
        type=Path,
        help="Optional frozen EPI summary JSON to compare scientific_payload_sha256.",
    )

    for action in (aud_p, cmp_p, diag_p):
        action.add_argument("--json", action="store_true", help="Print complete machine-readable JSON.")


def _run_epi(args):
    from mattercu import epi

    exit_code = 0
    if args.epi_action == "audit":
        estimands = epi.build_default_estimands()
        dag = epi.EvidenceDependencyDAG(epi.build_secno_source_lineage())
        comp_matrix = {}
        for i in range(len(estimands)):
            for j in range(i + 1, len(estimands)):
                ok, reasons = estimands[i].check_comparable(estimands[j])
                comp_matrix[f"{estimands[i].estimand_id}__vs__{estimands[j].estimand_id}"] = {
                    "comparable": ok,
                    "reasons": list(reasons),
                }
        payload = {
            "case": args.case,
            "blind_mode": True,
            "estimands": [e.to_dict() for e in estimands],
            "comparability_matrix": comp_matrix,
            "evidence_dag": dag.effective_sample_size(),
        }
        dag_sum = payload["evidence_dag"]
        summary = (
            f"EPI audit | blind=True | estimands={len(estimands)} | "
            f"DAG N_raw={dag_sum['n_raw']} -> N_eff={dag_sum['n_effective']:.2f}"
        )
    elif args.epi_action == "compare":
        checks = epi.PhysicsConsistencySuite.run_all_checks()
        reg = epi.matched_method_registry()
        payload = {
            "case": args.case,
            "consistency_checks": [c.to_dict() for c in checks],
            "matched_method_registry": list(reg),
        }
        n_ok = sum(1 for c in checks if c.passed and c.bug_injection_detected)
        summary = f"EPI compare | checks={n_ok}/{len(checks)} passed with bug-injection detected | methods={len(reg)}"
    elif args.dry_run:
        dag = epi.EvidenceDependencyDAG(epi.build_secno_source_lineage())
        payload = {
            "mode": "dry_run",
            "case": args.case,
            "blind_mode": True,
            "estimands": [e.to_dict() for e in epi.build_default_estimands()],
            "evidence_dag": dag.effective_sample_size(),
            "cross_issue_hooks": epi.build_cross_issue_hooks(),
        }
        summary = (
            f"EPI diagnose dry-run | case={args.case} | blind=True | "
            f"DAG N_eff={payload['evidence_dag']['n_effective']:.2f}"
        )
    else:
        report = epi.run_issue27_epi_pilot(cache_dir=args.checkpoint_dir, blind_mode=True)
        payload = report.to_dict()
        summary = (
            f"EPI diagnose | blind={report.blind_mode} | "
            f"next_secno={report.pilot_a_secno['recommended_single_next_computation']} | "
            f"scientific_sha256={report.scientific_payload_sha256}"
        )
        if args.compare_scientific is not None:
            ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
            matched = ref.get("scientific_payload_sha256", "") == report.scientific_payload_sha256
            summary += f" | replay_match={matched}"
            if not matched:
                exit_code = 1

    if getattr(args, "out_json", None) is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False) if args.json else summary)
    return exit_code


def _sis_parser(sub):
    sis = sub.add_parser("sis", help="Symmetry & Invariant Solver for superconductivity scaling (Issue #25).")
    actions = sis.add_subparsers(dest="sis_action", required=True)

    plan_p = actions.add_parser("plan", help="Emit SIS execution plan, tolerances, and Slurm preview.")
    plan_p.add_argument("--material-family", default="infinite_layer_nickelates")
    plan_p.add_argument("--out-json", type=Path, help="Optional path to write plan JSON.")

    chk_p = actions.add_parser(
        "check-scaling", help="Evaluate dimensional N_CP/alpha/GL elimination invariants."
    )
    chk_p.add_argument("--u-ev", type=float, default=3.2)
    chk_p.add_argument("--tc-k", type=float, default=40.0)
    chk_p.add_argument("--xi-ang", type=float, default=20.0)
    chk_p.add_argument("--a-ang", type=float, default=3.86)
    chk_p.add_argument("--out-json", type=Path, help="Optional path to write scaling check JSON.")

    run_p = actions.add_parser(
        "run", help="Run full Issue #25 SIS pilot with anti-leakage & optional TaskStore cache."
    )
    run_p.add_argument("--checkpoint-dir", type=Path, help="Optional TaskStore cache directory.")
    run_p.add_argument("--out-json", type=Path, help="Optional path to write full SIS report JSON.")
    run_p.add_argument(
        "--compare-scientific",
        type=Path,
        help="Optional frozen SIS summary JSON to compare scientific_payload_sha256.",
    )

    for action in (plan_p, chk_p, run_p):
        action.add_argument("--json", action="store_true", help="Print complete machine-readable JSON.")


def _run_sis(args):
    from mattercu import sis

    exit_code = 0
    if args.sis_action == "plan":
        plan = sis.build_sis_plan(material_family=args.material_family, blind_mode=True)
        payload = plan.to_dict()
        summary = (
            f"SIS plan | id={plan.plan_id} | blind={plan.blind_mode} | "
            f"stages={len(plan.stages)} | sha256={plan.plan_sha256}"
        )
    elif args.sis_action == "check-scaling":
        eng = sis.SymbolicInvariantEngine
        rec = eng.evaluate_scaling(
            material_label="cli_check",
            u_ev=args.u_ev,
            tc_k=args.tc_k,
            xi_components_ang=(args.xi_ang,),
            lattice_cell_measure_ang_pow_d=args.a_ang**2,
            anisotropy_mode="isotropic",
            blind_mode=False,
        )
        inv = eng.verify_scaling_invariances(
            u_ev=args.u_ev, tc_k=args.tc_k, xi_ang=args.xi_ang, a_ang=args.a_ang
        )
        payload = {"scaling_record": rec.to_dict(), "invariances": inv}
        summary = (
            f"SIS scaling | N_CP={rec.n_cp:.4f} | alpha={rec.alpha_computed:.6f} | "
            f"I=16*pi*alpha={rec.invariant_i:.4f} | rel_invariance_err={inv['parameter_degeneracy_rel_err']:.2e}"
        )
    else:
        report = sis.run_issue25_sis_pilot(cache_dir=args.checkpoint_dir, blind_mode=True)
        payload = report.to_dict()
        summary = (
            f"SIS pilot | blind={report.blind_mode} | points={report.p1_p2_discovery.sweep_summary['num_total_points']} | "
            f"scientific_sha256={report.scientific_payload_sha256}"
        )
        if args.compare_scientific is not None:
            ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
            ref_sha = ref.get("scientific_payload_sha256", "")
            matched = ref_sha == report.scientific_payload_sha256
            summary += f" | replay_match={matched}"
            if not matched:
                exit_code = 1

    if getattr(args, "out_json", None) is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False) if args.json else summary)
    return exit_code


def _sc_parser(sub):
    sc = sub.add_parser("sc", help="Audit and execute condition-resolved superconductivity fingerprints.")
    actions = sc.add_subparsers(dest="sc_action", required=True)
    audit = actions.add_parser("audit", help="Show the external database audit and verify bundled sources.")
    audit.add_argument("--json", action="store_true")
    catalog = actions.add_parser("catalog", help="List FP1 descriptor definitions.")
    catalog.add_argument("--json", action="store_true")
    costs = ("L0", "L1", "L2", "L3")
    catalog.add_argument("--cost", choices=costs)
    pilot = actions.add_parser(
        "run-pilot", help="Execute the pilot and write the feature table and replay manifest."
    )
    pilot.add_argument("--max-cost", choices=costs, default="L3")
    pilot.add_argument("--out-dir", type=Path, default=Path("sc1_pilot"))
    worker = actions.add_parser("worker", help="Execute or recover one manifest task.")
    worker.add_argument("manifest_json", type=Path)
    worker.add_argument("array_index", type=int)
    explore = actions.add_parser(
        "explore", help="Run or dry-run the Issue #26 autonomous superconductivity research cycle."
    )
    explore.add_argument("--dry-run", action="store_true")
    explore.add_argument("--budget", type=int, default=8)
    explore.add_argument("--checkpoint-dir", type=Path, default=None)
    explore.add_argument("--out-json", type=Path, default=None)
    explore.add_argument("--compare-scientific", type=Path, default=None)
    explore.add_argument("--json", action="store_true")
    research = actions.add_parser(
        "research", help="Run or dry-run Issue #28 SC Research Roadmap Cycle 1 (R0-R5)."
    )
    research.add_argument("--dry-run", action="store_true")
    research.add_argument("--checkpoint-dir", type=Path, default=None)
    research.add_argument("--out-json", type=Path, default=None)
    research.add_argument("--out-note", type=Path, default=None)
    research.add_argument("--compare-scientific", type=Path, default=None)
    research.add_argument("--json", action="store_true")
    dlab = actions.add_parser(
        "digital-lab", help="Run or dry-run Issue #29 MatterCU Digital Superconductor Lab (DSL0-DSL5)."
    )
    dlab.add_argument("config", type=Path, nargs="?", default=None, help="Optional JSON DSL config file.")
    dlab.add_argument("--dry-run", action="store_true")
    dlab.add_argument("--checkpoint-dir", type=Path, default=None)
    dlab.add_argument("--out-json", type=Path, default=None)
    dlab.add_argument("--out-h5", type=Path, default=None)
    dlab.add_argument("--out-note", type=Path, default=None)
    dlab.add_argument("--compare-scientific", type=Path, default=None)
    dlab.add_argument("--json", action="store_true")


def _run_sc(args):
    from mattercu import sc

    if args.sc_action == "audit":
        databases = sc.external_database_audit_matrix()
        verification = sc.verify_source_manifests(sc.default_source_manifests())
        if args.json:
            print(
                json.dumps(
                    dict(databases=[d.to_dict() for d in databases], source_verification=verification),
                    indent=2,
                )
            )
        else:
            for entry in databases:
                print(f"{entry.name} | {entry.version}")
            print(
                f"{len(verification['verified_files'])} verified local files, {len(verification['errors'])} errors"
            )
            for uid, reason in verification["errors"].items():
                print(f"{uid} | {reason}")
        return 0 if verification["all_verified"] else 1
    if args.sc_action == "catalog":
        specs = [s for s in sc.default_fingerprint_registry().values() if args.cost in (None, s.cost_level)]
        if args.json:
            print(
                json.dumps(
                    dict(catalog_version=sc.CATALOG_VERSION, descriptors=[s.to_dict() for s in specs]),
                    indent=2,
                )
            )
        else:
            for s in specs:
                print(f"{s.cost_level}  {s.feature_id} [{s.unit}]  {s.definition}")
        return 0
    if args.sc_action == "worker":
        print(
            json.dumps(sc.run_fingerprint_array_worker(args.manifest_json, args.array_index), allow_nan=False)
        )
        return 0
    if args.sc_action == "explore":
        from mattercu.cu_transfer import (
            ActiveMatterDiscovery,
            run_issue26_cu_transfer_pilot,
            summarize_m0_audit,
        )

        exit_code = 0
        if args.dry_run:
            payload = {
                "mode": "dry_run",
                "blind_mode": True,
                "hf_budget": int(args.budget),
                "m0_transfer_audit": summarize_m0_audit(),
                "slurm_authorization_preview": ActiveMatterDiscovery.preview_slurm_authorization(
                    hf_budget=int(args.budget), allow_live_hpc=False
                ),
            }
            summary = (
                f"SC explore dry-run | blind=True | budget={int(args.budget)} | "
                f"sources={len(payload['m0_transfer_audit']['transfer_matrix'])} | live_hpc=False"
            )
        else:
            report = run_issue26_cu_transfer_pilot(
                cache_dir=args.checkpoint_dir,
                hf_budget=int(args.budget),
                blind_mode=True,
            )
            payload = report.to_dict()
            summary = (
                f"SC explore | blind={report.blind_mode} | budget={int(args.budget)} | "
                f"wall_s={report.runtime_telemetry.get('wall_time_s', 0.0):.2f} | "
                f"scientific_sha256={report.scientific_payload_sha256}"
            )
            if args.compare_scientific is not None:
                ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
                matched = ref.get("scientific_payload_sha256", "") == report.scientific_payload_sha256
                summary += f" | replay_match={matched}"
                if not matched:
                    exit_code = 1
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2, allow_nan=False) if args.json else summary)
        return exit_code
    if args.sc_action == "research":
        from mattercu import research as sc_research

        exit_code = 0
        if args.dry_run:
            r0 = sc_research.build_r0_evidence_map()
            payload = {
                "mode": "dry_run",
                "blind_mode": True,
                "cycle_id": "cycle_001_lno_z_tradeoff_and_r0_audit",
                "r0_evidence_map": r0,
            }
            summary = (
                f"SC research dry-run | blind=True | TrackA={r0['track_a_conventional_epc']['track_status']} | "
                f"SC0_controls={r0['sc0_controls_summary']['total_conditions']}"
            )
        else:
            report = sc_research.run_issue28_sc_research_cycle(cache_dir=args.checkpoint_dir, blind_mode=True)
            payload = report.to_dict()
            summary = (
                f"SC research | cycle={report.cycle_id} | hypotheses={len(report.hypotheses)} | "
                f"rt_ambient_promoted={report.r4_r5_candidate_frontier['ambient_room_temp_candidates_promoted']} | "
                f"scientific_sha256={report.scientific_payload_sha256}"
            )
            if args.compare_scientific is not None:
                ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
                matched = ref.get("scientific_payload_sha256", "") == report.scientific_payload_sha256
                summary += f" | replay_match={matched}"
                if not matched:
                    exit_code = 1
            if args.out_note is not None:
                args.out_note.parent.mkdir(parents=True, exist_ok=True)
                args.out_note.write_text(report.research_note_markdown, encoding="utf-8")
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2, allow_nan=False) if args.json else summary)
        return exit_code
    if args.sc_action == "digital-lab":
        from mattercu import dsl
        from mattercu.cu_transfer.active_discovery import ActiveMatterDiscovery

        spec = dsl.load_dsl_spec(args.config)
        exit_code = 0
        if args.dry_run:
            audit = dsl.audit_dsl_capabilities()
            payload = {
                "mode": "dry_run",
                "blind_mode": True,
                "experiment_id": spec.experiment_id,
                "input_spec_sha256": spec.spec_sha256(),
                "spec": spec.to_dict(),
                "audit_dsl0": audit,
                "slurm_authorization_preview": ActiveMatterDiscovery.preview_slurm_authorization(
                    hf_budget=6, allow_live_hpc=False
                ),
            }
            summary = (
                f"SC digital-lab dry-run | exp={spec.experiment_id} | "
                f"dqmc={audit['monte_carlo_distinction']['fermionic_dqmc']['status']} | "
                f"spec_sha256={spec.spec_sha256()}"
            )
        else:
            report = dsl.run_issue29_dsl_pilot(
                spec,
                cache_dir=args.checkpoint_dir,
                out_h5=args.out_h5,
                blind_mode=True,
            )
            payload = report.to_dict()
            n_ok = sum(1 for c in report.validation_checks if c.passed)
            summary = (
                f"SC digital-lab | exp={report.experiment_id} | checks={n_ok}/{len(report.validation_checks)} | "
                f"wall_s={report.runtime_telemetry.get('wall_time_s', 0.0):.2f} | "
                f"scientific_sha256={report.scientific_payload_sha256}"
            )
            if args.compare_scientific is not None:
                ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
                matched = ref.get("scientific_payload_sha256", "") == report.scientific_payload_sha256
                summary += f" | replay_match={matched}"
                if not matched:
                    exit_code = 1
            if args.out_note is not None:
                args.out_note.parent.mkdir(parents=True, exist_ok=True)
                args.out_note.write_text(dsl.render_dsl_journal_section(report), encoding="utf-8")
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2, allow_nan=False) if args.json else summary)
        return exit_code

    directory = args.out_dir
    directory.mkdir(parents=True, exist_ok=True)
    rows = sc.pilot_condition_dataset()
    batch = sc.FingerprintFactory().run_batch(
        rows, max_cost_level=args.max_cost, raw_artifact_dir=directory / "raw"
    )
    sc.export_feature_table_csv(batch, directory / "feature_table.csv")
    (directory / "fingerprint_batch.json").write_text(
        json.dumps(batch.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    sc.build_fingerprint_slurm_manifest(rows, directory, args.max_cost)
    print(
        f"{batch.batch_id} | {len(rows)} conditions | {batch.coverage_summary['by_status']['applicable']} "
        f"of {len(batch.records)} features resolved through {args.max_cost} | {directory}"
    )
    return 0


def _gqmc_parser(sub):
    gqmc_p = sub.add_parser(
        "gqmc",
        help="Gravity-inspired quantum many-body solver: incremental DQMC, continuous HMC, FFT & SVD kernels.",
    )
    actions = gqmc_p.add_subparsers(dest="gqmc_action", required=True)

    audit_p = actions.add_parser(
        "audit",
        help="Audit MatterCU GQMC native capabilities vs unavailable external solvers/GPUs.",
    )
    audit_p.add_argument("--json", action="store_true", help="Print complete JSON output.")

    run_p = actions.add_parser(
        "run",
        help="Run the bounded Issue #30 MatterCU GQMC pilot (GQ0-GQ6) with optional cache, HDF5, and replay check.",
    )
    run_p.add_argument(
        "--dry-run", action="store_true", help="Validate spec & audit capabilities without running QMC."
    )
    run_p.add_argument("--checkpoint-dir", type=Path, help="Optional TaskStore cache directory.")
    run_p.add_argument("--out-json", type=Path, help="Optional path to write full GQMC report JSON.")
    run_p.add_argument("--out-h5", type=Path, help="Optional path to export selected GQMC arrays to HDF5.")
    run_p.add_argument("--out-note", type=Path, help="Optional Markdown summary output path.")
    run_p.add_argument(
        "--compare-scientific",
        type=Path,
        help="Optional frozen GQMC summary JSON to verify scientific_payload_sha256 replay.",
    )
    run_p.add_argument("--json", action="store_true", help="Print complete JSON output.")


def _run_gqmc(args):
    from mattercu.gqmc import (
        audit_gqmc_capabilities,
        default_gqmc_pilot_spec,
        render_gqmc_journal_section,
        run_issue30_gqmc_pilot,
    )

    exit_code = 0
    if args.gqmc_action == "audit":
        payload = audit_gqmc_capabilities()
        n_native = len(payload.get("native_reused_components", {}))
        ext_missing = [k for k, v in payload.get("external_solvers", {}).items() if not v.get("installed")]
        gpu_mode = payload.get("gpu_status", {}).get("mode", "cpu")
        summary = f"GQMC audit | native_reused={n_native} | external_missing={ext_missing} | mode={gpu_mode}"
    else:
        if args.dry_run:
            spec = default_gqmc_pilot_spec()
            audit = audit_gqmc_capabilities()
            payload = {
                "mode": "dry_run",
                "experiment_id": spec.run_id,
                "input_spec_sha256": spec.spec_sha256(),
                "spec": spec.to_dict(),
                "audit_gq0": audit,
            }
            summary = (
                f"GQMC dry-run | exp={spec.run_id} | lattice={spec.lattice_shape[0]}x{spec.lattice_shape[1]} | "
                f"spec_sha256={spec.spec_sha256()}"
            )
        else:
            report = run_issue30_gqmc_pilot(cache_dir=args.checkpoint_dir, out_h5=args.out_h5)
            payload = report.to_dict()
            n_ok = sum(1 for c in report.checks if c.passed)
            summary = (
                f"GQMC pilot | exp={report.experiment_id} | checks={n_ok}/{len(report.checks)} | "
                f"wall_s={report.runtime_telemetry.get('wall_time_s', 0.0):.2f} | "
                f"scientific_sha256={report.scientific_payload_sha256}"
            )
            if args.compare_scientific is not None:
                ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
                matched = ref.get("scientific_payload_sha256", "") == report.scientific_payload_sha256
                summary += f" | replay_match={matched}"
                if not matched:
                    exit_code = 1
            if args.out_note is not None:
                args.out_note.parent.mkdir(parents=True, exist_ok=True)
                args.out_note.write_text(render_gqmc_journal_section(report), encoding="utf-8")

    if getattr(args, "out_json", None) is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False) if args.json else summary)
    return exit_code


def _sc3_parser(sub):
    sc3_p = sub.add_parser(
        "sc3",
        help="Close predictive superconductivity loop: blind DFPT/EPW benchmarks, DQMC stiffness & promotion gates.",
    )
    actions = sc3_p.add_subparsers(dest="sc3_action", required=True)

    audit_p = actions.add_parser(
        "audit",
        help="Audit MatterCU SC3 validation stack, checked-in real DFPT/EPW manifests, and open blockers.",
    )
    audit_p.add_argument("--json", action="store_true", help="Print complete JSON output.")

    run_p = actions.add_parser(
        "run",
        help="Run the bounded Issue #31 MatterCU SC3 validation suite (P0-A, P0-B, P1).",
    )
    run_p.add_argument(
        "--dry-run", action="store_true", help="Inspect specs & capability audit without running QMC/BSE."
    )
    run_p.add_argument("--checkpoint-dir", type=Path, help="Optional TaskStore cache directory.")
    run_p.add_argument("--out-json", type=Path, help="Optional path to write full SC3 report JSON.")
    run_p.add_argument("--out-h5", type=Path, help="Optional path to export selected SC3 arrays to HDF5.")
    run_p.add_argument("--out-note", type=Path, help="Optional Markdown summary output path.")
    run_p.add_argument(
        "--compare-scientific",
        type=Path,
        help="Optional frozen SC3 summary JSON to verify scientific_payload_sha256 replay.",
    )
    run_p.add_argument("--json", action="store_true", help="Print complete JSON output.")


def _run_sc3(args):
    from mattercu.sc3 import (
        audit_sc3_capabilities,
        default_sc3_material_specs,
        render_sc3_journal_section,
        run_issue31_sc3_validation_pilot,
    )

    exit_code = 0
    if args.sc3_action == "audit":
        payload = audit_sc3_capabilities()
        summary = (
            f"SC3 audit | remote_qe_manifest={payload['remote_qe_dfpt_manifest_present']} | "
            f"remote_dqmc_l12={payload['remote_dqmc_l12_present']} | blockers={len(payload['explicit_open_blockers'])}"
        )
    else:
        if args.dry_run:
            specs = default_sc3_material_specs()
            audit = audit_sc3_capabilities()
            payload = {
                "mode": "dry_run",
                "experiment_id": "issue31_sc3_predictive_loop_v1",
                "material_specs": [s.to_dict() for s in specs],
                "audit_sc3": audit,
            }
            summary = (
                f"SC3 dry-run | materials={len(specs)} | "
                f"manifest_ready={audit['remote_qe_dfpt_manifest_present']}"
            )
        else:
            report = run_issue31_sc3_validation_pilot(cache_dir=args.checkpoint_dir, out_h5=args.out_h5)
            payload = report.to_dict()
            n_ok = sum(1 for c in report.checks if c.passed)
            summary = (
                f"SC3 pilot | exp={report.experiment_id} | checks={n_ok}/{len(report.checks)} | "
                f"wall_s={report.runtime_telemetry.get('wall_time_s', 0.0):.2f} | "
                f"scientific_sha256={report.scientific_payload_sha256}"
            )
            if args.compare_scientific is not None:
                ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
                matched = ref.get("scientific_payload_sha256", "") == report.scientific_payload_sha256
                summary += f" | replay_match={matched}"
                if not matched:
                    exit_code = 1
            if args.out_note is not None:
                args.out_note.parent.mkdir(parents=True, exist_ok=True)
                args.out_note.write_text(render_sc3_journal_section(report), encoding="utf-8")

    if getattr(args, "out_json", None) is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False) if args.json else summary)
    return exit_code


def main(argv: list[str] | None = None, prog: str = "mattercu") -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="MatterCU: Unified high-performance computational platform for quantum materials.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Print MatterCU version, constants, and active modules.")

    run_p = sub.add_parser("run", help="Run a YAML simulation configuration.")
    run_p.add_argument("config", type=str, help="Path to YAML configuration file.")

    val_p = sub.add_parser("validate", help="Run analytical LSWT and conservation smoke checks.")
    val_p.add_argument("--quick", action="store_true", help="Run fast validation subset.")

    pred_p = sub.add_parser(
        "predict-rixs",
        help="Run unified A/B/C RIXS prediction (ab_initio, literature_constrained, sample_constrained).",
    )
    pred_p.add_argument("config", type=str, help="Path to PredictionConfig YAML file.")
    pred_p.add_argument("--format", choices=("hdf5", "npz"), default="hdf5", help="Prediction array format.")
    pred_p.add_argument(
        "--mode",
        choices=["ab_initio", "literature_constrained", "sample_constrained"],
        default=None,
        help="Override prediction mode from YAML config.",
    )
    pred_p.add_argument(
        "--out-dir",
        type=str,
        default="rixs_prediction_output",
        help="Directory to write HDF5, CSV, PNG, and provenance report.",
    )
    pred_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Allow clearly tagged synthetic fallback parameters if DFT/cRPA outputs are absent.",
    )
    strict_grp = pred_p.add_mutually_exclusive_group()
    strict_grp.add_argument(
        "--strict",
        action="store_true",
        help="Enforce strict_physics=True (default for scientific CLI runs unless --allow-approximate/--dry-run is passed).",
    )
    strict_grp.add_argument(
        "--allow-approximate",
        action="store_true",
        help="Explicitly opt out of strict_physics=True to run physics-informed approximate paths.",
    )

    doc_p = sub.add_parser(
        "doctor",
        help="Inspect MatterCU unified platform dependencies, plugin registry, and capability matrix.",
    )
    doc_p.add_argument("--json", action="store_true", help="Output doctor report as JSON.")

    spectral_p = sub.add_parser("spectral", help="Compute single-particle ED-DMFT, DOS and occupied spectra.")
    spectral_p.add_argument("--model", choices=("bethe", "ndnio2", "la3ni2o7_bilayer"), default="bethe")
    spectral_p.add_argument("--u-ev", type=float, default=2.0)
    spectral_p.add_argument("--temperature-k", type=float, default=290.0)
    spectral_p.add_argument("--out-json", type=Path, help="Write the spectral summary as JSON.")

    discovery_p = sub.add_parser(
        "discovery", help="Run grouped oxide validation and constrained inverse design."
    )
    discovery_p.add_argument("--fixture", choices=("compact_oxide_s8",), default="compact_oxide_s8")
    discovery_p.add_argument("--out-dir", type=Path, help="Write discovery_summary.json in this directory.")
    discovery_p.add_argument(
        "--manifest", action="store_true", help="Also write the HPC manifest and Slurm array."
    )

    _xrd_parser(sub)
    from mattercu.rixs.scan_workflow import add_scan_parser, run_scan

    add_scan_parser(sub)
    _sc_parser(sub)
    _sc3_parser(sub)
    _gqmc_parser(sub)
    _mpf_parser(sub)
    _aac_parser(sub)
    _sis_parser(sub)
    _epi_parser(sub)
    args = parser.parse_args(argv)

    if args.command == "xrd":
        from mattercu.diffraction.cli import run_xrd

        try:
            run_xrd(args)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        return 0

    if args.command == "rixs-scan":
        return run_scan(args)

    if args.command == "sc3":
        return _run_sc3(args)

    if args.command == "gqmc":
        return _run_gqmc(args)

    if args.command == "epi":
        return _run_epi(args)

    if args.command == "sis":
        return _run_sis(args)

    if args.command == "aac":
        return _run_aac(args)

    if args.command == "mpf":
        return _run_mpf(args)

    if args.command == "sc":
        return _run_sc(args)

    if args.command == "discovery":
        from mattercu.discovery import run_discovery_fixture

        summary = run_discovery_fixture(args.fixture, args.out_dir, args.manifest)
        recs = summary["recommendations"]
        print(
            f"{args.fixture} | theoretical_candidate | {len(recs['top_candidates'])} native-recomputed Pareto proposals, "
            f"{len(recs['alternative_candidates'])} alternatives, {len(recs['rejected_or_failed_cases'])} rejected or failed."
        )
        return 0

    if args.command == "info":
        print(f"MatterCU v{mc.__version__}")
        print(
            "Active Modules: structure, electronic (QE/Wannier90/TB2J/Phonopy/EOS), hamiltonian (Spin/Hubbard ED), "
            "spin (LLG/JAX), montecarlo (Numba/PT), spectroscopy (LSWT/FFT/INS/Altermagnet), rixs (EDRIXS/Schur/AD/Emulator), "
            "platform (Contracts/Observables/Discovery), phase, screening, uncertainty"
        )
        print(
            f"Constants: k_B={mc.KB_MEV_PER_K} meV/K, hbar={mc.HBAR_MEV_PS} meV*ps, mu_B={mc.MU_B_MEV_PER_T} meV/T"
        )
        return 0

    if args.command == "run":
        from mattercu.workflows.simulation import run_from_yaml

        res = run_from_yaml(Path(args.config))
        print(
            f"Completed {res.mode.upper()} simulation for {res.model.material.name} [{res.model.metadata['data_category']}]"
        )
        return 0

    if args.command == "validate":
        # Fast built-in analytical verification
        from mattercu.spectroscopy.kpath import square_2d_path
        from mattercu.spectroscopy.lswt import LSWTSolver

        j_val, spin_s = 100.0, 0.5
        ham = mc.SpinHamiltonian.heisenberg_square(J1=j_val, spin=spin_s)
        kp = square_2d_path(n_per_segment=20, supercell_matrix=ham.material.metadata["supercell_matrix"])
        lswt = LSWTSolver(ham).solve(kp)
        # Compute analytical omega(q) directly on the structural path
        kp_struct = square_2d_path(n_per_segment=20)
        gamma_q = 0.5 * (
            np.cos(2 * np.pi * kp_struct.q_rlu[:, 0]) + np.cos(2 * np.pi * kp_struct.q_rlu[:, 1])
        )
        exact = 4.0 * j_val * spin_s * np.sqrt(np.maximum(1.0 - gamma_q**2, 0.0))
        max_err = float(np.max(np.abs(lswt.energies_mev[:, 0] - exact)))
        print(f"2D Square AFM LSWT max residual vs analytical: {max_err:.3e} meV")
        assert max_err < 1e-8
        return 0

    if args.command == "predict-rixs":
        import yaml
        from mattercu.contracts.prediction_config import PredictionConfig
        from mattercu.workflows import build_predictor

        cfg_path = Path(args.config)
        raw_yaml = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        cfg = PredictionConfig.from_yaml(cfg_path)
        if args.mode is not None:
            cfg.mode = args.mode
        if args.dry_run:
            cfg.dry_run = True
        if args.strict:
            cfg.strict_physics = True
        elif args.allow_approximate:
            cfg.strict_physics = False
        elif cfg.dry_run:
            cfg.strict_physics = False
        elif not isinstance(raw_yaml, dict) or "strict_physics" not in raw_yaml:
            cfg.strict_physics = True

        result = build_predictor().predict(cfg)
        out_dir = Path(args.out_dir)
        if args.format == "npz":
            array_path = result.to_npz(out_dir / "rixs_prediction.npz")
        else:
            array_path = result.to_hdf5(out_dir / "rixs_prediction.h5")
        csv_paths = result.to_csv(out_dir)
        png_path = result.plot_2d_map(out_dir / "rixs_2d_prediction.png")
        rep_path = result.write_report(out_dir / "rixs_provenance_report.json")
        print(
            f"Completed {result.mode} ({result.evaluation_class}) RIXS prediction for "
            f"{result.material} [{result.edge}] | data_category={result.provenance_report['data_category']}"
        )
        print(f"Outputs: {array_path}, {csv_paths['slice_csv']}, {png_path}, {rep_path}")
        return 0

    if args.command == "doctor":
        from mattercu.platform.registry import format_doctor_report, run_platform_doctor

        rep = run_platform_doctor()
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(format_doctor_report(rep))
        return 0

    if args.command == "spectral":
        summary = _spectral_summary(args.model, args.u_ev, args.temperature_k)
        output = json.dumps(summary, indent=2, allow_nan=False)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(output + "\n", encoding="utf-8")
        print(output)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
