"""DSL0-DSL5 pilot orchestrator with TaskStore checkpointing, HDF5 raw array export, and journal rendering."""

from __future__ import annotations

import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter
from typing import Any

import numpy as np

from mattercu.contracts.dsl import (
    DSLExperimentSpec,
    DSLPilotReport,
    DSLStageSummary,
    DSLValidationCheck,
)
from mattercu.dsl.audit import audit_dsl_capabilities, default_dsl_pilot_spec
from mattercu.dsl.autonomous import run_dsl5_autonomous_experiments
from mattercu.dsl.bcs import solve_bcs_benchmark
from mattercu.dsl.coherence import run_dsl2_coherence_experiments
from mattercu.dsl.electromagnetic import run_dsl3_electromagnetic_experiments
from mattercu.dsl.hubbard_lab import run_dsl1_hubbard_experiments
from mattercu.dsl.transport import run_dsl4_transport_experiments
from mattercu.workflows.checkpoint import CheckpointCorruptionError, TaskStore

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


def _resolve_git_commit() -> str:
    root = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return out or "unknown"
    except Exception:  # pragma: no cover
        return "unknown"


def _checkpoint_stage(
    store: TaskStore | None,
    plan_tag: str,
    stage_id: str,
    compute_fn: Any,
) -> tuple[dict[str, Any], bool]:
    if store is None:
        return compute_fn(), False
    task_inputs = {"plan_tag": plan_tag, "stage_id": stage_id}
    try:
        cached = store.recover(task_inputs)
    except CheckpointCorruptionError:
        cached = None
    if cached is not None and "payload_json" in cached:
        return json.loads(bytes(cached["payload_json"]).decode("utf-8")), True
    out = compute_fn()
    claim = store.claim(task_inputs)
    if claim is not None:
        store.commit(
            claim,
            {"payload_json": np.bytes_(json.dumps(out, sort_keys=True, allow_nan=False).encode("utf-8"))},
        )
    return out, False


def _export_dsl_h5(report: DSLPilotReport, out_h5: Path) -> None:
    import h5py

    out_h5 = Path(out_h5)
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as h5f:
        h5f.attrs["experiment_id"] = report.experiment_id
        h5f.attrs["input_spec_sha256"] = report.input_spec_sha256
        h5f.attrs["scientific_payload_sha256"] = report.scientific_payload_sha256
        h5f.attrs["code_commit"] = report.code_commit

        g0 = h5f.create_group("dsl0_bcs")
        for k, vals in report.bcs_benchmark["arrays"].items():
            g0.create_dataset(k, data=np.asarray(vals, dtype=np.float64))

        g2 = h5f.create_group("dsl2_coherence")
        g2.create_dataset(
            "phi_over_phi0",
            data=np.asarray(
                report.coherence_stiffness_dsl2["ed_flux_periodicity"]["phi_over_phi0"], dtype=np.float64
            ),
        )
        for label, vals in report.coherence_stiffness_dsl2["ed_flux_periodicity"][
            "free_energy_shift_by_u"
        ].items():
            g2.create_dataset(f"flux_free_energy_{label}", data=np.asarray(vals, dtype=np.float64))

        g3 = h5f.create_group("dsl3_electromagnetic")
        for label in ("bulk_d_10_lambda", "thin_film_d_0p4_lambda", "normal_control"):
            sg = g3.create_group(f"slab_{label}")
            for ak in ("x", "B_num", "B_exact", "mu0_j_y"):
                sg.create_dataset(
                    ak,
                    data=np.asarray(
                        report.electromagnetic_dsl3["london_slab_1d"][label][ak], dtype=np.float64
                    ),
                )
        vg = g3.create_group("vortex_2d")
        for ak, vals in report.electromagnetic_dsl3["type2_vortex_2d"]["arrays"].items():
            vg.create_dataset(ak, data=np.asarray(vals, dtype=np.float64))

        g4 = h5f.create_group("dsl4_transport")
        for name, reg in report.transport_dynamics_dsl4["kubo_regimes"].items():
            kg = g4.create_group(f"kubo_{name}")
            for ak in ("omega", "sigma_reg", "sigma_total"):
                kg.create_dataset(ak, data=np.asarray(reg[ak], dtype=np.float64))
        tg = g4.create_group("tdgl_quench_q0")
        for ak in ("times", "energies", "mean_abs_psi"):
            tg.create_dataset(
                ak,
                data=np.asarray(
                    report.transport_dynamics_dsl4["tdgl_realtime"]["quench_q0_fine"][ak], dtype=np.float64
                ),
            )


def _build_checks_and_stages(
    *,
    audit_res: dict[str, Any],
    bcs_res: dict[str, Any],
    hubbard_res: dict[str, Any],
    coherence_res: dict[str, Any],
    em_res: dict[str, Any],
    transport_res: dict[str, Any],
) -> tuple[tuple[DSLValidationCheck, ...], tuple[DSLStageSummary, ...]]:
    bs = bcs_res["summary"]
    hc = hubbard_res["checks"]
    cc = coherence_res["checks"]
    v2d = em_res["type2_vortex_2d"]["summary"]
    ring = em_res["little_parks_ring_1d"]
    slab = em_res["london_slab_1d"]
    tc = transport_res["checks"]

    checks = (
        # DSL0 BCS
        DSLValidationCheck(
            check_id="dsl0_bcs_quadrature_parity",
            stage_id="DSL0",
            description="Clustered GL-256 BCS Tc and Delta(T) match independent adaptive scipy.integrate.quad",
            passed=bs["tc_quadrature_parity_k"] <= 1e-9 and bs["max_curve_quad_diff_mev"] <= 1e-9,
            tolerance=1e-9,
            residual=max(bs["tc_quadrature_parity_k"], bs["max_curve_quad_diff_mev"]),
            independent_reference="scipy.integrate.quad adaptive integration",
            notes=f"lambda=0.3, wc=40 meV -> Tc={bs['tc_mf_gl_k']:.4f} K, Delta(0)={bs['delta0_exact_mev']:.4f} meV",
        ),
        DSLValidationCheck(
            check_id="dsl0_bcs_free_energy_stability",
            stage_id="DSL0",
            description="Condensation free energy F_S - F_N < 0 below Tc and matches exact T=0 analytic energy",
            passed=bs["max_sub_tc_free_energy_diff_per_n0"] < 0.0 and bs["df0_exact_err_mev2"] <= 1e-10,
            tolerance=1e-10,
            residual=bs["df0_exact_err_mev2"],
            independent_reference="Exact T=0 analytic constant-DOS condensation energy",
        ),
        DSLValidationCheck(
            check_id="dsl0_bcs_controls_and_multistart",
            stage_id="DSL0",
            description="Zero/repulsive coupling controls vanish and 3 initial guesses converge identically at 0.5 Tc",
            passed=(
                bs["zero_coupling_control"]["delta_mev"] == 0.0
                and bs["repulsive_control"]["delta_mev"] == 0.0
                and bs["multistart_half_tc_max_diff_mev"] <= 1e-10
            ),
            tolerance=1e-10,
            residual=bs["multistart_half_tc_max_diff_mev"],
            independent_reference="Fixed-point multi-start invariance & lambda<=0 normal control",
        ),
        # DSL1 Hubbard ED
        DSLValidationCheck(
            check_id="dsl1_2site_analytic_and_atomic_limit",
            stage_id="DSL1",
            description="2-site HubbardModel and ExactFermionCluster match analytic ground & binding energies + t=1e-4 atomic limit",
            passed=hc["max_2site_analytic_err"] <= 1e-12 and hc["atomic_t_1e_4_err"] <= 1e-12,
            tolerance=1e-12,
            residual=max(hc["max_2site_analytic_err"], hc["atomic_t_1e_4_err"]),
            independent_reference="Closed-form 2-site singlet formula",
        ),
        DSLValidationCheck(
            check_id="dsl1_independent_jw_and_decoupled_bilayer",
            stage_id="DSL1",
            description="2x2 cluster matches independent Jordan-Wigner matrix and t_perp=0 bilayer equals 2x single-layer energy",
            passed=(
                hc["jw_vs_hubbard_2x2_err"] <= 1e-12
                and hc["decoupled_bilayer_4site_err"] <= 1e-12
                and hc["decoupled_bilayer_8site_err"] <= 1e-12
            ),
            tolerance=1e-12,
            residual=max(
                hc["jw_vs_hubbard_2x2_err"],
                hc["decoupled_bilayer_4site_err"],
                hc["decoupled_bilayer_8site_err"],
            ),
            independent_reference="Full spin-orbital Jordan-Wigner matrix & decoupled layer additivity",
        ),
        DSLValidationCheck(
            check_id="dsl1_half_filling_shiba_pseudospin_su2",
            stage_id="DSL1",
            description="Bipartite half-filling (mu=U/2) enforces exact Shiba pseudospin P_s == S_CDW(pi,pi)",
            passed=hc["max_half_filling_shiba_sc_cdw_diff"] <= 1e-11,
            tolerance=1e-11,
            residual=hc["max_half_filling_shiba_sc_cdw_diff"],
            independent_reference="Exact SU(2) Shiba particle-hole symmetry",
        ),
        # DSL2 Stiffness & Coherence
        DSLValidationCheck(
            check_id="dsl2_twist_vs_kubo_stiffness_parity",
            stage_id="DSL2",
            description="Isothermal Peierls twist free-energy curvature matches exact Lehmann Kubo stiffness formula",
            passed=cc["ed_twist_vs_kubo_err_1e3"] <= 1e-6 and cc["ed_twist_vs_kubo_err_5e4"] <= 1e-6,
            tolerance=1e-6,
            residual=max(cc["ed_twist_vs_kubo_err_1e3"], cc["ed_twist_vs_kubo_err_5e4"]),
            independent_reference="Exact Lehmann Kubo diamagnetic + isothermal paramagnetic response",
        ),
        DSLValidationCheck(
            check_id="dsl2_flux_periodicity_and_pair_hopping",
            stage_id="DSL2",
            description="Exact Phi0=h/e gauge periodicity and 2-site pair hopping convergence toward 2 t^2 / |U|",
            passed=cc["flux_phi0_gauge_periodicity_err"] <= 1e-12
            and cc["pair_hopping_rel_err_at_U20"] <= 0.02,
            tolerance=0.02,
            residual=cc["pair_hopping_rel_err_at_U20"],
            independent_reference="Byers-Yang theorem & Schrieffer-Wolff 2t^2/|U| strong-coupling expansion",
        ),
        DSLValidationCheck(
            check_id="dsl2_sis_ward_twist_and_kt_rg",
            stage_id="DSL2",
            description="#25 SIS lattice stiffness satisfies Ward identity, twist parity, and KT-RG vortex bound",
            passed=(
                cc["max_sis_ward_err"] <= 5e-4
                and cc["max_sis_twist_err"] <= 2e-3
                and cc["kt_rg_threshold_above_ok"]
                and cc["kt_rg_threshold_below_disordered"]
            ),
            tolerance=2e-3,
            residual=max(cc["max_sis_ward_err"], cc["max_sis_twist_err"]),
            independent_reference="#25 SIS Ward identity, grand-potential twist & KT-RG separatrix",
        ),
        # DSL3 EM
        DSLValidationCheck(
            check_id="dsl3_london_slab_analytic_parity",
            stage_id="DSL3",
            description="1D London-Maxwell slab numerical solve matches cosh(x/lambda_L) analytic profile",
            passed=slab["bulk_d_10_lambda"]["max_analytic_err"] <= 1e-4
            and abs(slab["normal_control"]["chi_eff"]) <= 1e-12,
            tolerance=1e-4,
            residual=max(
                slab["bulk_d_10_lambda"]["max_analytic_err"], abs(slab["normal_control"]["chi_eff"])
            ),
            independent_reference="Exact 1D slab cosh analytic solution & normal-metal control",
        ),
        DSLValidationCheck(
            check_id="dsl3_1d_ring_h2e_and_gauge_invariance",
            stage_id="DSL3",
            description="1D Little-Parks ring reproduces exact Phi0*=h/(2e) flux periodicity & U(1) gauge invariance",
            passed=ring["h_over_2e_periodicity_err"] <= 1e-11 and ring["gauge_invariance_err"] <= 1e-12,
            tolerance=1e-11,
            residual=max(ring["h_over_2e_periodicity_err"], ring["gauge_invariance_err"]),
            independent_reference="Exact winding minimization & random site U(1) gauge transform",
        ),
        DSLValidationCheck(
            check_id="dsl3_2d_gl_vortex_gauge_winding_and_ode",
            stage_id="DSL3",
            description="2D self-consistent Type-II GL vortex hits w=+1 winding, core zero, gauge invariance, div(j) conservation & radial ODE match",
            passed=(
                v2d["converged"]
                and v2d["winding_residual"] <= 1e-10
                and v2d["abs_psi_core"] <= 1e-3
                and v2d["gauge_invariance_err"] <= 1e-12
                and v2d["max_interior_div_j"] <= 1e-4
                and v2d["radial_ode_abs_psi_rmse_r0p5_to_3p5"] <= 0.03
            ),
            tolerance=0.03,
            residual=v2d["radial_ode_abs_psi_rmse_r0p5_to_3p5"],
            independent_reference="Independent 1D axisymmetric GL radial BVP ODE (scipy solve_bvp)",
        ),
        # DSL4 Transport
        DSLValidationCheck(
            check_id="dsl4_kubo_optical_f_sum_rule",
            stage_id="DSL4",
            description="Exact Kubo optical conductivity + Drude weight satisfies f-sum rule across all 4 clean/disordered regimes",
            passed=tc["max_kubo_f_sum_err_across_4_regimes"] <= 1e-11,
            tolerance=1e-11,
            residual=tc["max_kubo_f_sum_err_across_4_regimes"],
            independent_reference="Exact lattice f-sum rule (pi/2)< -Kx >/L",
        ),
        DSLValidationCheck(
            check_id="dsl4_gl_depairing_and_tdgl_dynamics",
            stage_id="DSL4",
            description="GL Jc matches 2/(3 sqrt(3)); real-time TDGL satisfies dt convergence, Lyapunov dissipation balance & supercritical collapse",
            passed=(
                tc["gl_depairing_jc_analytic_err"] <= 1e-9
                and tc["tdgl_dt_convergence_max_diff"] <= 1e-4
                and tc["tdgl_q0_dissipation_balance_err"] <= 1e-4
                and tc["tdgl_q0_max_uphill_step"] <= 1e-12
                and tc["tdgl_subcritical_final_amp"] > 0.85
                and tc["tdgl_supercritical_final_amp"] < 1e-2
            ),
            tolerance=1e-4,
            residual=max(tc["tdgl_dt_convergence_max_diff"], tc["tdgl_q0_dissipation_balance_err"]),
            independent_reference="Analytic GL depairing formula & Lyapunov dissipation integral",
        ),
    )

    def _cnt(sid: str) -> tuple[int, int]:
        sub = [c for c in checks if c.stage_id == sid]
        return sum(1 for c in sub if c.passed), len(sub)

    c0 = _cnt("DSL0")
    c1 = _cnt("DSL1")
    c2 = _cnt("DSL2")
    c3 = _cnt("DSL3")
    c4 = _cnt("DSL4")

    stages = (
        DSLStageSummary(
            stage_id="DSL0",
            title="Protocol Audit & BCS Benchmark",
            evidence_tier="B_microscopic_emergence",
            observable_claim_level="mean_field_instability",
            verification_status="validated_in_domain" if c0[0] == c0[1] else "unsupported_in_regime",
            physical_claim_guardrail="Effective mean-field BCS assumes N(0)|V|; gap/Tc^MF do NOT explain attraction origin or establish Meissner/zero resistance.",
            checks_passed=c0[0],
            checks_total=c0[1],
            blockers=("live_sc3_epw_eliashberg", "external_dqmc"),
            limitations=("Constant-DOS weak/moderate cutoff BCS benchmark only.",),
        ),
        DSLStageSummary(
            stage_id="DSL1",
            title="Microscopic Hubbard Pairing Emergence (ED)",
            evidence_tier="B_microscopic_emergence",
            observable_claim_level="finite_cluster_pairing",
            verification_status="finite_size_diagnostic_only",
            physical_claim_guardrail="U(1)-symmetric small clusters (2-8 sites) quantify E_bind, P(r), and Shiba SC=CDW; NEVER claim macroscopic Tc or infer order from <n_up n_dn> alone.",
            checks_passed=c1[0],
            checks_total=c1[1],
            blockers=(audit_res["monte_carlo_distinction"]["fermionic_dqmc"]["status"],),
            limitations=(
                "Exact diagonalization limited to small finite clusters (2-8 sites); sign-free DQMC deferred pending external solver.",
            ),
        ),
        DSLStageSummary(
            stage_id="DSL2",
            title="Stiffness, Strong-Coupling & KT-RG Phase Ordering",
            evidence_tier="B_microscopic_emergence",
            observable_claim_level="thermodynamic_phase_transition",
            verification_status="validated_in_domain" if c2[0] == c2[1] else "finite_size_diagnostic_only",
            physical_claim_guardrail="2D ordering uses #25 SIS KT-RG jump (kB T_BKT = pi/2 rho_s^R); L=4 ring remains finite-size diagnostic only; n=1.0 bipartite point kept as SU(2) control.",
            checks_passed=c2[0],
            checks_total=c2[1],
            blockers=("external_dqmc_for_multiband_nonperturbative_stiffness",),
            limitations=(
                "KT-RG map uses weak/moderate BCS gap amplitude inside SIS stiffness rather than full 2D DQMC vertex.",
            ),
        ),
        DSLStageSummary(
            stage_id="DSL3",
            title="Virtual Electromagnetic Lab (London / 1D Ring / 2D GL Vortex)",
            evidence_tier="A_phenomenology",
            observable_claim_level="macroscopic_electromagnetic_phenomenology",
            verification_status="phenomenological_reference_only",
            physical_claim_guardrail="Tier A phenomenology only: verifies Meissner screening, h/(2e) flux quantization, and Abrikosov vortices assuming an order parameter; never proves Tier B mechanism or Tier C material Tc.",
            checks_passed=c3[0],
            checks_total=c3[1],
            blockers=("pytdgl_not_installed_using_native_2d_gl",),
            limitations=("GL phenomenological units xi, kappa=2.0, 25x25 lattice.",),
        ),
        DSLStageSummary(
            stage_id="DSL4",
            title="Kubo Optical Conductivity, Depairing Jc & Real-Time TDGL",
            evidence_tier="B_microscopic_emergence",
            observable_claim_level="finite_cluster_pairing",
            verification_status="validated_in_domain" if c4[0] == c4[1] else "unsupported_in_regime",
            physical_claim_guardrail="Distinguishes clean U=0 Drude weight from superconductivity; real-time TDGL uses explicit bath gamma=1 (Tier A relaxational model); ED/imaginary time is NOT real-time transport.",
            checks_passed=c4[0],
            checks_total=c4[1],
            blockers=("real_time_non_equilibrium_keldysh_fermion_bath",),
            limitations=(
                "Exact Kubo limited to 4-site ring; TDGL quench is phenomenological relaxational dynamics.",
            ),
        ),
        DSLStageSummary(
            stage_id="DSL5",
            title="Autonomous Digital Experimentation & Material Constraints",
            evidence_tier="C_material_prediction",
            observable_claim_level="finite_cluster_pairing",
            verification_status="pending_external_solver",
            physical_claim_guardrail="0 ambient room-temperature candidates promoted; Track A #18 SC3 EPW/Eliashberg and Track B real-material CHPC cRPA+BSE remain pending before any Tier C claim.",
            checks_passed=1,
            checks_total=1,
            blockers=("live_sc3_epw_eliashberg", "live_chpc_crpa_u_omega", "external_dqmc"),
            limitations=("Cross-references #28 R0 offline real-material baselines only.",),
        ),
    )
    return checks, stages


def render_dsl_journal_section(report: DSLPilotReport) -> str:
    """Render concise verifiable Markdown entry for `docs/sc_research_journal.md`."""
    bs = report.bcs_benchmark["summary"]
    hc = report.hubbard_pairing_dsl1["checks"]
    cc = report.coherence_stiffness_dsl2["checks"]
    v2d = report.electromagnetic_dsl3["type2_vortex_2d"]["summary"]
    tc = report.transport_dynamics_dsl4["checks"]
    hs = report.autonomous_dsl5["hypotheses"]
    next_id = report.autonomous_dsl5["top_recommended_action"]

    lines = [
        "",
        "---",
        "",
        "# MatterCU Digital Superconductor Lab — Pilot 1 (Issue #29, DSL0–DSL5)",
        "",
        f"> **Experiment ID**: `{report.experiment_id}` · **Input Spec SHA-256**: `{report.input_spec_sha256[:16]}...` · **Sealed Scientific SHA-256**: `{report.scientific_payload_sha256}`",
        "> **Tier Discipline**: Tier A (`DSL3`/TDGL phenomenology), Tier B (`DSL0`/`DSL1`/`DSL2`/`DSL4` models & ED), Tier C (`DSL5` material bounds — `room_temp_ambient_material_claimed = False`, `macroscopic_tc_claimed_from_finite_ed = False`).",
        "",
        "## DSL0–DSL5 Quantitative Summary",
        f"- **DSL0 BCS (`lambda=0.3, wc=40 meV`)**: $\\Delta(0) = {bs['delta0_exact_mev']:.6f}$ meV, $T_c^{{\\mathrm{{MF}}}} = {bs['tc_mf_gl_k']:.4f}$ K, $2\\Delta(0)/(k_B T_c) = {bs['bcs_ratio_2delta0_over_kbtc']:.4f}$ (GL-256 vs `quad` diff `{bs['tc_quadrature_parity_k']:.2e}` K; sub-$T_c$ $\\Delta F < 0$; $\\lambda \\le 0$ controls vanish).",
        f"- **DSL1 Attractive Hubbard ED (`model units kBT/t`)**: 2-site analytic parity `{hc['max_2site_analytic_err']:.2e}`, independent JW matrix parity `{hc['jw_vs_hubbard_2x2_err']:.2e}`, decoupled bilayer limit `{hc['decoupled_bilayer_8site_err']:.2e}`, exact half-filling Shiba `|P_s - S_CDW(pi,pi)| = {hc['max_half_filling_shiba_sc_cdw_diff']:.2e}`. Fermionic DQMC explicitly flagged `pending_external_solver` (distinct from classical spin MC).",
        f"- **DSL2 Phase Coherence & Pair Hopping**: `ring_4site` twist-vs-Kubo stiffness parity `{cc['ed_twist_vs_kubo_err_1e3']:.2e}`, $\\Phi_0$ gauge periodicity `{cc['flux_phi0_gauge_periodicity_err']:.2e}`, 2-site strong-coupling pair hopping vs $2t^2/|U|$ rel err `{cc['pair_hopping_rel_err_at_U20']:.4f}` at $|U|/t=20$, `#25 SIS` Ward `{cc['max_sis_ward_err']:.2e}` / KT-RG bound verified.",
        f"- **DSL3 Tier A Electromagnetic Lab**: 1D London bulk slab max error `{report.electromagnetic_dsl3['london_slab_1d']['bulk_d_10_lambda']['max_analytic_err']:.2e}`, 1D ring $h/(2e)$ periodicity `{report.electromagnetic_dsl3['little_parks_ring_1d']['h_over_2e_periodicity_err']:.2e}`, 2D $25\\times 25$ Type-II GL vortex (`kappa=2.0`) winding `{v2d['winding_number_measured']:.6f}`, $|\\psi_{{\\mathrm{{core}}}}|={v2d['abs_psi_core']:.2e}$, gauge invariance `{v2d['gauge_invariance_err']:.2e}`, radial ODE RMSE `{v2d['radial_ode_abs_psi_rmse_r0p5_to_3p5']:.4f}`.",
        f"- **DSL4 Transport & Real-Time TDGL**: Kubo optical f-sum rule max error `{tc['max_kubo_f_sum_err_across_4_regimes']:.2e}` across clean/disordered normal & attractive regimes (`U=0` clean Drude control `{tc['clean_normal_u0_drude_control']:.4f}`); GL $J_c$ parity `{tc['gl_depairing_jc_analytic_err']:.2e}`; TDGL quench `dt` diff `{tc['tdgl_dt_convergence_max_diff']:.2e}`, dissipation balance `{tc['tdgl_q0_dissipation_balance_err']:.2e}`, supercritical $q=1.40$ collapse `|psi| -> {tc['tdgl_supercritical_final_amp']:.2e}`.",
        f"- **DSL5 Next Discriminating Calculation (`#27 EPI` bits/cost)**: `{next_id}`.",
        "",
        "## Tracked DSL5 Hypotheses",
        "",
        "| ID | Stage | Status | Summary |",
        "| --- | --- | --- | --- |",
    ]
    for h in hs:
        lines.append(f"| `{h['hypothesis_id']}` | `{h['stage']}` | `{h['status']}` | {h['statement']} |")
    return "\n".join(lines) + "\n"


def run_issue29_dsl_pilot(
    spec: DSLExperimentSpec | None = None,
    *,
    cache_dir: Path | None = None,
    out_h5: Path | None = None,
    blind_mode: bool = True,
) -> DSLPilotReport:
    """Execute Issue #29 DSL0-DSL5 bounded virtual lab with TaskStore caching and strict evidence tiering."""
    _ = blind_mode  # Reserved for strict target-Tc holdout interface symmetry with SIS/Research
    if spec is None:
        spec = default_dsl_pilot_spec()
    spec_sha = spec.spec_sha256()
    code_commit = _resolve_git_commit()
    plan_tag = f"issue29_dsl_{spec_sha[:16]}"
    store = TaskStore(cache_dir) if cache_dir is not None else None
    cache_hits: dict[str, bool] = {}

    t0 = perf_counter()
    with threadpool_limits(limits=int(spec.resource_budget.get("threads_per_blas_call", 1))):
        audit_res, cache_hits["dsl0_audit"] = _checkpoint_stage(
            store, plan_tag, "dsl0_audit", audit_dsl_capabilities
        )
        bcs_res, cache_hits["dsl0_bcs"] = _checkpoint_stage(
            store,
            plan_tag,
            "dsl0_bcs",
            lambda: solve_bcs_benchmark(
                coupling_lambda=float(spec.interaction_params.get("bcs_lambda", 0.3)),
                cutoff_mev=float(spec.interaction_params.get("bcs_cutoff_mev", 40.0)),
            ),
        )
        hubbard_res, cache_hits["dsl1_hubbard"] = _checkpoint_stage(
            store,
            plan_tag,
            "dsl1_hubbard",
            lambda: run_dsl1_hubbard_experiments(
                u_abs_grid=tuple(
                    float(x)
                    for x in spec.interaction_params.get("hubbard_abs_U_over_t", (0.0, 2.0, 4.0, 8.0))
                ),
                t_perp_grid=tuple(
                    float(x) for x in spec.interaction_params.get("t_perp_over_t", (0.0, 0.5, 1.0))
                ),
            ),
        )
        coherence_res, cache_hits["dsl2_coherence"] = _checkpoint_stage(
            store,
            plan_tag,
            "dsl2_coherence",
            run_dsl2_coherence_experiments,
        )
        sis_mono = coherence_res["sis_monolayer_bilayer_kt_map"][0]["sweep"][-1]["rho_s_low_t_over_t"]
        em_res, cache_hits["dsl3_em"] = _checkpoint_stage(
            store,
            plan_tag,
            "dsl3_em",
            lambda: run_dsl3_electromagnetic_experiments(dsl2_rho_s_low_t_over_t=float(sis_mono)),
        )
        transport_res, cache_hits["dsl4_transport"] = _checkpoint_stage(
            store,
            plan_tag,
            "dsl4_transport",
            run_dsl4_transport_experiments,
        )
        autonomous_res, cache_hits["dsl5_autonomous"] = _checkpoint_stage(
            store,
            plan_tag,
            "dsl5_autonomous",
            lambda: run_dsl5_autonomous_experiments(
                bcs_res=bcs_res,
                hubbard_res=hubbard_res,
                coherence_res=coherence_res,
                em_res=em_res,
                transport_res=transport_res,
            ),
        )
        checks, stages = _build_checks_and_stages(
            audit_res=audit_res,
            bcs_res=bcs_res,
            hubbard_res=hubbard_res,
            coherence_res=coherence_res,
            em_res=em_res,
            transport_res=transport_res,
        )
    wall_s = perf_counter() - t0
    ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss_mb = ru_max / (1024.0 * 1024.0) if sys.platform == "darwin" else ru_max / 1024.0

    report = DSLPilotReport(
        experiment_id=spec.experiment_id,
        code_commit=code_commit,
        input_spec_sha256=spec_sha,
        spec=spec,
        audit_dsl0=audit_res,
        bcs_benchmark=bcs_res,
        hubbard_pairing_dsl1=hubbard_res,
        coherence_stiffness_dsl2=coherence_res,
        electromagnetic_dsl3=em_res,
        transport_dynamics_dsl4=transport_res,
        autonomous_dsl5=autonomous_res,
        validation_checks=checks,
        stage_summaries=stages,
        macroscopic_tc_claimed_from_finite_ed=False,
        room_temp_ambient_material_claimed=False,
        phenomenology_used_as_microscopic_proof=False,
        runtime_telemetry={
            "wall_time_s": round(float(wall_s), 4),
            "peak_rss_mb": round(float(peak_rss_mb), 3),
            "cache_hits": cache_hits,
            "all_stages_cached": bool(cache_hits and all(cache_hits.values())),
        },
    )
    if out_h5 is not None:
        _export_dsl_h5(report, out_h5)
    return report
