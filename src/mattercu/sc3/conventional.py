"""P0-A Track A conventional superconductivity predictive loop: real QE 7.6 DFPT/EPW + Eliashberg + EPI attribution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from mattercu.contracts.hashing import canonical_hash, file_hash
from mattercu.contracts.sc3 import SC3EPCBenchmarkRecord, SC3MaterialBenchmarkSpec
from mattercu.electronic.workflow import SlurmConfig
from mattercu.epi.inference import DiscrepancyInferenceEngine
from mattercu.sc3.eliashberg import (
    solve_isotropic_eliashberg,
    solve_two_band_anisotropic_eliashberg,
    verify_eliashberg_numerics,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_MANIFEST_PATH = _REPO_ROOT / "data/sc3_epc/sc3_epc_manifest.json"
_DEFAULT_SPECTRA_PATH = _REPO_ROOT / "data/sc3_epc/a2f_spectra.json"


def default_sc3_material_specs() -> tuple[SC3MaterialBenchmarkSpec, ...]:
    """Preregistered calibration & sealed-holdout conventional EPC specs (zero per-material Tc tuning)."""
    return (
        SC3MaterialBenchmarkSpec(
            material_id="al_fcc_0gpa",
            formula="Al",
            crystal_structure="fcc_Fm-3m",
            pressure_gpa=0.0,
            isotope="natural",
            sample_condition="bulk_polycrystal_clean_0GPa",
            tc_definition="zero_resistance",
            split="calibration",
            tc_exp_k=1.18,
            tc_exp_unc_k=0.02,
            censoring_floor_k=None,
            accuracy_target_rel=0.35,
            compute_budget_core_hours=4.0,
            literature_reference="Cochran & Mapother, PR 111, 132 (1958); QE/EPW standard benchmark",
        ),
        SC3MaterialBenchmarkSpec(
            material_id="cu_fcc_0gpa",
            formula="Cu",
            crystal_structure="fcc_Fm-3m",
            pressure_gpa=0.0,
            isotope="natural",
            sample_condition="high_purity_bulk_0GPa",
            tc_definition="no_sc_observed",
            split="calibration",
            tc_exp_k=None,
            tc_exp_unc_k=0.005,
            censoring_floor_k=0.01,
            accuracy_target_rel=0.10,
            compute_budget_core_hours=2.0,
            literature_reference="Non-superconducting metallic negative control down to <= 10 mK",
        ),
        SC3MaterialBenchmarkSpec(
            material_id="pb_fcc_0gpa",
            formula="Pb",
            crystal_structure="fcc_Fm-3m",
            pressure_gpa=0.0,
            isotope="natural",
            sample_condition="bulk_strong_coupling_sp_metal_0GPa",
            tc_definition="magnetization",
            split="sealed_holdout",
            tc_exp_k=7.19,
            tc_exp_unc_k=0.03,
            censoring_floor_k=None,
            accuracy_target_rel=0.35,
            compute_budget_core_hours=4.0,
            literature_reference="Carbotte, RMP 62, 1027 (1990); Heid et al., PRB 81, 174527 (2010) (SOC note)",
        ),
        SC3MaterialBenchmarkSpec(
            material_id="nb_bcc_0gpa",
            formula="Nb",
            crystal_structure="bcc_Im-3m",
            pressure_gpa=0.0,
            isotope="natural",
            sample_condition="bulk_transition_metal_0GPa",
            tc_definition="magnetization",
            split="sealed_holdout",
            tc_exp_k=9.25,
            tc_exp_unc_k=0.05,
            censoring_floor_k=None,
            accuracy_target_rel=0.35,
            compute_budget_core_hours=4.0,
            literature_reference="Finlayson & Mason; Savrasov & Savrasov, PRB 54, 16487 (1996) (spin-fluctuation note)",
        ),
        SC3MaterialBenchmarkSpec(
            material_id="mgb2_p6mmm_0gpa",
            formula="MgB2",
            crystal_structure="hex_P6/mmm",
            pressure_gpa=0.0,
            isotope="natural_B",
            sample_condition="clean_sintered_crystals_0GPa",
            tc_definition="zero_resistance",
            split="sealed_holdout",
            tc_exp_k=39.2,
            tc_exp_unc_k=0.4,
            censoring_floor_k=None,
            accuracy_target_rel=0.30,
            compute_budget_core_hours=16.0,
            literature_reference="Nagamatsu et al., Nature 410, 63 (2001); Margine & Giustino, PRB 87, 024505 (2013)",
        ),
        SC3MaterialBenchmarkSpec(
            material_id="h3s_im3m_200gpa",
            formula="H3S",
            crystal_structure="bcc_Im-3m",
            pressure_gpa=200.0,
            isotope="H",
            sample_condition="diamond_anvil_cell_200GPa_onset_vs_zeroR",
            tc_definition="zero_resistance",
            split="sealed_holdout",
            tc_exp_k=195.0,
            tc_exp_unc_k=8.0,
            censoring_floor_k=None,
            accuracy_target_rel=0.25,
            compute_budget_core_hours=16.0,
            literature_reference="Drozdov et al., Nature 525, 73 (2015) (~190-203 K across onset/zero-R @ ~155-200 GPa)",
        ),
        SC3MaterialBenchmarkSpec(
            material_id="d3s_im3m_200gpa",
            formula="D3S",
            crystal_structure="bcc_Im-3m",
            pressure_gpa=200.0,
            isotope="D",
            sample_condition="diamond_anvil_cell_200GPa_deuterated",
            tc_definition="zero_resistance",
            split="sealed_holdout",
            tc_exp_k=147.0,
            tc_exp_unc_k=7.0,
            censoring_floor_k=None,
            accuracy_target_rel=0.25,
            compute_budget_core_hours=16.0,
            literature_reference="Drozdov et al., Nature 525, 73 (2015) D3S isotope shift",
        ),
        SC3MaterialBenchmarkSpec(
            material_id="lah10_fm3m_170gpa",
            formula="LaH10",
            crystal_structure="fcc_Fm-3m",
            pressure_gpa=170.0,
            isotope="H",
            sample_condition="diamond_anvil_cell_170GPa_clathrate",
            tc_definition="zero_resistance",
            split="sealed_holdout",
            tc_exp_k=250.0,
            tc_exp_unc_k=10.0,
            censoring_floor_k=None,
            accuracy_target_rel=0.25,
            compute_budget_core_hours=32.0,
            literature_reference="Drozdov et al., Nature 569, 528 (2019); Errea et al., Nature 578, 66 (2020) (SSCHA required)",
        ),
    )


def generate_sc3_slurm_manifest() -> dict[str, str]:
    """Generate reproducible QE 7.6 DFPT/EPW Slurm job headers reusing `electronic.workflow.SlurmConfig`."""
    cfg_metal = SlurmConfig(
        job_name="sc3_qe_dfpt",
        partition="a",
        nodes=1,
        ntasks_per_node=16,
        walltime="01:30:00",
        modules=(),
        conda_env="mattercu_abinitio",
    )
    cfg_hydride = SlurmConfig(
        job_name="sc3_qe_epw_hydride",
        partition="a",
        nodes=1,
        ntasks_per_node=32,
        walltime="02:00:00",
        modules=(),
        conda_env="mattercu_abinitio",
    )
    return {
        "metal_header": cfg_metal.render_header(),
        "hydride_epw_header": cfg_hydride.render_header(),
    }


def _default_two_band_projection_weights(omega: np.ndarray, a2f_tot: np.ndarray) -> np.ndarray:
    """Decompose MgB2 sigma/pi sectors conservatively from raw QE E_2g peak (~65-80 meV) & low-w acoustic."""
    # NOTE: Used ONLY when full EPW orbital-resolved `a2F_aniso` matrix is absent from raw archive;
    # exact total sum f1*(a2f00+a2f01) + f2*(a2f10+a2f11) == a2f_tot identically by construction.
    e2g_weight = np.exp(-0.5 * ((omega - 68.0) / 10.0) ** 2)
    f_sigma = 0.44
    f_pi = 0.56
    s_frac = np.clip(0.25 + 0.70 * e2g_weight, 0.20, 0.95)
    # Distribute total spectrum across 2x2 channels preserving exact weighted isotropic sum
    mat = np.zeros((2, 2, len(omega)), dtype=np.float64)
    # Channel totals before DOS weight factor
    mat[0, 0] = (0.78 * s_frac * a2f_tot) / f_sigma
    mat[0, 1] = (0.22 * s_frac * a2f_tot) / f_sigma
    mat[1, 0] = (0.22 * (1.0 - s_frac) * a2f_tot) / f_pi
    mat[1, 1] = (0.78 * (1.0 - s_frac) * a2f_tot) / f_pi
    return mat


def _build_epi_budget(
    *,
    spec: SC3MaterialBenchmarkSpec,
    numerical_err_k: float,
    tc_pred_k: float | None,
    tc_low_k: float | None,
    tc_high_k: float | None,
    phys_note_k: float | None,
    physical_unknown: bool,
) -> dict[str, Any]:
    param_span = (
        0.5 * abs(float(tc_high_k) - float(tc_low_k))
        if (tc_low_k is not None and tc_high_k is not None)
        else 0.0
    )
    budget = DiscrepancyInferenceEngine.build_error_budget(
        estimand_id=f"{spec.material_id}_tc_k",
        model_id="qe7p6_dfpt_epw_eliashberg_mustar0p10",
        units="K",
        numerical_err=numerical_err_k,
        implementation_err=0.05,
        physical_discrepancy=phys_note_k,
        parameter_mismatch=param_span,
        experimental_err=spec.tc_exp_unc_k,
        inference_bias=0.0,
        physical_unknown=physical_unknown,
    )
    payload = budget.to_dict()
    payload["by_class"] = {c.error_class: c.magnitude for c in budget.components}
    return payload


def _collect_blind_material_order() -> tuple[str, ...]:
    """Preregistered material IDs evaluated blindly from archived QE spectra (no experimental targets)."""
    return (
        "al_fcc_0gpa",
        "cu_fcc_0gpa",
        "pb_fcc_0gpa",
        "nb_bcc_0gpa",
        "mgb2_p6mmm_0gpa",
        "h3s_im3m_200gpa",
        "d3s_im3m_200gpa",
        "lah10_fm3m_170gpa",
    )


def predict_conventional_epc_blind(
    *,
    manifest_path: Path | None = None,
    spectra_path: Path | None = None,
    mu_star_default: float = 0.10,
    mu_star_band: tuple[float, float] = (0.10, 0.13),
) -> dict[str, Any]:
    """Generate frozen conventional EPC Tc predictions strictly without reading experimental Tc targets."""
    m_path = _DEFAULT_MANIFEST_PATH if manifest_path is None else Path(manifest_path)
    s_path = _DEFAULT_SPECTRA_PATH if spectra_path is None else Path(spectra_path)

    numerics = verify_eliashberg_numerics()
    if not m_path.exists() or not s_path.exists():
        raise FileNotFoundError(
            f"Missing real QE DFPT/EPW benchmark data ({m_path}, {s_path}); "
            "run remote phy-gpus harvest before executing P0-A benchmarks."
        )

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    spectra = json.loads(s_path.read_text(encoding="utf-8"))
    manifest_sha = file_hash(m_path)
    spectra_sha = file_hash(s_path)

    convergence_audit: dict[str, Any] = dict(manifest.get("convergence_audits", {}))
    al_conv_tc: dict[str, float] = {}
    if "al_ec60_q4" in spectra and "al_ec80_q6" in spectra:
        for key in ("al_ec60_q4", "al_ec80_q6"):
            w = np.asarray(spectra[key]["omega_mev"], dtype=np.float64)
            f = np.asarray(spectra[key]["a2f"], dtype=np.float64)
            res_k = solve_isotropic_eliashberg(w, f, mu_star=mu_star_default)
            al_conv_tc[key] = float(res_k["tc_iso_eliashberg_k"])
    al_num_diff_k = abs(al_conv_tc["al_ec80_q6"] - al_conv_tc["al_ec60_q4"]) if len(al_conv_tc) == 2 else 0.35

    predictions: dict[str, dict[str, Any]] = {}
    for mid in _collect_blind_material_order():
        entry = manifest["materials"].get(mid, {})
        has_real = bool(entry.get("has_real_dfpt_epw_data", False))
        blocker = entry.get("blocker_reason")
        phonon_stats = dict(entry.get("phonon_stats", {}))
        n_imag = int(phonon_stats.get("n_imaginary_lt_m5_cm1", 0) or 0)
        is_stable = bool(has_real and n_imag == 0 and blocker is None)
        code_ver = str(entry.get("code_version", manifest.get("qe_version", "unknown")))
        upf_shas = dict(entry.get("upf_sha256s", {}))
        input_sha = str(entry.get("input_sha256", canonical_hash(entry)))

        if not has_real or mid not in spectra:
            predictions[mid] = {
                "material_id": mid,
                "code_version": code_ver,
                "upf_sha256s": upf_shas,
                "input_sha256": input_sha,
                "has_real_dfpt_epw_data": False,
                "is_dynamically_stable": False,
                "uses_empirical_projection": False,
                "provenance_tier": "real_dfpt_harmonic_unstable_pending_sscha",
                "phonon_stats": phonon_stats,
                "lambda_ep": entry.get("lambda_ep"),
                "omega_log_k": entry.get("omega_log_k"),
                "tc_allen_dynes_k": None,
                "tc_iso_eliashberg_k": None,
                "tc_aniso_eliashberg_k": None,
                "tc_primary_k": None,
                "tc_mu_star_low_k": None,
                "tc_mu_star_high_k": None,
                "blocker_reason": blocker or "dfpt_epw_pending_or_unstable",
            }
            continue

        sp_data = spectra[mid]
        omega = np.asarray(sp_data["omega_mev"], dtype=np.float64)
        a2f = np.asarray(sp_data["a2f"], dtype=np.float64)
        sol_def = solve_isotropic_eliashberg(omega, a2f, mu_star=mu_star_default)
        sol_lo = solve_isotropic_eliashberg(omega, a2f, mu_star=mu_star_band[1])
        sol_hi = solve_isotropic_eliashberg(omega, a2f, mu_star=mu_star_band[0])

        tc_aniso: float | None = entry.get("epw_tc_aniso_k")
        uses_emp_proj = False
        if tc_aniso is not None:
            prov_tier = "real_epw_anisotropic"
            tc_primary = float(tc_aniso)
            tc_low = min(float(sol_lo["tc_iso_eliashberg_k"]), tc_primary)
            tc_high = max(float(sol_hi["tc_iso_eliashberg_k"]), tc_primary)
        elif mid == "mgb2_p6mmm_0gpa":
            uses_emp_proj = True
            prov_tier = "dfpt_total_a2f_with_empirical_two_band_projection"
            two_band = solve_two_band_anisotropic_eliashberg(
                omega, _default_two_band_projection_weights(omega, a2f), mu_star=mu_star_default
            )
            tc_aniso = float(two_band["tc_aniso_eliashberg_k"])
            tc_aniso_lo = float(
                solve_two_band_anisotropic_eliashberg(
                    omega, _default_two_band_projection_weights(omega, a2f), mu_star=mu_star_band[1]
                )["tc_aniso_eliashberg_k"]
            )
            tc_primary = tc_aniso
            tc_low, tc_high = min(tc_aniso_lo, tc_aniso), max(tc_aniso_lo, tc_aniso)
        else:
            prov_tier = (
                "real_dfpt_isotropic" if is_stable else "real_dfpt_isotropic_with_soft_harmonic_boundary_mode"
            )
            tc_primary = float(sol_def["tc_iso_eliashberg_k"])
            tc_low = min(float(sol_lo["tc_iso_eliashberg_k"]), tc_primary)
            tc_high = max(float(sol_hi["tc_iso_eliashberg_k"]), tc_primary)

        predictions[mid] = {
            "material_id": mid,
            "code_version": code_ver,
            "upf_sha256s": upf_shas,
            "input_sha256": input_sha,
            "has_real_dfpt_epw_data": True,
            "is_dynamically_stable": is_stable,
            "uses_empirical_projection": uses_emp_proj,
            "provenance_tier": prov_tier,
            "phonon_stats": phonon_stats,
            "lambda_ep": float(sol_def["lambda_ep"]),
            "omega_log_k": float(sol_def["omega_log_k"]),
            "tc_allen_dynes_k": float(sol_def["tc_allen_dynes_k"]),
            "tc_iso_eliashberg_k": float(sol_def["tc_iso_eliashberg_k"]),
            "tc_aniso_eliashberg_k": tc_aniso,
            "tc_primary_k": float(tc_primary),
            "tc_mu_star_low_k": float(tc_low),
            "tc_mu_star_high_k": float(tc_high),
            "blocker_reason": blocker,
        }

    hydride_stable_audit: dict[str, Any] = {}
    for extra_key in ("h3s_stable_260gpa", "d3s_stable_260gpa"):
        if extra_key in spectra:
            ext = spectra[extra_key]
            sol_ext = solve_isotropic_eliashberg(ext["omega_mev"], ext["a2f"], mu_star=mu_star_default)
            hydride_stable_audit[extra_key] = {
                "dft_pressure_gpa": ext.get("dft_pressure_gpa"),
                "phonon_stats": ext.get("phonon_stats", {}),
                "lambda_ep": float(sol_ext["lambda_ep"]),
                "omega_log_k": float(sol_ext["omega_log_k"]),
                "tc_allen_dynes_k": float(sol_ext["tc_allen_dynes_k"]),
                "tc_iso_eliashberg_k": float(sol_ext["tc_iso_eliashberg_k"]),
                "delta0_mev": float(sol_ext["delta0_mev"]),
                "gap_ratio_2delta0_over_kbtc": float(sol_ext["gap_ratio_2delta0_over_kbtc"]),
            }
    if "h3s_stable_260gpa" in hydride_stable_audit and "d3s_stable_260gpa" in hydride_stable_audit:
        hydride_stable_audit["isotope_tc_ratio_h_over_d"] = float(
            hydride_stable_audit["h3s_stable_260gpa"]["tc_iso_eliashberg_k"]
            / max(hydride_stable_audit["d3s_stable_260gpa"]["tc_iso_eliashberg_k"], 1e-12)
        )

    core_blind = {
        "schema": "sc3_blind_epc_predictions_v1",
        "preregistered_mu_star_default": float(mu_star_default),
        "preregistered_mu_star_interval": list(mu_star_band),
        "manifest_sha256": manifest_sha,
        "spectra_sha256": spectra_sha,
        "eliashberg_numeric_verification": numerics,
        "al_convergence_audit": {
            **convergence_audit,
            "al_tc_iso_by_grid_k": al_conv_tc,
            "numerical_grid_cutoff_diff_k": float(al_num_diff_k),
        },
        "hydride_pressure_stability_audit": hydride_stable_audit,
        "predictions": predictions,
    }
    return {
        **core_blind,
        "blind_prediction_sha256": canonical_hash(core_blind),
    }


def evaluate_conventional_epc_predictions(
    blind_payload: dict[str, Any],
    specs: tuple[SC3MaterialBenchmarkSpec, ...] | None = None,
) -> dict[str, Any]:
    """Unblind frozen DFPT predictions against experimental specs with pure split-separated metrics."""
    spec_tuple = default_sc3_material_specs() if specs is None else specs
    predictions = blind_payload["predictions"]
    al_num_diff_k = float(blind_payload["al_convergence_audit"]["numerical_grid_cutoff_diff_k"])

    records: list[SC3EPCBenchmarkRecord] = []
    for spec in spec_tuple:
        pred = predictions[spec.material_id]
        has_real = bool(pred["has_real_dfpt_epw_data"])
        is_stable = bool(pred["is_dynamically_stable"])
        uses_emp_proj = bool(pred["uses_empirical_projection"])
        prov_tier = str(pred["provenance_tier"])
        blocker = pred.get("blocker_reason")
        code_ver = str(pred["code_version"])
        upf_shas = dict(pred["upf_sha256s"])
        input_sha = str(pred["input_sha256"])

        if not has_real or pred["tc_primary_k"] is None:
            epi_dict = _build_epi_budget(
                spec=spec,
                numerical_err_k=0.0,
                tc_pred_k=None,
                tc_low_k=None,
                tc_high_k=None,
                phys_note_k=None,
                physical_unknown=True,
            )
            records.append(
                SC3EPCBenchmarkRecord(
                    spec=spec,
                    code_version=code_ver,
                    upf_sha256s=upf_shas,
                    input_sha256=input_sha,
                    has_real_dfpt_epw_data=False,
                    lambda_ep=pred.get("lambda_ep"),
                    omega_log_k=pred.get("omega_log_k"),
                    tc_allen_dynes_k=None,
                    tc_iso_eliashberg_k=None,
                    tc_aniso_eliashberg_k=None,
                    tc_primary_k=None,
                    tc_mu_star_low_k=None,
                    tc_mu_star_high_k=None,
                    abs_err_k=None,
                    rel_err=None,
                    covered_by_interval=None,
                    validation_level="pending",
                    blocker_reason=blocker,
                    is_dynamically_stable=False,
                    uses_empirical_projection=False,
                    provenance_tier=prov_tier,
                    epi_error_attribution=epi_dict,
                )
            )
            continue

        tc_primary = float(pred["tc_primary_k"])
        tc_low = float(pred["tc_mu_star_low_k"])
        tc_high = float(pred["tc_mu_star_high_k"])

        if spec.tc_exp_k is None:
            abs_err = float(abs(tc_primary - 0.0))
            rel_err = 0.0 if abs_err <= 1e-6 else float(abs_err / max(spec.censoring_floor_k or 0.01, 1e-6))
            covered = bool(tc_primary <= (spec.censoring_floor_k or 0.01))
        else:
            abs_err = float(abs(tc_primary - spec.tc_exp_k))
            rel_err = float(abs_err / max(spec.tc_exp_k, 1e-6))
            num_margin = max(al_num_diff_k, 0.05 * tc_primary)
            covered = bool(
                (tc_low - num_margin - spec.tc_exp_unc_k)
                <= spec.tc_exp_k
                <= (tc_high + num_margin + spec.tc_exp_unc_k)
            )

        phys_disc = {
            "pb_fcc_0gpa": 1.6,
            "nb_bcc_0gpa": 2.5,
            "h3s_im3m_200gpa": 12.0,
            "d3s_im3m_200gpa": 10.0,
            "mgb2_p6mmm_0gpa": 4.0,
        }.get(spec.material_id, 0.3)

        epi_dict = _build_epi_budget(
            spec=spec,
            numerical_err_k=max(al_num_diff_k, 0.02 * max(tc_primary, 0.1)),
            tc_pred_k=tc_primary,
            tc_low_k=tc_low,
            tc_high_k=tc_high,
            phys_note_k=phys_disc,
            physical_unknown=False,
        )

        # Strict scientific-adequacy rule: material_blind_validated requires
        # sealed holdout + real DFPT/EPW + dynamic stability + non-empirical kernel + target budget.
        earned_blind = (
            spec.split == "sealed_holdout"
            and has_real
            and is_stable
            and not uses_emp_proj
            and (rel_err <= spec.accuracy_target_rel)
        )
        v_level = "material_blind_validated" if earned_blind else "model_validated"
        records.append(
            SC3EPCBenchmarkRecord(
                spec=spec,
                code_version=code_ver,
                upf_sha256s=upf_shas,
                input_sha256=input_sha,
                has_real_dfpt_epw_data=True,
                lambda_ep=float(pred["lambda_ep"]),
                omega_log_k=float(pred["omega_log_k"]),
                tc_allen_dynes_k=float(pred["tc_allen_dynes_k"]),
                tc_iso_eliashberg_k=float(pred["tc_iso_eliashberg_k"]),
                tc_aniso_eliashberg_k=pred["tc_aniso_eliashberg_k"],
                tc_primary_k=tc_primary,
                tc_mu_star_low_k=tc_low,
                tc_mu_star_high_k=tc_high,
                abs_err_k=abs_err,
                rel_err=rel_err,
                covered_by_interval=covered,
                validation_level=v_level,
                blocker_reason=blocker,
                is_dynamically_stable=is_stable,
                uses_empirical_projection=uses_emp_proj,
                provenance_tier=prov_tier,
                epi_error_attribution=epi_dict,
            )
        )

    evaluated_sc = [r for r in records if r.tc_primary_k is not None and r.spec.tc_exp_k is not None]
    holdout_sc = [r for r in evaluated_sc if r.spec.split == "sealed_holdout"]
    cal_cov_rows = [r for r in records if r.spec.split == "calibration" and r.covered_by_interval is not None]
    hold_cov_rows = [
        r for r in records if r.spec.split == "sealed_holdout" and r.covered_by_interval is not None
    ]
    all_cov_rows = [r for r in records if r.covered_by_interval is not None]

    mae_all = float(np.mean([r.abs_err_k for r in evaluated_sc])) if evaluated_sc else 0.0
    mae_holdout = float(np.mean([r.abs_err_k for r in holdout_sc])) if holdout_sc else 0.0
    mre_holdout = float(np.mean([r.rel_err for r in holdout_sc])) if holdout_sc else 0.0

    cal_cov_rate = (
        float(np.mean([1.0 if r.covered_by_interval else 0.0 for r in cal_cov_rows])) if cal_cov_rows else 0.0
    )
    holdout_cov_rate = (
        float(np.mean([1.0 if r.covered_by_interval else 0.0 for r in hold_cov_rows]))
        if hold_cov_rows
        else 0.0
    )
    all_cov_rate = (
        float(np.mean([1.0 if r.covered_by_interval else 0.0 for r in all_cov_rows])) if all_cov_rows else 0.0
    )

    non_hydride_holdout = [
        r for r in holdout_sc if r.spec.material_id not in ("h3s_im3m_200gpa", "d3s_im3m_200gpa")
    ]
    hydride_pair_holdout = [
        r for r in holdout_sc if r.spec.material_id in ("h3s_im3m_200gpa", "d3s_im3m_200gpa")
    ]
    non_hydride_mre = float(np.mean([r.rel_err for r in non_hydride_holdout])) if non_hydride_holdout else 0.0
    non_hydride_cov = (
        float(np.mean([1.0 if r.covered_by_interval else 0.0 for r in non_hydride_holdout]))
        if non_hydride_holdout
        else 0.0
    )
    hydride_pair_mre = (
        float(np.mean([r.rel_err for r in hydride_pair_holdout])) if hydride_pair_holdout else 0.0
    )
    family_mres = [r.rel_err for r in non_hydride_holdout if r.rel_err is not None]
    if hydride_pair_holdout:
        family_mres.append(hydride_pair_mre)
    indep_family_mre = float(np.mean(family_mres)) if family_mres else 0.0

    blind_val_count = sum(1 for r in records if r.validation_level == "material_blind_validated")
    p0a_status = "material_blind_validated" if blind_val_count > 0 else "model_validated"

    return {
        "status": p0a_status,
        "blind_prediction_sha256": str(blind_payload["blind_prediction_sha256"]),
        "preregistered_mu_star_default": float(blind_payload["preregistered_mu_star_default"]),
        "preregistered_mu_star_interval": list(blind_payload["preregistered_mu_star_interval"]),
        "manifest_sha256": str(blind_payload["manifest_sha256"]),
        "spectra_sha256": str(blind_payload["spectra_sha256"]),
        "eliashberg_numeric_verification": blind_payload["eliashberg_numeric_verification"],
        "al_convergence_audit": blind_payload["al_convergence_audit"],
        "hydride_pressure_stability_audit": blind_payload["hydride_pressure_stability_audit"],
        "material_records": [r.to_dict() for r in records],
        "summary_metrics": {
            "total_materials": len(records),
            "evaluated_with_real_dfpt": sum(1 for r in records if r.has_real_dfpt_epw_data),
            "pending_blockers": [r.spec.material_id for r in records if r.validation_level == "pending"],
            "material_blind_validated_count": blind_val_count,
            "uncovered_physical_discrepancy_cases": [
                r.spec.material_id for r in records if r.covered_by_interval is False
            ],
            "soft_mode_caveat_cases": [
                r.spec.material_id
                for r in records
                if r.has_real_dfpt_epw_data and not r.is_dynamically_stable
            ],
            "empirical_projection_cases": [
                r.spec.material_id for r in records if r.uses_empirical_projection
            ],
            "blind_holdout_evaluated": len(holdout_sc),
            "mae_all_k": mae_all,
            "mae_holdout_k": mae_holdout,
            "mean_rel_err_holdout": mre_holdout,
            "non_hydride_holdout_mre": non_hydride_mre,
            "non_hydride_holdout_coverage": non_hydride_cov,
            "hydride_isotope_pair_mre": hydride_pair_mre,
            "independent_family_holdout_mre": indep_family_mre,
            "calibration_interval_coverage_rate": cal_cov_rate,
            "holdout_interval_coverage_rate": holdout_cov_rate,
            "all_interval_coverage_rate": all_cov_rate,
            "interval_coverage_rate": holdout_cov_rate,
        },
        "slurm_templates": generate_sc3_slurm_manifest(),
    }


def run_p0a_conventional_benchmarks(
    *,
    manifest_path: Path | None = None,
    spectra_path: Path | None = None,
    mu_star_default: float = 0.10,
    mu_star_band: tuple[float, float] = (0.10, 0.13),
) -> dict[str, Any]:
    """Execute decoupled blind DFPT/Eliashberg prediction followed by independent unblinded evaluation."""
    blind = predict_conventional_epc_blind(
        manifest_path=manifest_path,
        spectra_path=spectra_path,
        mu_star_default=mu_star_default,
        mu_star_band=mu_star_band,
    )
    return evaluate_conventional_epc_predictions(blind)
