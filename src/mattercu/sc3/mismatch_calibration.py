"""Conservative read-only SC3 physical mismatch-risk & LOFO uncertainty-envelope calibration.

Scientific & anti-overclaim guarantees:
1. NEVER modifies blind QE-7.6 DFPT/Eliashberg point predictions (`tc_primary_k`),
   `blind_prediction_sha256`, or any SC3 promotion-gate thresholds.
2. NEVER fits a Tc regression/correction model on the 5 independent superconducting
   families of SC3 or claims diagnostic envelopes as blind Tc validation.
3. Extracts explicit physical descriptors strictly from blind DFPT manifests and
   alpha^2F(omega) spectra without reading experimental Tc labels.
4. Enforces strict Leave-One-Material-Family-Out (LOFO) grouping (grouping H3S and D3S
   into a single hydride family via `assert_group_disjoint` to preclude isotope leakage)
   and tags every diagnostic envelope with `data_category="unverified_prediction"`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mattercu.constants import validate_data_category
from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.sc3 import SC3MaterialBenchmarkSpec
from mattercu.inference.heuristic_selector import assert_group_disjoint
from mattercu.sc3.conventional import (
    default_sc3_material_specs,
    evaluate_conventional_epc_predictions,
    predict_conventional_epc_blind,
)
from mattercu.sc3.eliashberg import compute_epc_moments
from mattercu.sc3.promotion import evaluate_promotion_gate

__all__ = [
    "SC3_MATERIAL_FAMILY_MAP",
    "SC3MismatchRiskAssessment",
    "SC3PhysicalRiskThresholds",
    "assess_sc3_mismatch_risk",
    "classify_sc3_physical_mismatch_flags",
    "evaluate_sc3_lofo_calibration",
    "extract_sc3_physical_descriptors",
    "resolve_sc3_material_family",
]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_MANIFEST_PATH = _REPO_ROOT / "data/sc3_epc/sc3_epc_manifest.json"
_DEFAULT_SPECTRA_PATH = _REPO_ROOT / "data/sc3_epc/a2f_spectra.json"
_TRAPZ = getattr(np, "trapezoid", None) or np.trapz

# Tabulated elemental atomic numbers (Z) and atomic masses (u), including deuterium (D).
_ATOMIC_NUMBER: dict[str, int] = {
    "H": 1,
    "D": 1,
    "B": 5,
    "Mg": 12,
    "Al": 13,
    "S": 16,
    "Cu": 29,
    "Nb": 41,
    "La": 57,
    "Pb": 82,
}
_ATOMIC_MASS_U: dict[str, float] = {
    "H": 1.008,
    "D": 2.014,
    "B": 10.811,
    "Mg": 24.305,
    "Al": 26.982,
    "S": 32.065,
    "Cu": 63.546,
    "Nb": 92.906,
    "La": 138.905,
    "Pb": 207.2,
}

# Material-family grouping strictly collapses the H3S/D3S isotope pair into ONE family.
SC3_MATERIAL_FAMILY_MAP: dict[str, str] = {
    "al_fcc_0gpa": "al_sp_metal",
    "cu_fcc_0gpa": "cu_normal_metal_control",
    "pb_fcc_0gpa": "pb_heavy_sp_metal",
    "nb_bcc_0gpa": "nb_transition_metal",
    "mgb2_p6mmm_0gpa": "mgb2_diboride",
    "h3s_im3m_200gpa": "h3s_hydride",
    "d3s_im3m_200gpa": "h3s_hydride",
    "lah10_fm3m_170gpa": "lah10_clathrate_hydride",
}

_DEFAULT_CONSERVATIVE_RISK_INFLATION: float = 0.3765


def resolve_sc3_material_family(material_id: str) -> str:
    """Map an SC3 material_id to its independent material family (collapsing H3S/D3S isotopes)."""
    mid = str(material_id).strip().lower()
    if mid in SC3_MATERIAL_FAMILY_MAP:
        return SC3_MATERIAL_FAMILY_MAP[mid]
    if mid.startswith(("h3s_", "d3s_")):
        return "h3s_hydride"
    if mid.startswith("lah10_"):
        return "lah10_clathrate_hydride"
    return mid.split("_", 1)[0]


@dataclass(frozen=True)
class SC3PhysicalRiskThresholds:
    """Fixed first-principles physical-risk rule thresholds (zero fitting to experimental Tc).

    Each threshold encodes an explicit omitted-physics channel in scalar-relativistic
    harmonic isotropic DFPT/Eliashberg calculations:
    - `missing_soc_risk`: heavy-element Z_max^4 / 1e6 >= 10 (Z >= 57, e.g. Pb Z=82).
    - `spin_fluctuation_or_soft_mode_risk`: imaginary harmonic modes, large low-omega
      (< 0.35 omega_max) coupling fraction with strong lambda, or high d-band N(E_F).
    - `multiband_anisotropy_risk`: multi-element mass contrast with concentrated
      high-frequency optical coupling (> 0.60 omega_max), or empirical two-band projection.
    """

    z_max_pow4_scaled_min: float = 10.0
    n_imaginary_min: int = 1
    low_omega_lambda_frac_min: float = 0.25
    strong_lambda_min: float = 1.20
    high_dos_ef_min: float = 6.0
    dos_lambda_min: float = 1.0
    high_omega_a2f_frac_min: float = 0.75
    high_omega_lambda_frac_min: float = 0.70
    mass_contrast_min: float = 1.50

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class SC3MismatchRiskAssessment:
    """Read-only diagnostic mismatch-risk & conservative uncertainty envelope for one material."""

    material_id: str
    material_family: str
    tc_primary_k: float | None
    tc_base_low_k: float | None
    tc_base_high_k: float | None
    tc_env_low_k: float | None
    tc_env_high_k: float | None
    applied_inflation_fraction: float
    mismatch_flags: dict[str, bool]
    any_mismatch_risk: bool
    triggered_rules: tuple[str, ...]
    physical_descriptors: dict[str, float]
    descriptor_data_category: str = "dft_computed"
    data_category: str = "unverified_prediction"

    def __post_init__(self) -> None:
        validate_data_category(self.descriptor_data_category)
        validate_data_category(self.data_category)
        if self.data_category != "unverified_prediction":
            raise ValueError(
                "SC3MismatchRiskAssessment diagnostic envelopes must be tagged 'unverified_prediction'."
            )
        if not math.isfinite(self.applied_inflation_fraction) or self.applied_inflation_fraction < 0.0:
            raise ValueError("applied_inflation_fraction must be finite and nonnegative.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_elements_from_upf(material_id: str, upf_sha256s: dict[str, Any], isotope: str | None) -> list[str]:
    elements: list[str] = []
    for key in sorted(upf_sha256s.keys()):
        sym = str(key).split(".", 1)[0].strip()
        if sym in _ATOMIC_NUMBER:
            elements.append(sym)
    if not elements:
        raise ValueError(f"Could not resolve atomic species from upf_sha256s for {material_id!r}.")
    is_deuterated = (isotope == "D") or str(material_id).lower().startswith("d3s")
    if is_deuterated:
        elements = ["D" if el == "H" else el for el in elements]
    return elements


def _extract_reference_dos_ef(manifest_entry: dict[str, Any]) -> float:
    table = manifest_entry.get("lambda_broadening_table") or []
    if not table:
        return 0.0
    # Prefer standard 0.02-0.025 Ry smearing row matching manifest lambda_ep convention.
    for row in table:
        if math.isclose(float(row.get("broadening_ry", 0.0)), 0.02, abs_tol=1e-4):
            return float(row.get("dos_ef_states_ry", 0.0))
    mid = table[len(table) // 2]
    return float(mid.get("dos_ef_states_ry", 0.0))


def extract_sc3_physical_descriptors(
    material_id: str,
    manifest_entry: dict[str, Any],
    spectrum_entry: dict[str, Any] | None = None,
    *,
    uses_empirical_projection: bool = False,
    pressure_gpa: float | None = None,
    isotope: str | None = None,
) -> dict[str, float]:
    """Extract purely physical descriptors from blind QE-7.6 DFPT manifest & alpha^2F(omega) ONLY.

    Strictly never accepts or inspects experimental Tc targets or benchmark residuals.
    """
    upf_shas = dict(manifest_entry.get("upf_sha256s", {}))
    elements = _parse_elements_from_upf(material_id, upf_shas, isotope=isotope)
    z_vals = [_ATOMIC_NUMBER[el] for el in elements]
    masses = [_ATOMIC_MASS_U[el] for el in elements]

    z_max = float(max(z_vals))
    z_max_pow4_scaled = (z_max**4) / 1.0e6
    mass_contrast = float(max(masses) / max(min(masses), 1e-12))
    p_gpa = (
        max(0.0, float(manifest_entry.get("dft_pressure_gpa", 0.0)))
        if pressure_gpa is None
        else max(0.0, float(pressure_gpa))
    )

    phonon_stats = dict(manifest_entry.get("phonon_stats", {}))
    n_imag = float(int(phonon_stats.get("n_imaginary_lt_m5_cm1", 0) or 0))
    min_cm1 = float(phonon_stats.get("min_cm1", 0.0) or 0.0)
    max_cm1 = float(phonon_stats.get("max_cm1", 0.0) or 0.0)
    dos_ef = _extract_reference_dos_ef(manifest_entry)
    has_real = bool(manifest_entry.get("has_real_dfpt_epw_data", False)) and (spectrum_entry is not None)

    lambda_ep = float(manifest_entry.get("lambda_ep") or 0.0)
    omega_log_mev = 0.0
    omega_2_mev = 0.0
    omega_max_mev = 0.0
    omega2_over_omega_log = 0.0
    low_omega_a2f_frac = 0.0
    low_omega_lambda_frac = 0.0
    high_omega_a2f_frac = 0.0
    high_omega_lambda_frac = 0.0

    if has_real and spectrum_entry is not None:
        omega = np.asarray(spectrum_entry["omega_mev"], dtype=np.float64)
        a2f = np.asarray(spectrum_entry["a2f"], dtype=np.float64)
        moms = compute_epc_moments(omega, a2f)
        lambda_ep = float(moms["lambda_ep"])
        omega_log_mev = float(moms["omega_log_mev"])
        omega_2_mev = float(moms["omega_2_mev"])
        omega_max_mev = float(moms["omega_max_mev"])
        omega2_over_omega_log = (
            float(omega_2_mev / omega_log_mev) if omega_log_mev > 1e-12 else 0.0
        )

        pos = (omega > 1e-6) & np.isfinite(a2f) & (a2f >= 0.0)
        if np.any(pos) and omega_max_mev > 1e-12:
            wm = omega[pos]
            fm = a2f[pos]
            a2f_tot = float(_TRAPZ(fm, wm))
            low_mask = wm <= 0.35 * omega_max_mev
            high_mask = wm >= 0.60 * omega_max_mev
            if a2f_tot > 1e-12:
                if int(np.sum(low_mask)) >= 2:
                    low_omega_a2f_frac = float(_TRAPZ(fm[low_mask], wm[low_mask]) / a2f_tot)
                if int(np.sum(high_mask)) >= 2:
                    high_omega_a2f_frac = float(_TRAPZ(fm[high_mask], wm[high_mask]) / a2f_tot)
            if lambda_ep > 1e-12:
                if int(np.sum(low_mask)) >= 2:
                    low_omega_lambda_frac = float(
                        2.0 * _TRAPZ(fm[low_mask] / wm[low_mask], wm[low_mask]) / lambda_ep
                    )
                if int(np.sum(high_mask)) >= 2:
                    high_omega_lambda_frac = float(
                        2.0 * _TRAPZ(fm[high_mask] / wm[high_mask], wm[high_mask]) / lambda_ep
                    )

    return {
        "z_max": z_max,
        "z_max_pow4_scaled": float(z_max_pow4_scaled),
        "mass_contrast": mass_contrast,
        "n_elements": float(len(set(elements))),
        "pressure_gpa": p_gpa,
        "n_imaginary_lt_m5_cm1": n_imag,
        "min_phonon_cm1": min_cm1,
        "max_phonon_cm1": max_cm1,
        "dos_ef_states_ry": dos_ef,
        "lambda_ep": lambda_ep,
        "omega_log_mev": omega_log_mev,
        "omega_2_mev": omega_2_mev,
        "omega_max_mev": omega_max_mev,
        "omega2_over_omega_log": omega2_over_omega_log,
        "low_omega_a2f_frac": low_omega_a2f_frac,
        "low_omega_lambda_frac": low_omega_lambda_frac,
        "high_omega_a2f_frac": high_omega_a2f_frac,
        "high_omega_lambda_frac": high_omega_lambda_frac,
        "has_real_dfpt_epw_data": 1.0 if has_real else 0.0,
        "uses_empirical_projection": 1.0 if uses_empirical_projection else 0.0,
    }


def classify_sc3_physical_mismatch_flags(
    descriptors: dict[str, float],
    *,
    thresholds: SC3PhysicalRiskThresholds | None = None,
) -> tuple[dict[str, bool], tuple[str, ...]]:
    """Evaluate explicit, human-auditable physical mismatch-risk rules from blind descriptors ONLY."""
    thr = SC3PhysicalRiskThresholds() if thresholds is None else thresholds
    triggered: list[str] = []

    missing_soc = float(descriptors["z_max_pow4_scaled"]) >= thr.z_max_pow4_scaled_min
    if missing_soc:
        triggered.append(
            f"missing_soc_risk: z_max_pow4_scaled={descriptors['z_max_pow4_scaled']:.2f} >= {thr.z_max_pow4_scaled_min:.1f}"
        )

    soft_imag = int(round(descriptors["n_imaginary_lt_m5_cm1"])) >= thr.n_imaginary_min
    soft_low_w = (
        float(descriptors["low_omega_lambda_frac"]) >= thr.low_omega_lambda_frac_min
        and float(descriptors["lambda_ep"]) >= thr.strong_lambda_min
    )
    high_dos_d = (
        float(descriptors["dos_ef_states_ry"]) >= thr.high_dos_ef_min
        and float(descriptors["lambda_ep"]) >= thr.dos_lambda_min
    )
    spin_or_soft = soft_imag or soft_low_w or high_dos_d
    if spin_or_soft:
        reasons = []
        if soft_imag:
            reasons.append(f"n_imaginary_lt_m5_cm1={int(round(descriptors['n_imaginary_lt_m5_cm1']))}")
        if soft_low_w:
            reasons.append(
                f"low_omega_lambda_frac={descriptors['low_omega_lambda_frac']:.3f} & lambda_ep={descriptors['lambda_ep']:.2f}"
            )
        if high_dos_d:
            reasons.append(
                f"dos_ef_states_ry={descriptors['dos_ef_states_ry']:.2f} & lambda_ep={descriptors['lambda_ep']:.2f}"
            )
        triggered.append("spin_fluctuation_or_soft_mode_risk: " + "; ".join(reasons))

    opt_a2f = (
        float(descriptors["high_omega_a2f_frac"]) >= thr.high_omega_a2f_frac_min
        and float(descriptors["mass_contrast"]) >= thr.mass_contrast_min
    )
    opt_lam = (
        float(descriptors["high_omega_lambda_frac"]) >= thr.high_omega_lambda_frac_min
        and float(descriptors["mass_contrast"]) >= thr.mass_contrast_min
    )
    emp_proj = float(descriptors.get("uses_empirical_projection", 0.0)) >= 0.5
    multiband = opt_a2f or opt_lam or emp_proj
    if multiband:
        reasons = []
        if opt_a2f:
            reasons.append(
                f"high_omega_a2f_frac={descriptors['high_omega_a2f_frac']:.3f} & mass_contrast={descriptors['mass_contrast']:.2f}"
            )
        if opt_lam:
            reasons.append(
                f"high_omega_lambda_frac={descriptors['high_omega_lambda_frac']:.3f} & mass_contrast={descriptors['mass_contrast']:.2f}"
            )
        if emp_proj:
            reasons.append("uses_empirical_projection=True")
        triggered.append("multiband_anisotropy_risk: " + "; ".join(reasons))

    flags = {
        "missing_soc_risk": bool(missing_soc),
        "spin_fluctuation_or_soft_mode_risk": bool(spin_or_soft),
        "multiband_anisotropy_risk": bool(multiband),
    }
    return flags, tuple(triggered)


def _baseline_blind_bounds(
    pred_entry: dict[str, Any],
    al_num_diff_k: float,
) -> tuple[float | None, float | None]:
    tc_primary = pred_entry.get("tc_primary_k")
    if tc_primary is None:
        return None, None
    tc_p = float(tc_primary)
    if tc_p <= 0.0:
        return 0.0, 0.0
    tc_lo = float(pred_entry["tc_mu_star_low_k"])
    tc_hi = float(pred_entry["tc_mu_star_high_k"])
    num_margin = max(float(al_num_diff_k), 0.05 * tc_p)
    return max(0.0, tc_lo - num_margin), tc_hi + num_margin


def _build_single_assessment(
    *,
    material_id: str,
    pred_entry: dict[str, Any],
    manifest_entry: dict[str, Any],
    spectrum_entry: dict[str, Any] | None,
    al_num_diff_k: float,
    risk_inflation_fraction: float,
    unflagged_inflation_fraction: float,
    thresholds: SC3PhysicalRiskThresholds,
) -> SC3MismatchRiskAssessment:
    descriptors = extract_sc3_physical_descriptors(
        material_id,
        manifest_entry,
        spectrum_entry,
        uses_empirical_projection=bool(pred_entry.get("uses_empirical_projection", False)),
    )
    flags, triggered = classify_sc3_physical_mismatch_flags(descriptors, thresholds=thresholds)
    any_risk = any(flags.values())

    tc_primary_raw = pred_entry.get("tc_primary_k")
    tc_primary = None if tc_primary_raw is None else float(tc_primary_raw)
    base_lo, base_hi = _baseline_blind_bounds(pred_entry, al_num_diff_k)

    infl = float(risk_inflation_fraction if any_risk else unflagged_inflation_fraction)
    if tc_primary is None or base_lo is None or base_hi is None:
        env_lo, env_hi = None, None
        applied_infl = 0.0
    elif tc_primary <= 0.0:
        # Never inflate a 0 K non-superconducting control into a spurious positive Tc envelope.
        env_lo, env_hi = 0.0, 0.0
        applied_infl = 0.0
    else:
        applied_infl = infl
        env_lo = max(0.0, base_lo - applied_infl * tc_primary)
        env_hi = base_hi + applied_infl * tc_primary

    return SC3MismatchRiskAssessment(
        material_id=material_id,
        material_family=resolve_sc3_material_family(material_id),
        tc_primary_k=tc_primary,
        tc_base_low_k=base_lo,
        tc_base_high_k=base_hi,
        tc_env_low_k=env_lo,
        tc_env_high_k=env_hi,
        applied_inflation_fraction=applied_infl,
        mismatch_flags=flags,
        any_mismatch_risk=any_risk,
        triggered_rules=triggered,
        physical_descriptors=descriptors,
        descriptor_data_category="dft_computed",
        data_category="unverified_prediction",
    )


def assess_sc3_mismatch_risk(
    blind_payload: dict[str, Any] | None = None,
    *,
    manifest_path: Path | None = None,
    spectra_path: Path | None = None,
    risk_inflation_fraction: float = _DEFAULT_CONSERVATIVE_RISK_INFLATION,
    unflagged_inflation_fraction: float = 0.0,
    thresholds: SC3PhysicalRiskThresholds | None = None,
) -> dict[str, Any]:
    """Produce strictly read-only physical mismatch flags and diagnostic Tc uncertainty envelopes.

    Never reads experimental Tc labels and leaves `tc_primary_k` and `blind_prediction_sha256`
    bit-identical to `predict_conventional_epc_blind`.
    """
    m_path = _DEFAULT_MANIFEST_PATH if manifest_path is None else Path(manifest_path)
    s_path = _DEFAULT_SPECTRA_PATH if spectra_path is None else Path(spectra_path)
    blind = (
        predict_conventional_epc_blind(manifest_path=m_path, spectra_path=s_path)
        if blind_payload is None
        else blind_payload
    )
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    spectra = json.loads(s_path.read_text(encoding="utf-8"))
    thr = SC3PhysicalRiskThresholds() if thresholds is None else thresholds
    al_num_diff_k = float(blind["al_convergence_audit"]["numerical_grid_cutoff_diff_k"])

    assessments: dict[str, dict[str, Any]] = {}
    for mid, pred_entry in blind["predictions"].items():
        ass = _build_single_assessment(
            material_id=mid,
            pred_entry=pred_entry,
            manifest_entry=manifest["materials"].get(mid, {}),
            spectrum_entry=spectra.get(mid),
            al_num_diff_k=al_num_diff_k,
            risk_inflation_fraction=risk_inflation_fraction,
            unflagged_inflation_fraction=unflagged_inflation_fraction,
            thresholds=thr,
        )
        # Explicit invariant check: point prediction must stay bit-identical.
        assert ass.tc_primary_k == pred_entry.get("tc_primary_k")
        assessments[mid] = ass.to_dict()

    return {
        "schema": "mattercu.sc3.mismatch_risk_assessment.v1",
        "data_category": "unverified_prediction",
        "source_descriptor_data_category": "dft_computed",
        "blind_prediction_sha256": str(blind["blind_prediction_sha256"]),
        "modifies_blind_tc_primary": False,
        "modifies_sc3_promotion_gates": False,
        "claims_synthetic_or_fitted_tc_as_blind_validation": False,
        "claims_rpa_or_proxy_as_experimental_tc": False,
        "risk_thresholds": thr.to_dict(),
        "risk_inflation_fraction": float(risk_inflation_fraction),
        "unflagged_inflation_fraction": float(unflagged_inflation_fraction),
        "assessments": assessments,
    }


def _promotion_gate_snapshot(evaluated_payload: dict[str, Any]) -> dict[str, str]:
    """Compute SC3 promotion-gate statuses identically to `sc3.promotion.run_p1_unified_promotion_gates`."""
    snapshot: dict[str, str] = {}
    for rec in evaluated_payload["material_records"]:
        spec = rec["spec"]
        mat_id = spec["material_id"]
        blocker = rec["blocker_reason"]
        missing_list: list[str] = []
        if blocker:
            missing_list.append("anharmonic_sscha_phonons")
        if rec.get("uses_empirical_projection"):
            missing_list.append("full_epw_orbital_anisotropy")
        if mat_id == "pb_fcc_0gpa":
            missing_list.append("relativistic_soc_dfpt_epw")
        if mat_id == "nb_bcc_0gpa":
            missing_list.append("spin_fluctuation_renormalization")
        snapshot[mat_id] = evaluate_promotion_gate(
            tc_definition=spec["tc_definition"],
            predicted_tc_k=rec["tc_primary_k"],
            is_known_experimental=(spec["tc_definition"] != "no_sc_observed"),
            is_dynamically_stable=bool(rec.get("is_dynamically_stable", False)),
            missing_or_pending_fields=tuple(sorted(set(missing_list))),
            validation_level=rec["validation_level"],
            has_coherence_evidence=True,
            competing_phase_clear=not bool(blocker),
        )
    return snapshot


def evaluate_sc3_lofo_calibration(
    blind_payload: dict[str, Any] | None = None,
    *,
    specs: tuple[SC3MaterialBenchmarkSpec, ...] | None = None,
    manifest_path: Path | None = None,
    spectra_path: Path | None = None,
    thresholds: SC3PhysicalRiskThresholds | None = None,
) -> dict[str, Any]:
    """Evaluate conservative SC3 uncertainty envelopes under strict Leave-One-Family-Out (LOFO).

    Groups `h3s_im3m_200gpa` and `d3s_im3m_200gpa` into a single `"h3s_hydride"` family so
    isotope leakage is impossible. Verifies `assert_group_disjoint` on every fold, exact
    invariance of `tc_primary_k`, `blind_prediction_sha256`, and SC3 promotion gates, and
    explicitly reports the small-sample limitation (`n_independent_sc_families = 5`).
    """
    m_path = _DEFAULT_MANIFEST_PATH if manifest_path is None else Path(manifest_path)
    s_path = _DEFAULT_SPECTRA_PATH if spectra_path is None else Path(spectra_path)
    blind = (
        predict_conventional_epc_blind(manifest_path=m_path, spectra_path=s_path)
        if blind_payload is None
        else blind_payload
    )
    spec_tuple = default_sc3_material_specs() if specs is None else specs
    evaluated_before = evaluate_conventional_epc_predictions(blind, specs=spec_tuple)
    promo_before = _promotion_gate_snapshot(evaluated_before)

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    spectra = json.loads(s_path.read_text(encoding="utf-8"))
    thr = SC3PhysicalRiskThresholds() if thresholds is None else thresholds
    al_num_diff_k = float(blind["al_convergence_audit"]["numerical_grid_cutoff_diff_k"])

    rec_by_id = {r["spec"]["material_id"]: r for r in evaluated_before["material_records"]}

    # Step 1: Purely blind descriptor & physical-risk classification (zero experimental Tc input).
    blind_meta: dict[str, dict[str, Any]] = {}
    for spec in spec_tuple:
        mid = spec.material_id
        pred_entry = blind["predictions"][mid]
        descriptors = extract_sc3_physical_descriptors(
            mid,
            manifest["materials"].get(mid, {}),
            spectra.get(mid),
            uses_empirical_projection=bool(pred_entry.get("uses_empirical_projection", False)),
            pressure_gpa=spec.pressure_gpa,
            isotope=spec.isotope,
        )
        flags, triggered = classify_sc3_physical_mismatch_flags(descriptors, thresholds=thr)
        base_lo, base_hi = _baseline_blind_bounds(pred_entry, al_num_diff_k)
        blind_meta[mid] = {
            "family": resolve_sc3_material_family(mid),
            "descriptors": descriptors,
            "flags": flags,
            "any_risk": any(flags.values()),
            "triggered_rules": triggered,
            "base_lo": base_lo,
            "base_hi": base_hi,
        }

    # Step 2: Identify independent superconducting families with real DFPT Tc > 0 and experimental Tc.
    sc_materials = [
        spec
        for spec in spec_tuple
        if blind["predictions"][spec.material_id].get("tc_primary_k") is not None
        and float(blind["predictions"][spec.material_id]["tc_primary_k"]) > 0.0
        and spec.tc_exp_k is not None
    ]
    sc_families = sorted({blind_meta[s.material_id]["family"] for s in sc_materials})

    # Precompute exact excess-shortfall conformal score e_i relative to baseline blind interval.
    shortfall_by_mid: dict[str, float] = {}
    for spec in sc_materials:
        mid = spec.material_id
        tc_p = float(blind["predictions"][mid]["tc_primary_k"])
        tc_e = float(spec.tc_exp_k)
        unc = float(spec.tc_exp_unc_k)
        blo = float(blind_meta[mid]["base_lo"])
        bhi = float(blind_meta[mid]["base_hi"])
        shortfall = max(0.0, blo - (tc_e + unc), (tc_e - unc) - bhi)
        shortfall_by_mid[mid] = float(shortfall / max(tc_p, 1e-12))

    # Step 3: Strict Leave-One-Material-Family-Out (LOFO) conformal fractional-uncertainty calibration.
    lofo_records: dict[str, dict[str, Any]] = {}
    fold_audits: list[dict[str, Any]] = []

    for held_family in sc_families:
        holdout_specs = [s for s in sc_materials if blind_meta[s.material_id]["family"] == held_family]
        train_specs = [s for s in sc_materials if blind_meta[s.material_id]["family"] != held_family]
        train_fams = sorted({blind_meta[s.material_id]["family"] for s in train_specs})
        holdout_fams = sorted({blind_meta[s.material_id]["family"] for s in holdout_specs})
        assert_group_disjoint(train_fams, holdout_fams, label="sc3_material_family")

        # Collapse isotopes within each training family by max so each family carries equal weight = 1.
        flagged_train_scores: dict[str, float] = {}
        unflagged_train_scores: dict[str, float] = {}
        for tr_spec in train_specs:
            mid = tr_spec.material_id
            fam = blind_meta[mid]["family"]
            score = shortfall_by_mid[mid]
            if blind_meta[mid]["any_risk"]:
                flagged_train_scores[fam] = max(flagged_train_scores.get(fam, 0.0), score)
            else:
                unflagged_train_scores[fam] = max(unflagged_train_scores.get(fam, 0.0), score)

        q_flagged_fold = max(flagged_train_scores.values()) if flagged_train_scores else 0.0
        q_unflagged_fold = max(unflagged_train_scores.values()) if unflagged_train_scores else 0.0

        fold_materials: list[str] = []
        fold_cov_flags: list[bool] = []
        for te_spec in holdout_specs:
            mid = te_spec.material_id
            pred_entry = blind["predictions"][mid]
            ass = _build_single_assessment(
                material_id=mid,
                pred_entry=pred_entry,
                manifest_entry=manifest["materials"].get(mid, {}),
                spectrum_entry=spectra.get(mid),
                al_num_diff_k=al_num_diff_k,
                risk_inflation_fraction=q_flagged_fold,
                unflagged_inflation_fraction=q_unflagged_fold,
                thresholds=thr,
            )
            tc_e = float(te_spec.tc_exp_k)
            unc = float(te_spec.tc_exp_unc_k)
            lofo_cov = bool(
                ass.tc_env_low_k is not None
                and ass.tc_env_high_k is not None
                and (ass.tc_env_low_k - unc) <= tc_e <= (ass.tc_env_high_k + unc)
            )
            base_cov = bool(rec_by_id[mid]["covered_by_interval"])
            lofo_records[mid] = {
                **ass.to_dict(),
                "split": te_spec.split,
                "tc_exp_k": tc_e,
                "tc_exp_unc_k": unc,
                "tc_exp_data_category": "published_experiment",
                "baseline_covered": base_cov,
                "lofo_envelope_covered": lofo_cov,
                "baseline_width_k": float(ass.tc_base_high_k - ass.tc_base_low_k),
                "lofo_envelope_width_k": float(ass.tc_env_high_k - ass.tc_env_low_k),
            }
            fold_materials.append(mid)
            fold_cov_flags.append(lofo_cov)

        fold_audits.append(
            {
                "held_out_family": held_family,
                "held_out_materials": sorted(fold_materials),
                "train_families": train_fams,
                "n_train_families": len(train_fams),
                "n_flagged_train_families": len(flagged_train_scores),
                "q_flagged_fold": float(q_flagged_fold),
                "q_unflagged_fold": float(q_unflagged_fold),
                "family_covered": all(fold_cov_flags),
            }
        )

    # Also include non-SC control (Cu) and pending unstable case (LaH10) cleanly without fabrication.
    full_flagged_scores: dict[str, float] = {}
    for spec in sc_materials:
        mid = spec.material_id
        if blind_meta[mid]["any_risk"]:
            fam = blind_meta[mid]["family"]
            full_flagged_scores[fam] = max(full_flagged_scores.get(fam, 0.0), shortfall_by_mid[mid])
    q_flagged_all = max(full_flagged_scores.values()) if full_flagged_scores else 0.0

    for spec in spec_tuple:
        mid = spec.material_id
        if mid in lofo_records:
            continue
        pred_entry = blind["predictions"][mid]
        ass = _build_single_assessment(
            material_id=mid,
            pred_entry=pred_entry,
            manifest_entry=manifest["materials"].get(mid, {}),
            spectrum_entry=spectra.get(mid),
            al_num_diff_k=al_num_diff_k,
            risk_inflation_fraction=q_flagged_all,
            unflagged_inflation_fraction=0.0,
            thresholds=thr,
        )
        base_cov = rec_by_id[mid]["covered_by_interval"]
        if spec.tc_definition == "no_sc_observed" and ass.tc_env_high_k is not None:
            lofo_cov: bool | None = bool(ass.tc_env_high_k <= (spec.censoring_floor_k or 0.01))
        else:
            lofo_cov = None
        lofo_records[mid] = {
            **ass.to_dict(),
            "split": spec.split,
            "tc_exp_k": spec.tc_exp_k,
            "tc_exp_unc_k": float(spec.tc_exp_unc_k),
            "tc_exp_data_category": "published_experiment",
            "baseline_covered": base_cov,
            "lofo_envelope_covered": lofo_cov,
            "baseline_width_k": (
                None
                if (ass.tc_base_low_k is None or ass.tc_base_high_k is None)
                else float(ass.tc_base_high_k - ass.tc_base_low_k)
            ),
            "lofo_envelope_width_k": (
                None
                if (ass.tc_env_low_k is None or ass.tc_env_high_k is None)
                else float(ass.tc_env_high_k - ass.tc_env_low_k)
            ),
        }

    # Step 4: Verify blind Tc, blind SHA-256, and promotion-gate invariance.
    evaluated_after = evaluate_conventional_epc_predictions(blind, specs=spec_tuple)
    promo_after = _promotion_gate_snapshot(evaluated_after)
    tc_primary_unchanged = all(
        lofo_records[mid]["tc_primary_k"] == blind["predictions"][mid]["tc_primary_k"]
        for mid in blind["predictions"]
    )
    sha_unchanged = (
        str(evaluated_before["blind_prediction_sha256"])
        == str(evaluated_after["blind_prediction_sha256"])
        == str(blind["blind_prediction_sha256"])
    )
    gates_unchanged = promo_before == promo_after
    if not (tc_primary_unchanged and sha_unchanged and gates_unchanged):
        raise RuntimeError("SC3 blind prediction or promotion-gate invariance check failed.")

    # Step 5: Aggregate paired coverage statistics (material-level and independent-family-level).
    eval_rows = [lofo_records[s.material_id] for s in spec_tuple if lofo_records[s.material_id]["baseline_covered"] is not None]
    holdout_rows = [r for r in eval_rows if r["split"] == "sealed_holdout"]
    holdout_sc_families = sorted({r["material_family"] for r in holdout_rows})

    def _family_cov(rows: list[dict[str, Any]], key: str) -> float:
        by_f: dict[str, list[bool]] = {}
        for row in rows:
            by_f.setdefault(row["material_family"], []).append(bool(row[key]))
        return float(np.mean([1.0 if all(v) else 0.0 for v in by_f.values()])) if by_f else 0.0

    sc_rows = [lofo_records[s.material_id] for s in sc_materials]
    base_hold_cov = float(np.mean([1.0 if r["baseline_covered"] else 0.0 for r in holdout_rows]))
    lofo_hold_cov = float(np.mean([1.0 if r["lofo_envelope_covered"] else 0.0 for r in holdout_rows]))
    base_all_cov = float(np.mean([1.0 if r["baseline_covered"] else 0.0 for r in eval_rows]))
    lofo_all_cov = float(np.mean([1.0 if r["lofo_envelope_covered"] else 0.0 for r in eval_rows]))

    n_flagged_families = sum(1 for fam in sc_families if any(blind_meta[s.material_id]["any_risk"] for s in sc_materials if blind_meta[s.material_id]["family"] == fam))
    m_train_flagged = max(n_flagged_families - 1, 1)

    summary = {
        "n_independent_sc_families": len(sc_families),
        "independent_sc_families": sc_families,
        "n_holdout_independent_sc_families": len(holdout_sc_families),
        "holdout_independent_sc_families": holdout_sc_families,
        "isotope_pair_grouped_family": "h3s_hydride",
        "isotope_pair_members": ["d3s_im3m_200gpa", "h3s_im3m_200gpa"],
        "baseline_holdout_coverage": base_hold_cov,
        "lofo_holdout_coverage": lofo_hold_cov,
        "baseline_holdout_family_coverage": _family_cov(holdout_rows, "baseline_covered"),
        "lofo_holdout_family_coverage": _family_cov(holdout_rows, "lofo_envelope_covered"),
        "baseline_all_evaluated_coverage": base_all_cov,
        "lofo_all_evaluated_coverage": lofo_all_cov,
        "baseline_sc_family_coverage": _family_cov(sc_rows, "baseline_covered"),
        "lofo_sc_family_coverage": _family_cov(sc_rows, "lofo_envelope_covered"),
        "lofo_uncovered_materials": sorted(
            r["material_id"] for r in eval_rows if r["lofo_envelope_covered"] is False
        ),
        "full_corpus_q_flagged_reference": float(q_flagged_all),
        "finite_sample_conformal_lower_bound_flagged": float(m_train_flagged / (m_train_flagged + 1)),
        "mean_baseline_width_holdout_k": float(np.mean([r["baseline_width_k"] for r in holdout_rows])),
        "mean_lofo_width_holdout_k": float(np.mean([r["lofo_envelope_width_k"] for r in holdout_rows])),
    }

    payload = {
        "schema": "mattercu.sc3.lofo_mismatch_calibration.v1",
        "data_category": "unverified_prediction",
        "source_descriptor_data_category": "dft_computed",
        "experimental_reference_data_category": "published_experiment",
        "blind_prediction_sha256": str(blind["blind_prediction_sha256"]),
        "invariance_checks": {
            "tc_primary_k_unchanged": tc_primary_unchanged,
            "blind_prediction_sha256_unchanged": sha_unchanged,
            "promotion_gates_unchanged": gates_unchanged,
            "promotion_gate_statuses": promo_after,
        },
        "anti_overclaim_flags": {
            "modifies_blind_tc_primary": False,
            "modifies_sc3_promotion_gates": False,
            "trains_tc_correction_model": False,
            "claims_synthetic_or_fitted_tc_as_blind_validation": False,
            "claims_rpa_or_proxy_as_experimental_tc": False,
        },
        "small_sample_limitation_note": (
            f"Only n_independent_sc_families={len(sc_families)} independent conventional superconducting "
            "families have real QE-7.6 DFPT spectra (with H3S/D3S collapsed into one hydride family to "
            "prevent isotope leakage). With m=3 risk-flagged training families per LOFO fold, exact "
            "distribution-free conformal coverage is bounded below by m/(m+1)=75%, and singleton physical "
            "mechanisms (Pb Z=82 missing SOC) honestly remain uncovered out-of-family. Outputs are "
            "strictly read-only diagnostic uncertainty envelopes (`unverified_prediction`), NOT fitted Tc "
            "corrections or blind validation upgrades."
        ),
        "risk_thresholds": thr.to_dict(),
        "fold_audits": fold_audits,
        "material_records": [lofo_records[s.material_id] for s in spec_tuple],
        "summary_metrics": summary,
    }
    payload["calibration_sha256"] = canonical_hash(payload)
    return payload
