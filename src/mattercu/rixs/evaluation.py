"""Blind RIXS benchmark evaluation, anti-leakage verification, and A/B/C mode comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.integrate import trapezoid

from mattercu.rixs.literature_library import DEFAULT_LITERATURE_ENTRIES


def _norm_label(val: str) -> str:
    return str(val).strip().lower().replace("_", "").replace("-", "").replace(" ", "")


@dataclass
class FrozenExperimentalBenchmark:
    """Frozen experimental RIXS dataset held out for independent validation."""

    dataset_id: str
    material: str
    edge: str
    doi: str
    exp_resolution_fwhm_mev: float
    peak_positions_ev: list[float]
    relative_peak_areas: list[float] | None = None
    resonance_energy_ev: float | None = None
    eloss_ev: np.ndarray | None = None
    intensity: np.ndarray | None = None
    intensity_err: np.ndarray | None = None
    already_instrument_broadened: bool = True
    q_rlu: list[float] | None = None
    pol_in: str | None = None
    temperature_k: float | None = None
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    data_sha256: str = ""
    intensity_units: str = "relative"
    intensity_err_units: str = ""
    benchmark_category: str = "published_experiment"

    def __post_init__(self) -> None:
        if not self.already_instrument_broadened:
            raise ValueError(
                "Experimental benchmarks must record `already_instrument_broadened=True` "
                "and their `exp_resolution_fwhm_mev` to prevent double convolution."
            )
        if self.eloss_ev is not None:
            self.eloss_ev = np.asarray(self.eloss_ev, dtype=np.float64)
        if self.intensity is not None:
            self.intensity = np.asarray(self.intensity, dtype=np.float64)
        if self.intensity_err_units and self.intensity_err_units != self.intensity_units:
            raise ValueError(
                f"Unit mismatch between intensity_units='{self.intensity_units}' "
                f"and intensity_err_units='{self.intensity_err_units}'."
            )
        if self.intensity_err is not None:
            self.intensity_err = np.asarray(self.intensity_err, dtype=np.float64)
            if self.intensity is not None and self.intensity_err.shape != self.intensity.shape:
                raise ValueError(
                    f"intensity_err shape {self.intensity_err.shape} must match intensity shape {self.intensity.shape}."
                )
            if not np.all(np.isfinite(self.intensity_err)) or np.any(self.intensity_err < 0.0):
                raise ValueError("intensity_err values must be finite and non-negative.")

    def compute_data_sha256(self) -> str:
        """Compute deterministic SHA-256 digest over the benchmark coordinates, spectrum, and metadata."""
        payload = {
            "dataset_id": self.dataset_id,
            "material": self.material,
            "edge": self.edge,
            "doi": self.doi,
            "peak_positions_ev": [round(float(x), 8) for x in self.peak_positions_ev],
            "eloss_ev": [round(float(x), 8) for x in self.eloss_ev] if self.eloss_ev is not None else None,
            "intensity": [round(float(x), 8) for x in self.intensity] if self.intensity is not None else None,
            "intensity_err": [round(float(x), 8) for x in self.intensity_err] if self.intensity_err is not None else None,
            "q_rlu": [round(float(x), 6) for x in self.q_rlu] if self.q_rlu is not None else None,
            "pol_in": self.pol_in,
            "temperature_k": float(self.temperature_k) if self.temperature_k is not None else None,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    @classmethod
    def from_literature_entry(cls, entry_id: str) -> FrozenExperimentalBenchmark:
        ent = DEFAULT_LITERATURE_ENTRIES[entry_id]
        return cls(
            dataset_id=ent.entry_id,
            material=ent.material,
            edge=ent.edge,
            doi=ent.doi,
            exp_resolution_fwhm_mev=ent.resolution_fwhm_mev,
            peak_positions_ev=list(ent.reported_peaks_ev),
            notes=ent.notes,
        )


@dataclass
class BlindEvaluationMetrics:
    """Quantitative comparison between predicted RIXS spectra and a frozen benchmark."""

    dataset_id: str
    mode: str
    evaluation_class: str
    is_valid_blind_evaluation: bool
    peak_error_mev_mean: float
    peak_error_mev_max: float
    relative_area_error: float | None
    shape_rmse: float | None
    shape_cosine_similarity: float | None
    resonance_energy_offset_ev: float | None
    coverage_68: float | None
    coverage_95: float | None
    notes: str = ""
    peak_error_mev_rms: float | None = None
    matched_peaks: list[dict[str, float]] = field(default_factory=list)
    missing_peaks_ev: list[float] = field(default_factory=list)
    extra_peaks_ev: list[float] = field(default_factory=list)
    weighted_chi2_red: float | None = None
    full_spectrum_residual_max: float | None = None
    benchmark_category: str = "published_experiment"
    is_strict_verified_blind: bool = False
    unmatched_peak_penalty: float = 0.0
    matched_peak_fraction: float | None = None
    energy_overlap_fraction: float | None = None
    chi2_dof: int | None = None
    chi2_scale_factor: float | None = None
    chi2_type: str | None = None
    metadata_checks: dict[str, Any] = field(default_factory=dict)


def evaluate_prediction_blind(
    result: Any,
    benchmark: FrozenExperimentalBenchmark,
    peak_match_tol_ev: float = 0.25,
    *,
    require_metadata_match: bool = False,
    require_hashes: bool = False,
) -> BlindEvaluationMetrics:
    """Evaluate peak accuracy, spectral shape, resonance offset, and UQ coverage against a frozen dataset.

    Explicitly marks `is_valid_blind_evaluation = False` if `result` used target RIXS fitting
    (`evaluation_class == "reproduction_or_calibration"`), lists `benchmark.dataset_id`
    among `fitted_benchmark_ids`, or contradicts experimental conditions (material, edge,
    temperature, polarization, or momentum). Strict condition/hash completeness is tracked
    via `is_strict_verified_blind`.
    """
    prov = result.provenance_report
    res_meta = getattr(result, "metadata", {}) or {}
    fitted_ids = list(prov.get("fitted_benchmark_ids", []))
    reasons: list[str] = []

    if result.evaluation_class == "reproduction_or_calibration" or prov.get("uses_target_rixs_fit", False):
        reasons.append("target_rixs_fit_or_calibration")
    if benchmark.dataset_id in fitted_ids:
        reasons.append("benchmark_in_fitted_ids")

    cond_checks: dict[str, str] = {}
    cond_checks["material"] = "match" if _norm_label(result.material) == _norm_label(benchmark.material) else "mismatch"
    if cond_checks["material"] == "mismatch":
        reasons.append(f"material_mismatch({result.material}!={benchmark.material})")

    cond_checks["edge"] = "match" if _norm_label(result.edge) == _norm_label(benchmark.edge) else "mismatch"
    if cond_checks["edge"] == "mismatch":
        reasons.append(f"edge_mismatch({result.edge}!={benchmark.edge})")

    r_temp = res_meta.get("temperature_k")
    if benchmark.temperature_k is not None and r_temp is not None:
        if abs(float(r_temp) - float(benchmark.temperature_k)) <= 15.0:
            cond_checks["temperature_k"] = "match"
        else:
            cond_checks["temperature_k"] = "mismatch"
            reasons.append(f"temperature_mismatch({r_temp}!={benchmark.temperature_k})")
    else:
        cond_checks["temperature_k"] = "missing"

    r_pol = res_meta.get("pol_in")
    if benchmark.pol_in is not None and r_pol is not None:
        if _norm_label(r_pol) == _norm_label(benchmark.pol_in):
            cond_checks["pol_in"] = "match"
        else:
            cond_checks["pol_in"] = "mismatch"
            reasons.append(f"pol_in_mismatch({r_pol}!={benchmark.pol_in})")
    else:
        cond_checks["pol_in"] = "missing"

    r_qs = res_meta.get("q_rlu_list")
    if r_qs is None and res_meta.get("q_rlu") is not None:
        r_qs = [res_meta["q_rlu"]]
    if benchmark.q_rlu is not None and r_qs:
        b_q = np.asarray(benchmark.q_rlu, dtype=np.float64)
        min_dq = min(float(np.linalg.norm(np.asarray(q, dtype=np.float64) - b_q)) for q in r_qs)
        if min_dq <= 0.05:
            cond_checks["q_rlu"] = "match"
        else:
            cond_checks["q_rlu"] = "mismatch"
            reasons.append(f"q_rlu_mismatch(min_dq={min_dq:.3f})")
    else:
        cond_checks["q_rlu"] = "missing"

    r_fwhm = res_meta.get("resolution_fwhm_mev")
    if benchmark.exp_resolution_fwhm_mev > 0 and r_fwhm is not None:
        tol_fwhm = max(15.0, 0.35 * float(benchmark.exp_resolution_fwhm_mev))
        cond_checks["resolution_fwhm_mev"] = (
            "match" if abs(float(r_fwhm) - float(benchmark.exp_resolution_fwhm_mev)) <= tol_fwhm else "mismatch"
        )
    else:
        cond_checks["resolution_fwhm_mev"] = "missing"

    missing_conds = [k for k in ("temperature_k", "pol_in", "q_rlu") if cond_checks[k] == "missing"]
    config_hash_ok = bool(res_meta.get("config_sha256"))
    bench_hash_ok = bool(benchmark.data_sha256)
    hashes_present = config_hash_ok and bench_hash_ok

    if require_metadata_match and (missing_conds or cond_checks.get("resolution_fwhm_mev") == "mismatch"):
        reasons.append(f"incomplete_or_mismatched_metadata(missing={missing_conds})")
    if require_hashes and not hashes_present:
        reasons.append("missing_provenance_hashes")

    is_blind = len(reasons) == 0
    is_strict_verified_blind = bool(
        is_blind
        and not missing_conds
        and cond_checks.get("resolution_fwhm_mev") == "match"
        and hashes_present
        and benchmark.benchmark_category in ("published_experiment", "independent_holdout")
    )

    pred_peaks_ev = [float(p["energy_ev"]) for p in result.peak_table]
    pred_areas = [float(p["area"]) for p in result.peak_table]

    exp_peaks = np.asarray(benchmark.peak_positions_ev, dtype=np.float64)
    matched_peaks: list[dict[str, float]] = []
    matched_pairs: list[tuple[int, int]] = []
    missing_peaks_ev: list[float] = []
    extra_peaks_ev: list[float] = []
    if pred_peaks_ev and len(exp_peaks) > 0:
        # 1-to-1 closest-pair greedy assignment inside peak_match_tol_ev so missing & extra peaks are isolated
        pairs: list[tuple[float, int, int]] = []
        for ie, ep in enumerate(exp_peaks):
            for ip, pp in enumerate(pred_peaks_ev):
                pairs.append((abs(pp - float(ep)), ie, ip))
        pairs.sort(key=lambda t: t[0])
        used_e: set[int] = set()
        used_p: set[int] = set()
        errs_ev = [float("nan")] * len(exp_peaks)
        for dist, ie, ip in pairs:
            if ie in used_e or ip in used_p or dist > float(peak_match_tol_ev):
                continue
            used_e.add(ie)
            used_p.add(ip)
            errs_ev[ie] = dist
            matched_pairs.append((ie, ip))
            matched_peaks.append(
                {
                    "exp_ev": float(exp_peaks[ie]),
                    "pred_ev": float(pred_peaks_ev[ip]),
                    "abs_err_mev": float(dist * 1000.0),
                }
            )
        missing_peaks_ev = [float(exp_peaks[ie]) for ie in range(len(exp_peaks)) if ie not in used_e]
        extra_peaks_ev = [float(pred_peaks_ev[ip]) for ip in range(len(pred_peaks_ev)) if ip not in used_p]
        valid_errs = [e for e in errs_ev if not np.isnan(e)]
        if valid_errs:
            peak_err_mev_mean = float(np.mean(valid_errs) * 1000.0)
            peak_err_mev_rms = float(np.sqrt(np.mean(np.square(valid_errs))) * 1000.0)
            peak_err_mev_max = float(np.max(valid_errs) * 1000.0)
        else:
            peak_err_mev_mean = float("nan")
            peak_err_mev_rms = float("nan")
            peak_err_mev_max = float("nan")
    else:
        errs_ev = [float("nan")] * len(exp_peaks)
        missing_peaks_ev = [float(x) for x in exp_peaks]
        extra_peaks_ev = [float(x) for x in pred_peaks_ev]
        peak_err_mev_mean = float("nan")
        peak_err_mev_rms = float("nan")
        peak_err_mev_max = float("nan")

    unmatched_peak_penalty = float((len(missing_peaks_ev) + len(extra_peaks_ev)) / max(len(exp_peaks), 1))
    matched_peak_fraction = (
        float(len(matched_peaks) / len(exp_peaks)) if len(exp_peaks) > 0 else None
    )

    rel_area_err: float | None = None
    if benchmark.relative_peak_areas is not None and matched_pairs:
        exp_a = np.asarray([benchmark.relative_peak_areas[ie] for ie, _ in matched_pairs], dtype=np.float64)
        exp_a = exp_a / max(float(np.sum(exp_a)), 1e-12)
        pa = np.asarray([pred_areas[ip] for _, ip in matched_pairs], dtype=np.float64)
        pa = pa / max(float(np.sum(pa)), 1e-12)
        rel_area_err = float(np.mean(np.abs(pa - exp_a) / np.maximum(exp_a, 1e-6)))

    res_offset_ev: float | None = None
    if benchmark.resonance_energy_ev is not None:
        i_res = int(np.argmax(result.xas_instrument))
        pred_res = float(result.ominc_ev[i_res])
        res_offset_ev = pred_res - float(benchmark.resonance_energy_ev)

    shape_rmse: float | None = None
    shape_cos: float | None = None
    cov_68: float | None = None
    cov_95: float | None = None
    weighted_chi2_red: float | None = None
    full_spec_res_max: float | None = None
    energy_overlap_fraction: float | None = None
    chi2_dof: int | None = None
    chi2_scale_factor: float | None = None
    chi2_type: str | None = None

    slice_keys = sorted(result.fixed_ein_slices.keys())
    if benchmark.eloss_ev is not None and benchmark.intensity is not None and slice_keys:
        in_domain = (benchmark.eloss_ev >= result.eloss_ev[0] - 1e-12) & (
            benchmark.eloss_ev <= result.eloss_ev[-1] + 1e-12
        )
        if not np.any(in_domain):
            raise ValueError(
                f"Benchmark '{benchmark.dataset_id}' energy-loss grid "
                f"[{float(benchmark.eloss_ev[0]):.3f}, {float(benchmark.eloss_ev[-1]):.3f}] eV has zero "
                f"overlap with prediction grid [{float(result.eloss_ev[0]):.3f}, {float(result.eloss_ev[-1]):.3f}] eV."
            )
        energy_overlap_fraction = float(np.mean(in_domain))
        el_eval = benchmark.eloss_ev[in_domain]
        ref = benchmark.intensity[in_domain]

        res_key = slice_keys[int(np.argmax(result.xas_instrument))] if len(slice_keys) == len(result.ominc_ev) else slice_keys[0]
        pred_slice = np.interp(el_eval, result.eloss_ev, result.fixed_ein_slices[res_key])
        p_norm = pred_slice / max(float(np.max(pred_slice)), 1e-12)
        r_max = max(float(np.max(ref)), 1e-12)
        r_norm = ref / r_max
        res_arr = np.abs(p_norm - r_norm)
        shape_rmse = float(np.sqrt(np.mean((p_norm - r_norm) ** 2)))
        full_spec_res_max = float(np.max(res_arr))
        denom = float(np.linalg.norm(p_norm) * np.linalg.norm(r_norm))
        shape_cos = float(np.dot(p_norm, r_norm) / max(denom, 1e-12))

        if benchmark.intensity_err is not None:
            sig = benchmark.intensity_err[in_domain]
            pos = sig > 0.0
            if not np.any(pos):
                raise ValueError("Benchmark intensity_err contains zero strictly positive points inside overlap domain.")
            n_pos = int(np.sum(pos))
            sig_pos = sig[pos]
            if benchmark.intensity_units == "absolute" and prov.get("normalization") == "absolute":
                p_cmp = pred_slice[pos]
                r_cmp = ref[pos]
                chi2_scale_factor = 1.0
                chi2_dof = n_pos
                chi2_type = "absolute_unscaled"
                weighted_chi2_red = float(np.sum(((p_cmp - r_cmp) / sig_pos) ** 2) / n_pos)
            else:
                p_cmp = p_norm[pos]
                r_cmp = r_norm[pos]
                sig_rel = np.maximum(sig_pos / r_max, 1e-9)
                w = 1.0 / (sig_rel ** 2)
                alpha_hat = float(np.sum(w * p_cmp * r_cmp) / max(float(np.sum(w * (p_cmp ** 2))), 1e-18))
                chi2_scale_factor = alpha_hat
                chi2_dof = max(n_pos - 1, 1)
                chi2_type = "profile_amplitude_scaled"
                weighted_chi2_red = float(np.sum(w * ((alpha_hat * p_cmp - r_cmp) ** 2)) / chi2_dof)

        low68 = np.interp(el_eval, result.eloss_ev, result.uq_bands["low_68"])
        high68 = np.interp(el_eval, result.eloss_ev, result.uq_bands["high_68"])
        low95 = np.interp(el_eval, result.eloss_ev, result.uq_bands["low_95"])
        high95 = np.interp(el_eval, result.eloss_ev, result.uq_bands["high_95"])
        cov_68 = float(np.mean((r_norm >= low68) & (r_norm <= high68)))
        cov_95 = float(np.mean((r_norm >= low95) & (r_norm <= high95)))
    elif pred_peaks_ev:
        # Interval coverage over peak positions using peak_std_ev + model_discrepancy_ev
        sig_e = np.hypot(
            float(result.uq_bands.get("peak_std_mev", 50.0)) / 1000.0,
            float(result.model_discrepancy.get("energy_ev", 0.05)),
        )
        cov_68 = float(np.mean(np.asarray(errs_ev) <= sig_e))
        cov_95 = float(np.mean(np.asarray(errs_ev) <= 2.0 * sig_e))

    note = "Eligible blind evaluation" if is_blind else f"NOT blind validation ({'; '.join(reasons)})"
    return BlindEvaluationMetrics(
        dataset_id=benchmark.dataset_id,
        mode=result.mode,
        evaluation_class=result.evaluation_class,
        is_valid_blind_evaluation=is_blind,
        peak_error_mev_mean=peak_err_mev_mean,
        peak_error_mev_max=peak_err_mev_max,
        relative_area_error=rel_area_err,
        shape_rmse=shape_rmse,
        shape_cosine_similarity=shape_cos,
        resonance_energy_offset_ev=res_offset_ev,
        coverage_68=cov_68,
        coverage_95=cov_95,
        notes=note,
        peak_error_mev_rms=peak_err_mev_rms,
        matched_peaks=matched_peaks,
        missing_peaks_ev=missing_peaks_ev,
        extra_peaks_ev=extra_peaks_ev,
        weighted_chi2_red=weighted_chi2_red,
        full_spectrum_residual_max=full_spec_res_max,
        benchmark_category=benchmark.benchmark_category,
        is_strict_verified_blind=is_strict_verified_blind,
        unmatched_peak_penalty=unmatched_peak_penalty,
        matched_peak_fraction=matched_peak_fraction,
        energy_overlap_fraction=energy_overlap_fraction,
        chi2_dof=chi2_dof,
        chi2_scale_factor=chi2_scale_factor,
        chi2_type=chi2_type,
        metadata_checks={
            **cond_checks,
            "config_sha256_present": config_hash_ok,
            "benchmark_sha256_present": bench_hash_ok,
            "reasons": reasons,
        },
    )


def verify_public_benchmark_manifest(
    manifest_path: str | Path,
    data_dir: str | Path,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify locally downloaded public benchmark files against an archived SHA-256 manifest."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    base = Path(data_dir)
    entries = list(manifest.get("files", []))
    missing: list[str] = []
    mismatches: list[dict[str, Any]] = []
    checked = 0

    for item in entries:
        rel = str(item["relative_path"])
        fpath = base / rel
        if not fpath.exists():
            missing.append(rel)
            continue
        actual_bytes = fpath.stat().st_size
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        exp_bytes = int(item["bytes"])
        exp_sha = str(item["sha256"]).lower()
        checked += 1
        if actual_bytes != exp_bytes or actual_sha.lower() != exp_sha:
            mismatches.append(
                {
                    "relative_path": rel,
                    "expected_bytes": exp_bytes,
                    "actual_bytes": actual_bytes,
                    "expected_sha256": exp_sha,
                    "actual_sha256": actual_sha,
                }
            )

    verified = bool(len(entries) > 0 and not missing and not mismatches)
    if strict and not verified:
        raise ValueError(
            f"Public benchmark manifest verification failed against {base}: "
            f"missing={missing}, mismatches={mismatches}"
        )
    return {
        "verified": verified,
        "manifest_id": manifest.get("manifest_id", Path(manifest_path).stem),
        "total_listed": len(entries),
        "checked_files": checked,
        "missing_files": missing,
        "mismatches": mismatches,
    }


def _parabolic_peak_ev(x: np.ndarray, y: np.ndarray) -> float:
    idx = int(np.argmax(y))
    if idx <= 0 or idx >= len(y) - 1:
        return float(x[idx])
    denom = float(y[idx - 1] - 2.0 * y[idx] + y[idx + 1])
    if denom >= -1e-15:
        return float(x[idx])
    dx = float(x[1] - x[0])
    delta = float(np.clip(0.5 * (y[idx - 1] - y[idx + 1]) / denom, -0.5, 0.5))
    return float(x[idx]) + delta * dx


def audit_rixs_numerical_convergence(
    spectrum_fn: Callable[[np.ndarray], np.ndarray],
    *,
    eloss_min_ev: float = -0.1,
    eloss_max_ev: float = 2.6,
    grid_steps_mev: Sequence[float] = (20.0, 10.0, 5.0, 2.0, 1.0),
    peak_budget_mev: float = 1.0,
    boltzmann_energies_ev: Sequence[float] | None = None,
    temperature_k: float = 20.0,
) -> dict[str, Any]:
    """Audit numerical energy-grid peak, integral, and Boltzmann truncation errors.

    Reports strictly numerical discretization convergence relative to the finest grid;
    this never represents experimental accuracy.
    """
    steps_desc = sorted((float(s) for s in grid_steps_mev), reverse=True)
    if len(steps_desc) < 2 or steps_desc[-1] <= 0.0:
        raise ValueError("grid_steps_mev must contain at least two positive step sizes.")

    grids: list[tuple[float, np.ndarray, np.ndarray, float, float, float]] = []
    for step_mev in steps_desc:
        step_ev = step_mev / 1000.0
        eloss = np.arange(eloss_min_ev, eloss_max_ev + 0.25 * step_ev, step_ev, dtype=np.float64)
        spec = np.asarray(spectrum_fn(eloss), dtype=np.float64)
        pk_disc = float(eloss[int(np.argmax(spec))])
        pk_sub = _parabolic_peak_ev(eloss, spec)
        area = float(trapezoid(spec, eloss))
        grids.append((step_mev, eloss, spec, pk_disc, pk_sub, area))

    _, _, _, ref_disc, ref_sub, ref_area = grids[-1]
    step_reports: list[dict[str, float]] = []
    for step_mev, eloss, _, pk_disc, pk_sub, area in grids:
        step_reports.append(
            {
                "step_mev": step_mev,
                "n_points": int(len(eloss)),
                "discrete_peak_ev": pk_disc,
                "subgrid_peak_ev": pk_sub,
                "discrete_peak_err_mev": abs(pk_disc - ref_disc) * 1000.0,
                "subgrid_peak_err_mev": abs(pk_sub - ref_sub) * 1000.0,
                "area_rel_err": abs(area - ref_area) / max(abs(ref_area), 1e-12),
            }
        )

    penultimate_subgrid_err_mev = float(step_reports[-2]["subgrid_peak_err_mev"])
    penultimate_area_rel_err = float(step_reports[-2]["area_rel_err"])

    thermal_report: dict[str, float] | None = None
    if boltzmann_energies_ev is not None and len(boltzmann_energies_ev) > 0:
        evals = np.sort(np.asarray(boltzmann_energies_ev, dtype=np.float64))
        kb_ev_per_k = 8.617333262e-5
        beta = 1.0 / max(float(temperature_k) * kb_ev_per_k, 1e-12)
        weights = np.exp(-(evals - evals[0]) * beta)
        z_tot = float(np.sum(weights))
        tail = float(weights[-1] / max(z_tot, 1e-18))
        thermal_report = {
            "temperature_k": float(temperature_k),
            "n_states_evaluated": int(len(evals)),
            "highest_state_ev": float(evals[-1] - evals[0]),
            "boundary_boltzmann_weight": tail,
        }

    return {
        "error_class": "numerical_discretization_only",
        "finest_step_mev": float(steps_desc[-1]),
        "peak_budget_mev": float(peak_budget_mev),
        "second_finest_subgrid_peak_err_mev": penultimate_subgrid_err_mev,
        "second_finest_area_rel_err": penultimate_area_rel_err,
        "meets_peak_budget": bool(penultimate_subgrid_err_mev <= float(peak_budget_mev)),
        "grid_convergence": step_reports,
        "thermal_truncation": thermal_report,
    }


def compare_abc_modes(
    results_by_mode: dict[str, Any],
    frozen_benchmark: FrozenExperimentalBenchmark | None = None,
) -> dict[str, Any]:
    """Compare Modes A/B/C on a shared material without assuming C beats A/B."""
    summary: dict[str, Any] = {"modes": {}, "incremental_value": {}}
    base_res = results_by_mode.get("ab_initio")

    for mode_name, res in results_by_mode.items():
        top_peaks = [round(float(p["energy_ev"]), 4) for p in res.peak_table[:4]]
        row: dict[str, Any] = {
            "evaluation_class": res.evaluation_class,
            "top_peaks_ev": top_peaks,
            "peak_std_mev": float(res.uq_bands.get("peak_std_mev", 0.0)),
            "missing_channels": list(res.missing_channels),
        }
        if frozen_benchmark is not None:
            ev = evaluate_prediction_blind(res, frozen_benchmark)
            row["evaluation"] = {
                "is_valid_blind": ev.is_valid_blind_evaluation,
                "peak_error_mev_mean": ev.peak_error_mev_mean,
                "peak_error_mev_max": ev.peak_error_mev_max,
                "coverage_68": ev.coverage_68,
                "coverage_95": ev.coverage_95,
            }
        summary["modes"][mode_name] = row

    if base_res is not None:
        base_peaks = np.array([p["energy_ev"] for p in base_res.peak_table[:3]] or [0.0])
        base_err = (
            summary["modes"]["ab_initio"]["evaluation"]["peak_error_mev_mean"]
            if frozen_benchmark is not None
            else None
        )
        for mode_name, res in results_by_mode.items():
            if mode_name == "ab_initio":
                continue
            m_peaks = np.array([p["energy_ev"] for p in res.peak_table[:3]] or [0.0])
            n_cmp = min(len(base_peaks), len(m_peaks))
            delta_dict: dict[str, Any] = {
                "rms_peak_shift_vs_ab_initio_mev": float(
                    np.sqrt(np.mean((m_peaks[:n_cmp] - base_peaks[:n_cmp]) ** 2)) * 1000.0
                ),
                "uq_width_ratio_vs_ab_initio": float(
                    res.uq_bands.get("peak_std_mev", 0.0)
                    / max(float(base_res.uq_bands.get("peak_std_mev", 1.0)), 1e-6)
                ),
            }
            if frozen_benchmark is not None and base_err is not None:
                m_err = summary["modes"][mode_name]["evaluation"]["peak_error_mev_mean"]
                improvement = base_err - m_err
                delta_dict["peak_error_reduction_mev"] = float(improvement)
                delta_dict["outperformed_ab_initio"] = bool(improvement > 0.0)
            summary["incremental_value"][mode_name] = delta_dict

    return summary
