"""Blind RIXS benchmark evaluation, anti-leakage verification, and A/B/C mode comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.rixs_channels import ScanCondition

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

    scan_condition: ScanCondition | None = None
    composition: str = ""
    sample_id: str = ""
    covariance: np.ndarray | None = None
    mask: np.ndarray | None = None
    intensity_scale: float = 1.0
    expected_config_sha256: str = ""
    expected_input_hashes: dict[str, str] = field(default_factory=dict)
    private: bool = False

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
        payload = asdict(self)
        payload.pop("data_sha256")
        payload["scan_condition"] = self.scan_condition.to_dict() if self.scan_condition else None
        return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False,
                                         default=lambda x: np.asarray(x).tolist()).encode()).hexdigest()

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
    windows: dict = field(default_factory=dict)
    chi2: float | None = None
    covariance_rank: int | None = None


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
    if benchmark.scan_condition is not None:
        try:
            score = score_frozen_scan(result, benchmark, peak_match_tol_ev=peak_match_tol_ev)
            if score["status"] != "evaluated":
                return BlindEvaluationMetrics(benchmark.dataset_id, result.mode, result.evaluation_class,
                                              False, np.nan, np.nan, None, None, None, None, None, None,
                                              notes=score["reason"])
        except ProvenanceViolationError as exc:
            return BlindEvaluationMetrics(benchmark.dataset_id, result.mode, result.evaluation_class,
                                          False, np.nan, np.nan, None, None, None, None, None, None, notes=str(exc))
        full = score["windows"]["full"]
        return BlindEvaluationMetrics(
            benchmark.dataset_id, result.mode, result.evaluation_class, True,
            full["peak_error_mean_mev"], full["peak_error_max_mev"], None, full["rmse"], None, None, None, None,
            windows=score["windows"], chi2=full["chi2"], covariance_rank=full["covariance_rank"],
            chi2_dof=full["dof"], weighted_chi2_red=full["chi2_red"], chi2_type="frozen_scale",
            missing_peaks_ev=full.get("missing_peaks_ev", []), extra_peaks_ev=full.get("extra_peaks_ev", []),
            is_strict_verified_blind=True)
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
        if abs(float(r_temp) - float(benchmark.temperature_k)) <= 1e-8:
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
        if min_dq <= 1e-9:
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
    if bench_hash_ok and benchmark.data_sha256 != benchmark.compute_data_sha256():
        reasons.append("benchmark_hash_mismatch")
    if benchmark.expected_config_sha256 and benchmark.expected_config_sha256 != res_meta.get("config_sha256"):
        reasons.append("config_hash_mismatch")
    if benchmark.composition and benchmark.composition != res_meta.get("composition"):
        reasons.append("composition_mismatch")
    if benchmark.metadata.get("energy_shift_ev") or res_meta.get("target_derived_shift"):
        reasons.append("target_derived_shift")
    hashes_present = config_hash_ok and bench_hash_ok

    if require_metadata_match and (missing_conds or cond_checks.get("resolution_fwhm_mev") == "mismatch"):
        reasons.append(f"incomplete_or_mismatched_metadata(missing={missing_conds})")
    if require_hashes and not hashes_present:
        reasons.append("missing_provenance_hashes")

    slice_keys = sorted(result.fixed_ein_slices)
    res_key = slice_keys[len(slice_keys)//2] if slice_keys else None
    selected_row = None
    if benchmark.resonance_energy_ev is not None:
        res_key = next((e for e in slice_keys if abs(e-benchmark.resonance_energy_ev) < 1e-8), None)
        if res_key is None:
            reasons.append("incident_energy_mismatch")
    if getattr(result, "scan_conditions", ()) and any(v is not None for v in
            (benchmark.q_rlu, benchmark.pol_in, benchmark.temperature_k, benchmark.resonance_energy_ev)):
        options = [i for i, s in enumerate(result.scan_conditions) if
                   (res_key is None or abs(s.ein_ev-res_key) < 1e-8)
                   and (benchmark.q_rlu is None or np.allclose(s.q_rlu, benchmark.q_rlu, rtol=0, atol=1e-9))
                   and (benchmark.pol_in is None or _norm_label(s.pol_in) == _norm_label(benchmark.pol_in))
                   and (benchmark.temperature_k is None or abs(s.temperature_k-benchmark.temperature_k)<1e-8)
                   and (not benchmark.metadata.get("theta_deg") or (s.geometry and
                        abs(s.geometry.theta_deg-benchmark.metadata["theta_deg"]) < 1e-8))]
        if len(options) == 1:
            selected_row = options[0]
        else:
            reasons.append("missing_or_ambiguous_scan")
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
    if selected_row is not None:
        curve = result.instrument_spectrum[selected_row]
        peaks, _ = find_peaks(curve, prominence=.03*np.ptp(curve))
        pred_peaks_ev = result.eloss_ev[peaks].tolist()
        pred_areas = []
        for p in peaks:
            region = slice(max(p-3, 0), min(p+4, len(curve)))
            pred_areas.append(float(trapezoid(curve[region], result.eloss_ev[region])))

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
    if benchmark.eloss_ev is not None and benchmark.intensity is not None and res_key is not None:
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

        selected = result.fixed_ein_slices[res_key] if selected_row is None else result.instrument_spectrum[selected_row]
        pred_slice = np.interp(el_eval, result.eloss_ev, selected)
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
        matched_peaks=[] if benchmark.private else matched_peaks,
        missing_peaks_ev=[] if benchmark.private else missing_peaks_ev,
        extra_peaks_ev=[] if benchmark.private else extra_peaks_ev,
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


FROZEN_WINDOWS_EV = {"magnon": (0.05, 0.35), "continuum": (0.35, 0.75), "dd_ct": (0.80, 3.10)}


def _match_peaks(predicted, observed, tolerance):
    """Maximize the number of matches within tolerance, then minimize total distance."""
    p, o = np.asarray(predicted), np.asarray(observed)
    distances = abs(o[:, None] - p)
    rows, cols = linear_sum_assignment(np.where(distances <= tolerance, distances,
                                                 (1 + tolerance)*(1 + len(p) + len(o))))
    keep = distances[rows, cols] <= tolerance
    rows, cols = rows[keep], cols[keep]
    err = distances[rows, cols]*1000
    return dict(matched_peaks=len(err), missing_peaks_ev=np.delete(o, rows).tolist(),
                extra_peaks_ev=np.delete(p, cols).tolist(),
                peak_error_mean_mev=float(err.mean()) if err.size else None,
                peak_error_max_mev=float(err.max()) if err.size else None,
                peak_error_rms_mev=float(np.sqrt(np.mean(err**2))) if err.size else None)


def _chi_square(residual, covariance, errors):
    chi = rank = None
    if covariance is not None and len(residual):
        eigen, vectors = np.linalg.eigh(covariance)
        tol = np.max(abs(eigen)) * len(eigen) * np.finfo(float).eps
        if eigen.min() < -tol:
            raise ValueError("Covariance must be positive semidefinite")
        keep = eigen > tol
        rank = int(keep.sum())
        chi = float(np.sum((vectors[:, keep].T @ residual)**2 / eigen[keep])) if rank else None
    elif errors is not None:
        keep = errors > 0
        rank = int(keep.sum())
        chi = float(np.sum((residual[keep] / errors[keep])**2)) if rank else None
    return dict(chi2=chi, covariance_rank=rank, dof=rank, chi2_red=chi/rank if rank else None)


def score_energy_windows(eloss_ev, predicted, observed, *, errors=None, covariance=None, mask=None,
                         windows=None, reference_peaks=None, peak_match_tol_ev=0.05, private=False):
    """Score densities in their frozen units on the measured signed-loss grid, with no refit."""
    x, p, y = (np.asarray(v, float) for v in (eloss_ev, predicted, observed))
    if (x.ndim != 1 or len(x) < 2 or p.shape != x.shape or y.shape != x.shape or
            not np.isfinite(x).all() or np.any(np.diff(x) <= 0)):
        raise ValueError("Expected two spectra on the same increasing signed-loss grid")
    valid = np.ones(len(x), bool) if mask is None else np.asarray(mask, bool)
    if valid.shape != x.shape or not np.isfinite(p[valid]).all() or not np.isfinite(y[valid]).all():
        raise ValueError("Mask and finite measured points must agree")
    if covariance is not None:
        covariance = np.asarray(covariance, float)
        if (covariance.shape != (len(x), len(x)) or not np.isfinite(covariance).all()
                or not np.allclose(covariance, covariance.T, rtol=1e-12, atol=0)):
            raise ValueError("Expected a finite symmetric covariance matrix")
    if errors is not None:
        errors = np.asarray(errors, float)
        if errors.shape != x.shape or not np.isfinite(errors).all() or np.any(errors < 0):
            raise ValueError("Invalid pointwise measurement errors")
    indices = np.flatnonzero(valid)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1)
    def peaks(curve):
        return [float(x[run[k]]) for run in runs if len(run) >= 3
                for k in find_peaks(curve[run], prominence=max(0., 0.03*np.ptp(curve[run])))[0]]
    pred_peaks = peaks(p)
    ref_peaks = peaks(y) if reference_peaks is None else reference_peaks
    ranges = {**(FROZEN_WINDOWS_EV if windows is None else windows), "full": (float(x[0]), float(x[-1]))}
    scores = {}
    for name, (lo, hi) in ranges.items():
        if hi <= lo:
            raise ValueError("Invalid scoring window")
        select = valid & (x >= lo) & (x <= hi)
        diff = (p-y)[select]
        cov = covariance[np.ix_(select, select)] if covariance is not None else None
        chi = _chi_square(diff, cov, errors[select] if errors is not None else None)
        area_p = area_y = extent = 0.
        spans = []
        for run in runs:
            if not len(run):
                continue
            left, right = max(lo, x[run[0]]), min(hi, x[run[-1]])
            if left >= right:
                continue
            axis = np.r_[left, x[run][(x[run] > left) & (x[run] < right)], right]
            area_p += float(trapezoid(np.interp(axis, x[run], p[run]), axis))
            area_y += float(trapezoid(np.interp(axis, x[run], y[run]), axis))
            extent += right-left
            spans.append((left, right))
        match = _match_peaks([peak for peak in pred_peaks if lo <= peak <= hi],
                             [peak for peak in ref_peaks if any(span_lo <= peak <= span_hi for span_lo, span_hi in spans)],
                             peak_match_tol_ev)
        match["missing_peak_count"] = len(match["missing_peaks_ev"])
        match["extra_peak_count"] = len(match["extra_peaks_ev"])
        if private:
            del match["missing_peaks_ev"], match["extra_peaks_ev"]
        scores[name] = dict(window_ev=[lo, hi], coverage_fraction=float(np.clip(extent/(hi-lo), 0, 1)),
                            n_points=int(select.sum()), predicted_area=area_p if extent else None,
                            observed_area=area_y if extent else None,
                            signed_area_residual=area_p-area_y if extent else None,
                            rmse=float(np.sqrt(np.mean(diff**2))) if diff.size else None, **chi, **match)
    return scores


def score_frozen_scan(result, benchmark: FrozenExperimentalBenchmark, *, peak_match_tol_ev=0.05):
    """Verify the independent frozen record and select exactly one predicted detector row."""
    b, meta, prov = benchmark, result.metadata, result.provenance_report
    if not b.data_sha256 or b.compute_data_sha256() != b.data_sha256:
        raise ProvenanceViolationError("Frozen benchmark data or condition hash mismatch")
    if not b.expected_config_sha256 or b.expected_config_sha256 != meta.get("config_sha256"):
        raise ProvenanceViolationError("Frozen model configuration hash mismatch")
    if b.expected_input_hashes != meta.get("input_hashes", {}):
        raise ProvenanceViolationError("Microscopic input hash mismatch")
    serialized = [s.to_dict() for s in result.scan_conditions]
    digest = hashlib.sha256(json.dumps(serialized, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if digest != meta.get("scan_sha256"):
        raise ProvenanceViolationError("Prediction scan hash mismatch")
    if (b.dataset_id in prov.get("fitted_benchmark_ids", ()) or prov.get("uses_target_rixs_fit")
            or result.evaluation_class == "reproduction_or_calibration"
            or prov.get("eligible_for_blind_validation") is False):
        raise ProvenanceViolationError("Fitted benchmark ID or target calibration in frozen prediction")
    if any(record.get(key) for record in (b.metadata, meta, prov)
           for key in ("energy_shift_ev", "target_derived_shift", "target_exchange_fit", "align_edge_to_target_xas")):
        raise ProvenanceViolationError("Target shifts and fitted exchange are forbidden in frozen scoring")
    if (_norm_label(b.material) != _norm_label(result.material) or _norm_label(b.edge) != _norm_label(result.edge)
            or not b.composition or b.composition != meta.get("composition")
            or not b.sample_id or b.sample_id != meta.get("sample_id")):
        raise ProvenanceViolationError("Frozen material, composition, sample or edge mismatch")
    if b.exp_resolution_fwhm_mev != meta.get("resolution_fwhm_mev"):
        raise ProvenanceViolationError("Frozen detector resolution mismatch")
    if b.scan_condition is None or b.scan_condition.geometry is None:
        raise ProvenanceViolationError("Frozen scoring requires the complete measured scan geometry")
    condition = b.scan_condition
    if ((b.resonance_energy_ev is not None and condition.ein_ev != b.resonance_energy_ev)
            or (b.pol_in is not None and not np.array_equal(b.pol_in, condition.pol_in))
            or (b.q_rlu is not None and not np.array_equal(b.q_rlu, condition.q_rlu))
            or (b.temperature_k is not None and b.temperature_k != condition.temperature_k)):
        raise ProvenanceViolationError("Conflicting measured scan coordinates")
    match = [i for i, s in enumerate(serialized) if s == condition.to_dict()]
    if len(match) != 1:
        raise ProvenanceViolationError("Expected exactly one row at the frozen incident energy, q, geometry and polarization")
    if not np.isfinite(b.intensity_scale) or b.intensity_scale <= 0:
        raise ValueError("Frozen intensity scale must be positive")
    if b.intensity is None or b.eloss_ev is None:
        return dict(status="not_evaluated", reason="Missing measured spectrum")
    x = b.eloss_ev
    mask = (x >= result.eloss_ev[0]) & (x <= result.eloss_ev[-1])
    if b.mask is not None:
        mask &= np.asarray(b.mask, bool)
    if not mask.any():
        return dict(status="not_evaluated", reason="No measured energy overlap")
    prediction = np.interp(x, result.eloss_ev, result.instrument_spectrum[match[0]]) * b.intensity_scale
    scores = score_energy_windows(x, prediction, b.intensity, errors=b.intensity_err, covariance=b.covariance,
                                  mask=mask, reference_peaks=b.peak_positions_ev or None,
                                  peak_match_tol_ev=peak_match_tol_ev, private=b.private)
    return dict(status="evaluated", evaluation_class=result.evaluation_class, split="held_out",
                scale=b.intensity_scale, windows=scores, missing_channels=list(result.missing_channels))


def score_frozen_scans(result, benchmarks):
    """Aggregate scores and pi/sigma area ratios only within matched same-sample pairs."""
    benchmarks = list(benchmarks)
    return summarize_frozen_scans(benchmarks, [score_frozen_scan(result, b) for b in benchmarks])


def summarize_frozen_scans(benchmarks, scans):
    """Group already scored rows, including held-out calibrated comparators, on identical settings."""
    groups, scales = {}, {}
    for b, score in zip(benchmarks, scans, strict=True):
        if score["status"] != "evaluated":
            continue
        scale_key = (b.sample_id, b.edge, b.intensity_units)
        if scales.setdefault(scale_key, b.intensity_scale) != b.intensity_scale:
            raise ProvenanceViolationError("Matched scans require one independently frozen intensity scale")
        condition = b.scan_condition.to_dict()
        pol = condition.pop("pol_in")
        key = (b.sample_id, b.composition, b.material, b.edge, b.exp_resolution_fwhm_mev,
               b.intensity_scale, b.intensity_units, tuple(b.eloss_ev),
               None if b.mask is None else tuple(b.mask), json.dumps(condition, sort_keys=True))
        if isinstance(pol, str) and pol in ("pi", "sigma"):
            group = groups.setdefault(key, {})
            if pol in group:
                raise ProvenanceViolationError("Ambiguous replicate polarization row")
            group[pol] = score["windows"]["full"]
    ratios = []
    for group in groups.values():
        if len(group) != 2:
            continue
        pi, sigma = group["pi"], group["sigma"]
        if sigma["predicted_area"] and sigma["observed_area"]:
            ratios.append(dict(predicted=pi["predicted_area"]/sigma["predicted_area"],
                               observed=pi["observed_area"]/sigma["observed_area"]))
    return dict(scans=scans, polarization_pairs=ratios,
                polarization_status="matched" if ratios else "missing_matched_same_sample_pair")
