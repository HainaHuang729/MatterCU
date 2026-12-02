"""Blind RIXS benchmark evaluation, anti-leakage verification, and A/B/C mode comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.integrate import trapezoid

from mattercu.rixs.literature_library import DEFAULT_LITERATURE_ENTRIES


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
        if self.intensity_err is not None:
            self.intensity_err = np.asarray(self.intensity_err, dtype=np.float64)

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


def evaluate_prediction_blind(
    result: Any,
    benchmark: FrozenExperimentalBenchmark,
    peak_match_tol_ev: float = 0.25,
) -> BlindEvaluationMetrics:
    """Evaluate peak accuracy, spectral shape, resonance offset, and UQ coverage against a frozen dataset.

    Explicitly marks `is_valid_blind_evaluation = False` if `result` used target RIXS fitting
    (`evaluation_class == "reproduction_or_calibration"`) or lists `benchmark.dataset_id`
    among `fitted_benchmark_ids`.
    """
    prov = result.provenance_report
    fitted_ids = list(prov.get("fitted_benchmark_ids", []))
    is_blind = bool(
        result.evaluation_class != "reproduction_or_calibration"
        and benchmark.dataset_id not in fitted_ids
        and not prov.get("uses_target_rixs_fit", False)
    )

    pred_peaks_ev = [float(p["energy_ev"]) for p in result.peak_table]
    pred_areas = [float(p["area"]) for p in result.peak_table]

    exp_peaks = np.asarray(benchmark.peak_positions_ev, dtype=np.float64)
    matched_peaks: list[dict[str, float]] = []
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

    rel_area_err: float | None = None
    if benchmark.relative_peak_areas is not None and pred_areas:
        exp_a = np.asarray(benchmark.relative_peak_areas, dtype=np.float64)
        exp_a = exp_a / max(float(np.sum(exp_a)), 1e-12)
        matched_a = []
        for ep in exp_peaks:
            j = int(np.argmin(np.abs(np.asarray(pred_peaks_ev) - ep)))
            matched_a.append(pred_areas[j])
        pa = np.asarray(matched_a, dtype=np.float64)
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

    slice_keys = sorted(result.fixed_ein_slices.keys())
    if benchmark.eloss_ev is not None and benchmark.intensity is not None and slice_keys:
        res_key = slice_keys[int(np.argmax(result.xas_instrument))] if len(slice_keys) == len(result.ominc_ev) else slice_keys[0]
        pred_slice = np.interp(benchmark.eloss_ev, result.eloss_ev, result.fixed_ein_slices[res_key])
        ref = benchmark.intensity
        p_norm = pred_slice / max(float(np.max(pred_slice)), 1e-12)
        r_max = max(float(np.max(ref)), 1e-12)
        r_norm = ref / r_max
        res_arr = np.abs(p_norm - r_norm)
        shape_rmse = float(np.sqrt(np.mean((p_norm - r_norm) ** 2)))
        full_spec_res_max = float(np.max(res_arr))
        denom = float(np.linalg.norm(p_norm) * np.linalg.norm(r_norm))
        shape_cos = float(np.dot(p_norm, r_norm) / max(denom, 1e-12))
        if benchmark.intensity_err is not None and len(benchmark.intensity_err) == len(ref):
            err_norm = np.maximum(benchmark.intensity_err / r_max, 1e-6)
            weighted_chi2_red = float(np.mean(((p_norm - r_norm) / err_norm) ** 2))

        low68 = np.interp(benchmark.eloss_ev, result.eloss_ev, result.uq_bands["low_68"])
        high68 = np.interp(benchmark.eloss_ev, result.eloss_ev, result.uq_bands["high_68"])
        low95 = np.interp(benchmark.eloss_ev, result.eloss_ev, result.uq_bands["low_95"])
        high95 = np.interp(benchmark.eloss_ev, result.eloss_ev, result.uq_bands["high_95"])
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

    note = "Eligible blind evaluation" if is_blind else "NOT blind validation (fitted/calibrated to target data)"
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
    )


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
