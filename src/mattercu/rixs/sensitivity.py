"""RIXS parameter sensitivity quantification and ab-initio vs fitted-model comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from mattercu.contracts.schemas import RIXSSpectrum


@dataclass
class SensitivityResult:
    """Propagated RIXS uncertainty envelopes and finite-difference Jacobians."""

    parameter_names: list[str]
    base_params: dict[str, float]
    param_uncertainties: dict[str, float]
    baseline_spectrum: RIXSSpectrum
    peak_energy_mev: np.ndarray                         # (Nq,)
    peak_energy_band_mev: tuple[np.ndarray, np.ndarray] # (low, high) (Nq,)
    intensity_band: tuple[np.ndarray, np.ndarray]       # (low, high) (Nq, Nw)
    integrated_weight_band: tuple[np.ndarray, np.ndarray]  # (low, high) (Nq,)
    jacobian_peak_energy: dict[str, np.ndarray]         # param -> dE_peak/dparam (Nq,)
    jacobian_integrated_weight: dict[str, np.ndarray]   # param -> dI_int/dparam (Nq,)
    metadata: dict[str, Any] = field(default_factory=dict)


def _peak_energies(spec: RIXSSpectrum) -> np.ndarray:
    idx = np.argmax(spec.intensity, axis=1)
    return spec.omega_loss_mev[idx]


def quantify_rixs_sensitivity(
    evaluate_fn: Callable[[dict[str, float]], RIXSSpectrum],
    base_params: dict[str, float],
    param_uncertainties: dict[str, float],
) -> SensitivityResult:
    """Quantify RIXS sensitivity to independent microscopic parameters via central perturbations.

    Computes quadrature uncertainty bands `+/- sqrt(sum_k (0.5 * |f(+d_k) - f(-d_k)|)^2)`
    and finite-difference Jacobians `dE_peak / dtheta_k` and `dI_int / dtheta_k`.
    """
    baseline = evaluate_fn(dict(base_params))
    base_peak = _peak_energies(baseline)
    base_int = baseline.integrated_intensity()

    var_peak = np.zeros_like(base_peak)
    var_int_w = np.zeros_like(base_int)
    var_spec = np.zeros_like(baseline.intensity)

    jac_peak: dict[str, np.ndarray] = {}
    jac_int: dict[str, np.ndarray] = {}

    names = [k for k in param_uncertainties if param_uncertainties[k] > 0.0]
    for name in names:
        delta = float(param_uncertainties[name])
        if name not in base_params:
            raise KeyError(f"Uncertainty key '{name}' not found in base_params.")
        p_plus = dict(base_params)
        p_minus = dict(base_params)
        p_plus[name] = float(base_params[name]) + delta
        p_minus[name] = float(base_params[name]) - delta

        spec_p = evaluate_fn(p_plus)
        spec_m = evaluate_fn(p_minus)

        pk_p, pk_m = _peak_energies(spec_p), _peak_energies(spec_m)
        iw_p, iw_m = spec_p.integrated_intensity(), spec_m.integrated_intensity()

        jac_peak[name] = (pk_p - pk_m) / (2.0 * delta)
        jac_int[name] = (iw_p - iw_m) / (2.0 * delta)

        var_peak += (0.5 * (pk_p - pk_m)) ** 2
        var_int_w += (0.5 * (iw_p - iw_m)) ** 2
        var_spec += (0.5 * (spec_p.intensity - spec_m.intensity)) ** 2

    sig_peak = np.sqrt(var_peak)
    sig_int = np.sqrt(var_int_w)
    sig_spec = np.sqrt(var_spec)

    return SensitivityResult(
        parameter_names=names,
        base_params=dict(base_params),
        param_uncertainties=dict(param_uncertainties),
        baseline_spectrum=baseline,
        peak_energy_mev=base_peak,
        peak_energy_band_mev=(base_peak - sig_peak, base_peak + sig_peak),
        intensity_band=(np.maximum(baseline.intensity - sig_spec, 0.0), baseline.intensity + sig_spec),
        integrated_weight_band=(np.maximum(base_int - sig_int, 0.0), base_int + sig_int),
        jacobian_peak_energy=jac_peak,
        jacobian_integrated_weight=jac_int,
        metadata={
            "method": "central_finite_difference_quadrature",
            "parameter_source": baseline.metadata.get("parameter_source", "ab_initio"),
        },
    )


def compare_ab_initio_vs_fitted(
    ab_initio_spec: RIXSSpectrum,
    fitted_spec: RIXSSpectrum,
) -> dict[str, Any]:
    """Compare an independent ab-initio RIXS prediction against a fitted-model spectrum.

    Explicitly reports quantitative discrepancies without tuning parameters.
    """
    if not np.allclose(ab_initio_spec.q_rlu, fitted_spec.q_rlu, atol=1e-6):
        raise ValueError("Cannot compare RIXSSpectrum objects evaluated on different q_rlu grids.")

    pk_ab = _peak_energies(ab_initio_spec)
    pk_fit = _peak_energies(fitted_spec)
    diff_pk = pk_ab - pk_fit

    iw_ab = ab_initio_spec.integrated_intensity()
    iw_fit = fitted_spec.integrated_intensity()
    rel_iw = np.abs(iw_ab - iw_fit) / np.maximum(iw_fit, 1e-12)

    return {
        "ab_initio_source": ab_initio_spec.metadata.get("parameter_source"),
        "fitted_source": fitted_spec.metadata.get("parameter_source"),
        "rms_peak_energy_diff_mev": float(np.sqrt(np.mean(diff_pk ** 2))),
        "max_abs_peak_energy_diff_mev": float(np.max(np.abs(diff_pk))),
        "mean_signed_peak_shift_mev": float(np.mean(diff_pk)),
        "max_peak_ratio_ab_over_fitted": float(np.max(pk_ab) / max(float(np.max(pk_fit)), 1e-12)),
        "mean_rel_integrated_weight_diff": float(np.mean(rel_iw)),
    }
