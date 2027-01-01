"""Angle-dependent Bragg–Brentano profiles for multiphase laboratory scans."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256

import numpy as np
from scipy.optimize import least_squares

from .forward import powder_reflections
from .heuristic_init import estimate_xrd_initial_params, project_bragg_brentano_shift
from .phase_analysis import PhaseMixtureFit, _MixtureProblem, _summarize
from .profile import PowderPattern
from .structure import PowderStructure


def _response_id(instrument, candidates, settings, x, weighted):
    if instrument is None:
        return None
    if not isinstance(instrument, str) or not instrument.strip():
        raise ValueError("Use a nonempty instrument ID including acquisition settings")
    digest = sha256(
        repr(("bragg-brentano/1", instrument.strip(), settings, weighted)).encode()
    )
    # Text exports may have last-digit jitter. Compare nominal grids when
    # deviations are below 0.1% of a step. Fit the original points unchanged.
    nominal = np.linspace(x[0], x[-1], len(x))
    grid = nominal if np.max(abs(x - nominal)) <= 0.001 * np.median(np.diff(x)) else x
    digest.update(grid.astype("<f8").tobytes())
    for name, cell in candidates.items():
        digest.update(repr((name, cell.species)).encode())
        for a in (cell.lattice, cell.frac_coords, cell.occupancies, cell.b_iso):
            digest.update(np.asarray(a, dtype="<f8").tobytes())
    return digest.hexdigest()


def _design(candidates, x, wavelengths, mono, max_dilation=0.002):
    # Fix support before optimization. Preserve exact ±4° window for default tight
    # dilation (<=0.002), and expand envelope for wide-dilation fits so high-angle
    # shifted peaks stay inside their grid support.
    pad = 4.0
    dil = float(max_dilation)
    if dil > 0.002:
        lo_sin = max(0.0, (1.0 - dil) * float(np.sin(np.deg2rad(max(0.0, x[0] - pad) / 2.0))))
        hi_sin = min(
            1.0 - 1e-9,
            (1.0 + dil) * float(np.sin(np.deg2rad(min(179.9, x[-1] + pad) / 2.0))),
        )
        limits = (
            float(np.rad2deg(2.0 * np.arcsin(lo_sin))),
            float(np.rad2deg(2.0 * np.arcsin(hi_sin))),
        )
    else:
        limits = max(0.0, x[0] - pad), x[-1] + pad
    table = []
    for j, cell in enumerate(candidates.values()):
        for role, wave in enumerate(wavelengths):
            for line in powder_reflections(
                cell,
                wavelength=wave,
                two_theta_range=limits,
                anomalous=True,
                monochromator_two_theta_deg=mono,
            ):
                table.append(
                    (j, role, line.two_theta, 0.25 / line.d_spacing**2, line.intensity)
                )
    if not table:
        raise ValueError("No calculated lines in the scan window")
    phase, line_type, angle, s2, area = np.asarray(table).T
    phase, line_type = phase.astype(int), line_type.astype(int)
    theta = np.deg2rad(angle / 2)
    tangent, sine = np.tan(theta), np.sin(theta)
    if dil > 0.002:
        angle_lo = np.rad2deg(2.0 * np.arcsin(np.minimum(sine / (1.0 + dil), 1.0 - 1e-12)))
        angle_hi = np.rad2deg(2.0 * np.arcsin(np.minimum(sine / (1.0 - dil), 1.0 - 1e-12)))
        lo, hi = x.searchsorted([angle_lo - pad, angle_hi + pad])
    else:
        lo, hi = x.searchsorted([angle - pad, angle + pad])
    size = hi - lo
    if size.sum() > 2_000_000:
        raise ValueError(
            "Too many profile samples. Reduce the angular window or candidate list."
        )
    k = np.repeat(np.arange(len(angle)), size)
    grid = np.arange(len(k)) + (lo - (size.cumsum() - size))[k]
    xx = x[grid]
    address = grid + phase[k] * len(x)
    n = len(candidates)

    def curves(p, *, peak_scales=None, primary_only=False):
        zero, displacement, slope, intercept, skew0, skew1 = p[:6]
        ratio = np.r_[1.0, p[7 : -4 * n]]
        floors, eta, b, strain = np.split(p[-4 * n :], 4)
        arg = sine / (1 + strain[phase])
        reachable = arg < 1.0 - 1e-12
        strength = area * ratio[line_type] / ratio.sum() * np.exp(-2 * s2 * b[phase])
        strength = np.where(reachable, strength, 0.0)
        if primary_only:
            strength[line_type != 0] = 0.0
        center = (
            zero
            + displacement * np.cos(theta)
            + np.rad2deg(2 * np.arcsin(np.minimum(arg, 1.0 - 1e-12)))
        )
        fwhm = np.hypot(slope * tangent - intercept, floors[phase])
        skew = np.clip(skew0 + skew1 / tangent, -0.5, 0.5)
        # A linear trend in log odds keeps 0 ≤ η ≤ 1 for all angles.
        mix = eta[phase] / (
            eta[phase] + (1 - eta[phase]) * np.exp(-p[6] * (sine - 0.5))
        )
        if peak_scales is not None:
            height = (
                strength
                / fwhm
                * ((1 - mix) * np.sqrt(4 * np.log(2) / np.pi) + mix * 2 / np.pi)
            )
            return center, fwhm, height * peak_scales[phase]
        offset = xx - center[k]
        # The two half widths sum to the FWHM. The split kernel retains
        # unit area before truncation, including when the skew changes.
        u = (offset / fwhm[k] / (1 - np.sign(offset) * skew[k])) ** 2
        gauss = strength / fwhm * (1 - mix) * np.sqrt(4 * np.log(2) / np.pi)
        lorentz = strength / fwhm * mix * 2 / np.pi
        values = gauss[k] * np.exp(-4 * np.log(2) * u) + lorentz[k] / (1 + 4 * u)
        return np.bincount(address, values, minlength=len(x) * n).reshape(n, -1).T

    return curves


def fit_bragg_brentano(
    candidates: Mapping[str, PowderStructure],
    observed: PowderPattern,
    *,
    wavelength: float = 1.5406,
    secondary_wavelength: float | None = None,
    secondary_ratio: float = 0.5,
    satellite_wavelength: float | None = None,
    monochromator_two_theta_deg: float = 0.0,
    fwhm_deg: float = 0.115,
    background_degree: int = 6,
    max_dilation: float = 0.002,
    instrument_id: str | None = None,
    init_mode: str = "baseline",
) -> PhaseMixtureFit:
    """Fit a resolved, wide-angle laboratory pattern using variable projection.

    Wavelengths in Å. Optional Kα2/Kα1 ratio is refined within ±30% of the
    supplied value. A specified short-wavelength satellite (e.g. residual Kβ)
    shares the phase scales, with ratio in [0, 0.02]. Pass a stable instrument
    and acquisition ID to enable separate standard-based response calibration.

    Each phase has a width floor, mixing fraction, extra isotropic B and small
    isotropic dilation bounded by ±max_dilation (default ±0.002, up to 0.05).
    The latter updates angles and volume only. This is a profile approximation,
    not a refinement of the atomic sites.
    """
    names = tuple(candidates)
    n = len(names)
    if not n or any(not isinstance(s, str) or not s.strip() for s in names):
        raise ValueError("Supply at least one named candidate structure")
    if not isinstance(background_degree, int) or not 0 <= background_degree <= 6:
        raise ValueError("background_degree must be an integer from 0 to 6")
    if not np.isfinite(max_dilation) or not 0.0 < max_dilation <= 0.05:
        raise ValueError("max_dilation must be in (0, 0.05]")
    if not 0.5 <= wavelength <= 3:
        raise ValueError("Expected laboratory wavelength in [0.5, 3] Å")
    if init_mode not in ("baseline", "heuristic", "safe_heuristic"):
        raise ValueError(
            "init_mode must be one of 'baseline', 'heuristic', or 'safe_heuristic'"
        )
    x, y = observed.two_theta, observed.intensity
    if x[-1] > 165 or np.ptp(x) < 30 or np.ptp(y) == 0 or len(x) * n > 4_000_000:
        raise ValueError(
            "Need a nonconstant, wide-angle scan (span ≥30°, maximum 165°) of manageable size"
        )
    low = max(0.02, 2 * float(np.median(np.diff(x))))
    if not low < fwhm_deg < 0.45:
        raise ValueError(f"Starting FWHM must be in ({low:g}, 0.45) degrees")
    waves = [float(wavelength)]
    labels = [
        "zero_deg",
        "displacement_deg",
        "slope_deg",
        "intercept_deg",
        "skew",
        "skew_cot",
        "lorentz_logit_slope",
    ]
    start = [0.0, 0.0, 0.11, 0.06, 0.0, 0.021, 1.0]
    lower = [-0.25, -0.3, 0.001, -0.25, -0.2, -0.1, -10.0]
    upper = [0.25, 0.3, 0.5, 0.3, 0.2, 0.12, 10.0]
    if secondary_wavelength is not None:
        if not (
            wavelength < secondary_wavelength <= 1.05 * wavelength
            and 0 < secondary_ratio <= 1
        ):
            raise ValueError("Invalid laboratory doublet wavelength or ratio")
        labels.append("secondary_ratio")
        waves.append(float(secondary_wavelength))
        start.append(float(secondary_ratio))
        lower.append(0.7 * secondary_ratio)
        upper.append(1.3 * secondary_ratio)
    if satellite_wavelength is not None:
        if not max(0.5, 0.7 * wavelength) <= satellite_wavelength < wavelength:
            raise ValueError("Satellite wavelength must be shorter than the primary")
        labels.append("satellite_ratio")
        waves.append(float(satellite_wavelength))
        start.append(0.001)
        lower.append(0.0)
        upper.append(0.02)
    dil_bound = float(max_dilation)
    for label, init, lo, hi in [
        ("floor_deg", fwhm_deg, low, 0.45),
        ("lorentz_fraction", 0.5, 0.0, 1.0),
        ("extra_b_a2", 0.4, 0.0, 2.0),
        ("dilation", 0.0, -dil_bound, dil_bound),
    ]:
        labels.extend(f"{label}/{name}" for name in names)
        start.extend([init] * n)
        lower.extend([lo] * n)
        upper.extend([hi] * n)
    dof = len(x) - (len(start) + n + background_degree + 2)
    if dof < 3:
        raise ValueError("Insufficient residual degrees of freedom")
    settings = (
        waves,
        float(secondary_ratio),
        float(monochromator_two_theta_deg),
        background_degree,
        float(fwhm_deg),
    )
    if dil_bound != 0.002:
        settings = (*settings, dil_bound)
    response = _response_id(
        instrument_id, candidates, settings, x, observed.sigma is not None
    )
    scan = sha256(y.astype("<f8").tobytes()).hexdigest()
    curves = _design(candidates, x, waves, monochromator_two_theta_deg, max_dilation=dil_bound)
    cheb = np.polynomial.chebyshev.chebvander(
        2 * (x - x[0]) / np.ptp(x) - 1, background_degree
    )
    background = np.column_stack((cheb, 10 / x))
    problem = _MixtureProblem(candidates, observed, curves, background)
    objective = problem.objective
    # Screen fixed templates before similar phases can artificially
    # diversify by fitting different widths and displacements.
    if n > 1:
        design = problem._project(curves(np.asarray(start)) / problem.sigma[:, None])
        norms = np.linalg.norm(design, axis=0)
        if np.any(norms == 0):
            raise ValueError("A candidate has no signal in this scan")
        similarity = (design / norms).T @ (design / norms)
        if np.max(abs(similarity - np.eye(n))) >= 0.995:
            raise ValueError("Indistinguishable candidate structures")
    def _baseline_start() -> list[float]:
        cand = list(start)
        if dil_bound > 0.002:
            # Coarse shared-dilation search (0.001 step ≈ 0.08° shift) prevents non-overlapping
            # peaks from stalling local gradient descent when cells are perturbed beyond ±0.2%.
            n_grid = max(19, int(round(dil_bound / 0.001)) * 2 + 1)
            best_dil = float(
                min(
                    np.linspace(-0.95 * dil_bound, 0.95 * dil_bound, n_grid),
                    key=lambda d: np.linalg.norm(objective(np.array([*cand[:-n], *([d] * n)]))),
                )
            )
            cand[-n:] = [best_dil] * n
        cand[0] = float(
            min(
                np.linspace(-0.24, 0.24, 13),
                key=lambda z: np.linalg.norm(objective(np.array([z, *cand[1:]]))),
            )
        )
        return cand

    def _heuristic_start() -> list[float]:
        est = estimate_xrd_initial_params(
            observed, candidates=candidates, wavelength=wavelength
        )
        z_h, d_h = project_bragg_brentano_shift(
            est.zero_deg,
            est.displacement_deg,
            est.effective_zero_deg,
            x,
            zero_bound=0.24,
            disp_bound=0.28,
        )
        slope_h = float(np.clip(est.slope_deg, 0.01, 0.45))
        cand = list(start)
        cand[0] = z_h
        cand[1] = d_h
        cand[2] = slope_h
        cand[3] = float(np.clip(0.25 * slope_h, -0.20, 0.25))
        cand[4] = float(np.clip(est.skew, -0.18, 0.18))
        floor_h = float(np.clip(est.fwhm_deg, low + 1e-3, 0.44))
        eta_h = float(np.clip(est.lorentz_fraction, 0.05, 0.95))
        cand[-4 * n : -3 * n] = [floor_h] * n
        cand[-3 * n : -2 * n] = [eta_h] * n
        # 3-point local polish on zero_deg around heuristic shift (~2 ms).
        cand[0] = float(
            min(
                (float(np.clip(z_h + dz, -0.245, 0.245)) for dz in (-0.02, 0.0, 0.02)),
                key=lambda z: np.linalg.norm(objective(np.array([z, *cand[1:]]))),
            )
        )
        return cand

    solve_kw = {
        "bounds": (lower, upper),
        "max_nfev": 120 if dil_bound > 0.002 else 80,
        "x_scale": "jac",
        "ftol": 1e-8,
        "gtol": 1e-11,
    }
    if init_mode == "baseline":
        fit = least_squares(objective, _baseline_start(), **solve_kw)
    elif init_mode == "heuristic":
        fit = least_squares(objective, _heuristic_start(), **solve_kw)
    else:
        start_h = _heuristic_start()
        start_b = _baseline_start()
        cost_h0 = float(np.linalg.norm(objective(np.asarray(start_h))))
        cost_b0 = float(np.linalg.norm(objective(np.asarray(start_b))))
        first, second = (start_h, start_b) if cost_h0 <= cost_b0 else (start_b, start_h)
        fit = least_squares(objective, first, **solve_kw)
        clear_win = (
            cost_h0 <= 0.995 * cost_b0
            and fit.success
            and float(np.linalg.norm(fit.fun)) < cost_h0
        )
        if not clear_win and (
            not fit.success
            or float(np.linalg.norm(fit.fun)) >= min(cost_h0, cost_b0)
            or cost_h0 > 0.995 * cost_b0
        ):
            alt = least_squares(objective, second, **solve_kw)
            if alt.success and (
                not fit.success
                or float(np.linalg.norm(alt.fun)) < float(np.linalg.norm(fit.fun))
            ):
                fit = alt
    if not fit.success:
        raise RuntimeError(f"Laboratory profile optimization failed: {fit.message}")
    params = dict(zip(labels, map(float, fit.x)))
    floors, _, _, strain = np.split(fit.x[-4 * n :], 4)
    # Companion peaks are subtracted before testing independent support.
    radiation = [(waves[0], 1.0)]
    # A vanishing optional satellite is a nested model, not a clipped lattice or width.
    if (
        satellite_wavelength is not None
        and fit.active_mask[labels.index("satellite_ratio")] == -1
    ):
        fit.active_mask[labels.index("satellite_ratio")] = 0
    return _summarize(
        problem,
        fit,
        np.median(floors),
        radiation,
        dof,
        profile_lines=curves,
        primary_profiles=curves(fit.x, primary_only=True),
        volume_scale=(1 + strain) ** 3,
        parameters=params,
        response_id=response,
        scan_id=scan,
    )
