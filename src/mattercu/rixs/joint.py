"""Online, paired elastic calibration and joint magnetic/background counting model.

A positive zero displacement moves a feature to larger instrument coordinates.
The references precede the sample. No post-scan reference is needed. Transfer of
their intensity ratio is an explicit experimental assumption.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .counting import PairFit, _bank, _interp, _on_axis, _G, _W


@dataclass(frozen=True)
class PairCalibration:
    zero_mev: np.ndarray
    control_zero_mev: np.ndarray
    zero_se_mev: np.ndarray
    control_zero_se_mev: np.ndarray
    ratio: np.ndarray
    log_ratio_se: np.ndarray

    def _vectors(self, size):
        try:
            z, c, s, t, r, u = [np.broadcast_to(np.asarray(v, float), (size,)) for v in vars(self).values()]
        except ValueError as exc:
            raise ValueError("Expected one calibration per fit or one shared calibration.") from exc
        if (
            not np.isfinite([z, c, s, t, r, u]).all()
            or np.any(np.abs(z) > 6)
            or np.any(np.abs(c) > 6)
            or np.any((r < 0.7) | (r > 1.35))
            or np.any((s < 0) | (s > 1))
            or np.any((t < 0) | (t > 1))
            or np.any((u < 0) | (u > 0.06))
        ):
            raise ValueError("Weak or inconsistent zero or response transfer. Reacquire references.")
        return z, c, s, t, r, u


def _integer_pair(a, b):
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    if (
        a.shape != b.shape
        or a.ndim != 2
        or not a.size
        or not np.isfinite([a, b]).all()
        or any(np.any((v < 0) | (v != np.floor(v)) | (v > 2**52)) for v in (a, b))
    ):
        raise ValueError("Expected aligned, nonnegative integer counts.")
    return a, b


def calibrate_pair(
    loss_mev, counts, control_counts, *, resolution_mev, zero_floor_mev=0.10, ratio_floor=0.003
):
    """Use two equal-time, isolated Gaussian elastic standards before an acquisition.

    Both arms require a common, linear intensity scale and an almost dark floor.
    The control/foreground ratio is only transferable for the same source and paths.
    The returned errors include configurable, independent transfer floors.
    """
    x = np.asarray(loss_mev, float)
    a, b = _integer_pair(counts, control_counts)
    f = float(resolution_mev)
    if (
        x.shape != (a.shape[1],)
        or x.size < 21
        or not np.isfinite(x).all()
        or not np.isfinite([f, zero_floor_mev, ratio_floor]).all()
        or not 25 <= f <= 100
        or min(zero_floor_mev, ratio_floor) < 0
        or x[0] > -1.9 * f
        or x[-1] < 1.9 * f
        or np.any(np.diff(x) <= 0)
        or np.max(np.diff(x)) > 0.18 * f
        or not np.allclose(np.diff(x), np.diff(x)[0], rtol=1e-4, atol=1e-6)
    ):
        raise ValueError("Use a uniform, two-sided, resolved elastic grid covering at least ±1.9 FWHM.")

    def moments(y):
        n = y.sum(axis=1)
        if np.any(n < 2500):
            raise ValueError("Insufficient reference counts.")
        mu = (y @ x) / n
        d = x[None, :] - mu[:, None]
        width = np.sqrt(np.sum(y * d * d, axis=1) / n)
        ratio = width * np.sqrt(8 * np.log(2.0)) / f
        model = np.exp(-0.5 * (d / (f / np.sqrt(8 * np.log(2.0)))) ** 2)
        model *= (n / model.sum(axis=1))[:, None]
        chi = np.sum((y - model) ** 2 / np.maximum(model, 1.0), axis=1) / (len(x) - 2)
        if (
            np.any((ratio < 0.92) | (ratio > 1.08))
            or np.any(chi > 3.5)
            or np.any((y * (np.abs(d) > 1.55 * f)).sum(axis=1) > 0.004 * n)
        ):
            raise ValueError("Inconsistent, contaminated or clipped elastic reference.")
        return n, mu, np.sqrt(width**2 / n + zero_floor_mev**2)

    m, z, s = moments(a)
    n, c, t = moments(b)
    ref = PairCalibration(z, c, s, t, n / m, np.sqrt(1 / m + 1 / n + ratio_floor**2))
    ref._vectors(len(a))
    return ref


@dataclass(frozen=True)
class JointFit(PairFit):
    """Calibration SE includes shared transfer terms. It does not scale as counts grow."""

    ratio: np.ndarray
    ratio_se: np.ndarray
    calibration_se_mev: np.ndarray
    calibration_shape_se: np.ndarray
    gain_pull: np.ndarray


def _smooth(y):
    v = np.pad(y, ((0, 0), (1, 1)), mode="edge")
    return 0.25 * (v[:, :-2] + 2 * v[:, 1:-1] + v[:, 2:])


def _map_terms(x, delta):
    # T maps a spectrum on the foreground grid onto the control grid. Its
    # coefficients give the adjoint needed for the correlated counting error.
    if np.any(np.abs(delta) > 0.65 * np.min(np.diff(x))):
        raise ValueError("Relative drift exceeds the local correction range. Recalibrate.")
    dp = np.r_[0, 1 / np.diff(x)]
    dm = np.r_[1 / np.diff(x), 0]
    left = np.maximum(delta, 0)[:, None] * dp
    right = np.maximum(-delta, 0)[:, None] * dm
    mid = 1 - left - right

    def shift(y):
        return mid * y + left * np.roll(y, 1, axis=1) + right * np.roll(y, -1, axis=1)

    def adjoint(y):
        return mid * y + np.roll(left * y, -1, axis=1) + np.roll(right * y, 1, axis=1)

    def derivative(y):
        up = dp * (np.roll(y, 1, axis=1) - y)
        down = dm * (y - np.roll(y, -1, axis=1))
        # Average both slopes at zero, where linear interpolation has a cusp.
        mix = np.clip(0.5 + delta[:, None], 0.0, 1.0)
        return mix * up + (1 - mix) * down

    return shift, adjoint, derivative


def fit_joint_pairs(
    loss_mev,
    counts,
    control_counts,
    reference: PairCalibration,
    *,
    resolution_mev,
    temperature_k,
    free_ratio=False,
):
    """Fit each row of cumulative counts, conditional on a preceding standard pair.

    E[F]=A S(x-z)+B and E[C]=r T(c-z)B. Fit a positive r jointly with the
    magnetic amplitude, pole and damping via a profiled estimating equation.
    free_ratio discards radiometric transfer and uses only the reference zeros.
    Errors are local sandwich estimates including the resampling correlations.
    """
    a, b = _integer_pair(counts, control_counts)
    x = np.asarray(loss_mev, float)
    if x.shape != (a.shape[1],) or x.size < 16:
        raise ValueError("Require at least 16 aligned bins.")
    bank, peaks = _bank(float(resolution_mev), float(temperature_k))
    templates = _on_axis(bank, x)
    if x[0] > 25 or x[-1] < 280 or np.max(np.diff(x)) > 25:
        raise ValueError("Resolve the interval from near zero through at least 280 meV.")
    z, c, sz, sc, r0, sr = reference._vectors(len(a))
    shift, adjoint, derivative = _map_terms(x, c - z)
    # Local displacements on the calibrated signal grid. Estimate the energy
    # derivative on the 1 meV bank rather than the coarser experimental grid.
    hi, lo = np.minimum(x + 1, 500.0), np.maximum(x - 1, 0.0)
    gradients = (_on_axis(bank, hi) - _on_axis(bank, lo)) / (hi - lo)
    y = shift(a)
    smooth_a, smooth_b = _smooth(a), _smooth(b)
    log_r = np.log(np.ones_like(r0) if free_ratio else r0)
    prior = np.zeros_like(r0) if free_ratio else 1 / np.maximum(sr, 1.0e-5) ** 2
    r = np.exp(log_r)[:, None]
    wt = 1 / np.maximum(1.0, shift(smooth_a) + smooth_b / r**2)
    init = templates[::3, ::3].reshape(-1, len(x))
    score = (((y - b / r) * wt) @ init.T) / np.sqrt(wt @ (init * init).T)
    best = score.argmax(axis=1)
    n = len(_G[::3])
    w, g = _W[::3][best // n], _G[::3][best % n]
    for it in range(6):
        r = np.exp(log_r)[:, None]
        vs = shift(smooth_a) + smooth_b / r**2
        wt = 1 / np.maximum(vs, 1.0)
        base, dw, dg = _interp(templates, w, g)
        slope, slope_w, slope_g = _interp(gradients, w, g)
        s = shift(base - z[:, None] * slope)
        net = y - b / r
        ss = np.sum(s * s * wt, axis=1)
        amp = np.maximum(1.0e-8, np.sum(s * net * wt, axis=1) / ss)[:, None]
        residual = net - amp * s
        # Profile the aligned nonmagnetic intensity using both channels.
        # A raw control regressor alone correlates with the subtraction noise.
        bg = np.maximum((y - amp * s + b) / (1 + r), 0.0)
        jac = np.stack(
            [s, amp * shift(dw - z[:, None] * slope_w), amp * shift(dg - z[:, None] * slope_g), -bg], axis=1
        )
        jw = jac * wt[:, None, :]
        h = jw @ jac.transpose(0, 2, 1)
        h[:, 3, 3] += prior
        scale = np.sqrt(np.maximum(h.diagonal(axis1=1, axis2=2), 1.0e-16))
        hn = h / scale[:, None, :] / scale[:, :, None]
        inverse = np.linalg.inv(hn + np.eye(4) * 1.0e-10) / scale[:, None, :] / scale[:, :, None]
        rhs = (jw @ residual[:, :, None])[:, :, 0]
        rhs[:, 3] += prior * (np.log(r0) - log_r)
        step = (inverse @ rhs[:, :, None])[:, :, 0]
        if it != 5:
            w = np.clip(w + np.clip(step[:, 1], -12.0, 12.0), _W[0], _W[-1])
            g = np.clip(g + np.clip(step[:, 2], -20.0, 20.0), _G[0], _G[-1])
            log_r = np.clip(log_r + np.clip(step[:, 3], -0.12, 0.12), np.log(0.65), np.log(1.4))
    # Project count and calibration perturbations through the fitted equations.
    weights = (inverse @ jw)[:, 1:4]
    d_delta = derivative(_smooth(a - amp * (base - z[:, None] * slope)))
    ref_jac = np.stack([(-d_delta + amp * shift(slope)) * sz[:, None], d_delta * sc[:, None]], axis=2)
    dz = weights @ ref_jac
    dr = inverse[:, 1:4, 3] * (prior * sr)[:, None]
    sys = dz @ dz.transpose(0, 2, 1) + dr[:, :, None] * dr[:, None, :]
    wa = np.stack([adjoint(v) for v in weights.transpose(1, 0, 2)], axis=1)
    cov = (wa * smooth_a[:, None, :]) @ wa.transpose(0, 2, 1)
    cov += (weights * (smooth_b / r**2)[:, None, :]) @ weights.transpose(0, 2, 1)
    pull = (log_r - np.log(r0)) * np.sqrt(prior)
    chi = (np.sum(residual**2 * wt, axis=1) + pull**2) / (len(x) - (4 if free_ratio else 3))
    total = sys + cov * np.maximum(1.0, chi)[:, None, None]
    pk, pw, pg = _interp(peaks, w, g)
    j = (np.arange(len(w)), base.argmax(axis=1))
    mx = base[j][:, None]
    sw = (dw - base / mx * dw[j][:, None]) / mx
    sg = (dg - base / mx * dg[j][:, None]) / mx

    def errors(v):
        p = v[:, 0, 0] * pw**2 + 2 * v[:, 0, 1] * pw * pg + v[:, 1, 1] * pg**2
        t = v[:, 0, 0, None] * sw**2 + 2 * v[:, 0, 1, None] * sw * sg + v[:, 1, 1, None] * sg**2
        return np.sqrt(np.maximum(p, 0.0)), np.sqrt(np.maximum(t.mean(axis=1), 0.0))

    pe, se = errors(total)
    pc, cs = errors(sys)
    ratio = r[:, 0]
    ratio_se = ratio * np.sqrt(np.maximum(total[:, 2, 2], 0.0))
    valid = (
        (w > 41)
        & (w < 179)
        & (g > 26)
        & (g < 204)
        & (chi < 2.5)
        & (amp[:, 0] * np.sqrt(ss) > 7)
        & (np.abs(step[:, 1]) < 2.5)
        & (np.abs(step[:, 2]) < 5.0)
        & (np.abs(step[:, 3]) < 0.015)
        & (np.abs(pull) < 4.0)
        & (ratio > 0.68)
        & (ratio < 1.37)
        & (ratio_se < 0.12)
        & (a.sum(axis=1) > 50)
        & (b.sum(axis=1) > 50)
        & (np.linalg.det(hn) > 1.0e-7)
        & np.isfinite(pe)
        & np.isfinite(se)
        & (pe > 0)
        & (se > 0)
    )
    return JointFit(w, g, pk, pe, se, chi, valid, ratio, ratio_se, pc, cs, pull)


def pilot_target(
    pairs,
    peak_se_mev,
    shape_se,
    calibration_se_mev,
    calibration_shape_se,
    valid,
    *,
    allocation,
    max_pairs=12,
    on_invalid: str = "stop",
):
    """Choose the final cumulative duration once from the observed short pilot.

    Under inverse-time counting variance the fixed-budget solution weights
    points by the square root of their one-unit variance. Calibration uncertainty
    is retained for review and excluded from the reducible cost proxy.
    When a pilot is invalid (`valid == False`), `on_invalid="stop"` (default)
    returns `pairs` so zero additional beamtime is spent before operator review;
    `on_invalid="cap"` preserves legacy extension to `max_pairs`.
    """
    if on_invalid not in ("stop", "cap"):
        raise ValueError("on_invalid must be 'stop' or 'cap'.")
    if (
        not isinstance(pairs, int)
        or not isinstance(max_pairs, int)
        or not 1 <= pairs < max_pairs <= 1000
        or not np.isfinite(allocation)
        or allocation <= 0
    ):
        raise ValueError("Use a positive allocation and a pilot shorter than the cap.")
    a, b, c, d, v = np.broadcast_arrays(
        np.asarray(peak_se_mev, float),
        np.asarray(shape_se, float),
        np.asarray(calibration_se_mev, float),
        np.asarray(calibration_shape_se, float),
        valid,
    )
    if not np.isin(v, [0, 1]).all():
        raise ValueError("Expected nonnegative calibration errors bounded by total errors.")
    ok = np.asarray(v, bool)
    check = ok if on_invalid == "stop" else np.ones_like(ok, dtype=bool)
    if (
        not np.isfinite(a[check]).all()
        or not np.isfinite(b[check]).all()
        or not np.isfinite(c[check]).all()
        or not np.isfinite(d[check]).all()
        or np.any(np.minimum(a[check], b[check]) < 0)
        or np.any(np.minimum(c[check], d[check]) < 0)
        or np.any(c[check] > a[check] + 1.0e-8)
        or np.any(d[check] > b[check] + 1.0e-8)
    ):
        raise ValueError("Expected nonnegative calibration errors bounded by total errors.")
    invalid_target = pairs if on_invalid == "stop" else max_pairs
    out = np.full(ok.shape, invalid_target, dtype=int)
    if np.any(ok):
        a_ok, b_ok, c_ok, d_ok = a[ok], b[ok], c[ok], d[ok]
        noise = np.sqrt(
            pairs * np.maximum(np.maximum(a_ok * a_ok - c_ok * c_ok, (b_ok * b_ok - d_ok * d_ok) / 0.007**2), 0.0)
        )
        out[ok] = np.clip(np.ceil(allocation * noise), pairs + 1, max_pairs).astype(int)
    return out


def pilot_review(peak, peak_se, shape_se, valid, initial_peak, initial_se, initial_valid):
    """Review weak, unstable or invalid end points without silently extending the cap."""
    return (
        (~np.asarray(valid, bool))
        | (np.asarray(peak_se) > 8.0)
        | (np.asarray(shape_se) > 0.06)
        | (
            np.asarray(initial_valid, bool)
            & (np.abs(peak - initial_peak) > np.maximum(5.0, 2.5 * np.hypot(initial_se, peak_se)))
        )
    )


def combine_references(references, durations):
    """Pool independent pre-block standards by exposure, never using future blocks.

    Assumes constant unit flux and a common background within a point. Large
    steps are incompatible with this small-shift approximation. Each interval
    refers to one *independent* calibration, not a copy of an earlier read.
    """
    if not references or len(references) != len(durations):
        raise ValueError("One duration is required per independent standard.")
    values = np.broadcast_arrays(*[np.asarray(w, float) for w in durations])
    w = np.stack(values)
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Use positive finite durations.")
    w = w / w.sum(axis=0)
    if w.ndim == 1:
        w = w[:, None]
    if w.ndim != 2:
        raise ValueError("Use one vector per interval.")
    n = max(w.shape[1], *(np.size(r.zero_mev) for r in references))
    z, c, s, t, r, u = [np.stack(v) for v in zip(*(ref._vectors(n) for ref in references))]
    if (
        np.any(np.ptp(c, axis=0) > 4.0)
        or np.any(np.ptp(z, axis=0) > 4.0)
        or np.any(np.ptp(np.log(r), axis=0) > 0.095)
    ):
        raise ValueError("References disagree. Split the scan and review calibration.")

    def avg(x):
        return np.sum(w * x, axis=0)

    ratio = avg(r)
    wr = w * r / ratio
    return PairCalibration(
        avg(z),
        np.sum(wr * c, axis=0),
        np.sqrt(np.sum((w * s) ** 2, axis=0)),
        np.sqrt(np.sum((wr * t) ** 2, axis=0)),
        ratio,
        np.sqrt(np.sum((wr * u) ** 2, axis=0)),
    )
