"""No-control inversion of positive-loss RIXS lines.

Profile a smooth continuum, elastic response and DHO amplitude at each
point. Share continuum shape weakly within a trajectory. Sum over neighboring
pole/damping states using forward-backward messages. No subtracted intensities
or literature labels are inputs to the fit.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import itertools
import numpy as np
from scipy.special import voigt_profile
from .counting import _G, _W, _bank, _on_axis


@dataclass(frozen=True)
class UnpairedFit:
    peak_mev: float
    pole_mev: float
    gamma_mev: float
    spread_mev: float
    support: float
    status: str
    issues: tuple[str, ...]
    magnetic: np.ndarray
    elastic: np.ndarray
    background: np.ndarray
    phonon: np.ndarray

    @property
    def total(self):
        return self.magnetic + self.elastic + self.background + self.phonon


def _background(x, order):
    u = x / 500.0
    if order == 1:
        return np.stack([1 - u, u], axis=1)
    return np.stack([(1 - u) ** 2, 2 * u * (1 - u), u * u], axis=1)


@lru_cache(maxsize=8)
def _elastic_bank(width, extended=False):
    profiles = []
    widths = (1.0, 1.10, 1.20, 1.30, 1.40) if extended else (1.0, 1.05, 1.10)
    for ratio, broadening in itertools.product((0.0, 0.2, 0.45, 0.7), widths):
        # Keep the total response width close to nominal as tails vary.
        f = width * broadening
        sig = f * np.sqrt((1 - 0.5346 * ratio) ** 2 - 0.2166 * ratio**2) / np.sqrt(8 * np.log(2))
        for delta in (-2.0, 0.0, 2.0):
            penalty = (
                (delta / 2.0) ** 2
                + ((broadening - 1) / (0.20 if extended else 0.065)) ** 2
                + (ratio / 0.5) ** 2
            )
            profiles.append((delta, sig, ratio * f / 2, penalty))
    return np.asarray(profiles)


def _elastic(x, res, extended=False):
    offset, sig, g, penalty = _elastic_bank(res, extended).T
    e = voigt_profile(x[None, :] - offset[:, None], sig[:, None], g[:, None])
    return e / voigt_profile(0, sig, g)[:, None], penalty


def _noise(y, x):
    # Ignore steps across a held-out energy interval.
    steps = np.diff(x)
    mask = (x[1:-1] > 90) & (np.maximum(steps[:-1], steps[1:]) < 1.7 * np.median(steps))
    d = np.diff(y, 2)[mask]
    if d.size < 5:
        d = np.diff(y, 2)
    return max(0.003 * max(y), 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(6.0))


def _continuum(x, res, ph):
    # Signed local polynomial. Its intercept can compensate the elastic wing.
    # Only the total nonmagnetic prediction is interpreted.
    u = x / 400.0
    columns = [1 - u, u, 4 * u * (1 - u)]
    if ph is not None:
        columns.append(np.exp(-4 * np.log(2.0) * ((x - ph) / res) ** 2))
    return np.column_stack(columns)


def _profile(x, y, lines, res, mean, sd, sigma, *, extended=False, ph=None, design=None):
    """Solve each active set of continuum coefficients after projecting out the elastic response."""
    elastic, prior = _elastic(x, res, extended)
    b = (
        design
        if design is not None
        else (_continuum(x, res, ph) if extended else _background(x, len(mean) - 1))
    )
    m = len(mean)
    # Only the training bins
    # enter these normal equations, including scale and noise estimation.
    ne = len(elastic)
    length = len(lines)
    c = np.full((ne, length), np.inf)
    params = np.zeros((ne, length, m + 2))
    null = np.inf
    a = elastic
    mm = np.sum(lines**2, axis=1)
    ma = a @ lines.T
    my = lines @ y
    aa = np.sum(a * a, axis=1)
    ay = a @ y
    yy = y @ y + np.sum((sigma * mean / sd) ** 2)
    for k in range(m, -1, -1):
        for idx in itertools.combinations(range(m), k):
            if extended and idx[:3] != (0, 1, 2):
                continue
            u = b[:, idx]
            ridge = (sigma / sd[list(idx)]) ** 2
            ab = a @ u
            mb = lines @ u
            by = u.T @ y + ridge * mean[list(idx)]
            bi = np.linalg.inv(u.T @ u + np.diag(ridge))
            p, q = ab @ bi, mb @ bi
            s = aa - np.sum(ab * p, axis=1)
            t = ay - p @ by
            h = ma - p @ mb.T
            z = yy - by @ bi @ by
            j = my - q @ by
            g = mm - np.sum(q * mb, axis=1)
            e0 = t / s
            bg0 = (by @ bi)[None, :] - e0[:, None] * p
            null_good = (e0 >= 0) & np.all(bg0[:, 3 if extended else 0 :] >= 0, axis=1)
            residual0 = z - e0 * t
            if np.any(null_good):
                null = min(null, np.min((residual0 / sigma**2 + prior)[null_good]))
            rhs = j[None, :] - e0[:, None] * h
            lhs = np.maximum(g[None, :] - h * h / s[:, None], 1.0e-10)
            amp = np.maximum(0.0, rhs / lhs)
            el = e0[:, None] - amp * h / s[:, None]
            value = (residual0[:, None] - amp * rhs) / sigma**2 + prior[:, None]
            candidates = (value < c) & (el >= 0.0)
            if not np.any(candidates):
                continue
            i, j = np.nonzero(candidates)
            bg = by @ bi - el[i, j, None] * p[i] - amp[i, j, None] * q[j]
            good = np.all(bg[:, 3 if extended else 0 :] >= -1.0e-10, axis=1)
            i, j = i[good], j[good]
            c[i, j] = value[i, j]
            params[i, j] = 0.0
            params[i, j, 0] = el[i, j]
            params[i, j, -1] = amp[i, j]
            for col, pos in enumerate(idx):
                params[i, j, pos + 1] = (
                    bg[good, col] if extended and pos < 3 else np.maximum(bg[good, col], 0.0)
                )
    if not np.isfinite(c).any() or not np.isfinite(null):
        raise ValueError("Cannot separate a positive elastic line from this spectrum.")
    return c, params, null


def _messages(local, coord):
    """Sum product on a chain of (pole, damping) pairs. Broad jumps remain possible."""

    def normalize(a):
        return a / np.maximum(a.sum(), 1.0e-200)

    def transition(x, step):
        return 0.98 * np.exp(-0.5 * ((x[None, :] - x[:, None]) / step) ** 2) + 0.02

    messages = np.asarray(local).reshape(-1, len(_W), len(_G))
    result = messages.copy()
    for seq in (range(len(local)), range(len(local) - 1, -1, -1)):
        prev = None
        for i in seq:
            if prev is None:
                a = messages[i]
            else:
                span = np.clip(abs(coord[i] - coord[prev]) / 0.035, 0.5, 5.0)
                wp = transition(_W, 14 * np.sqrt(span))
                gp = transition(_G, 23 * np.sqrt(span))
                z = normalize(wp @ a @ gp.T)
                result[i] *= z
                a = normalize(z * messages[i])
            prev = i
    return [normalize(r).ravel() for r in result]


def _weight(cost):
    return np.exp(np.maximum(-700.0, -0.5 * (cost - cost.min()) / 1.35)) * np.isfinite(cost)


def _peak(curve):
    i = int(np.argmax(curve))
    if i == 0 or i == len(curve) - 1:
        return float(i)
    a, b, c = curve[i - 1 : i + 2]
    if a - 2 * b + c >= 0:
        return float(i)
    return i + float(0.5 * (a - c) / (a - 2 * b + c))


def invert_unpaired_line(
    coordinates,
    energies,
    intensities,
    *,
    resolution_mev,
    temperature_k,
    predict_at=None,
    pooled=True,
    order=1,
    extended=False,
    phonon_mev=None,
    _signed_mode=None,
):
    """Fit one uniformly configured, sorted line of positive-loss spectra.

    Coordinates are H on a single trajectory. A single trace is supported.
    predict_at is an optional sequence of grids, for example for blocked
    prediction. Intensities at those extra bins never enter the calculation.
    Spread is model sensitivity, not a sampling confidence interval.
    """
    coord = np.asarray(coordinates, float)
    if (
        coord.ndim != 1
        or not len(coord)
        or not np.isfinite(coord).all()
        or np.any(np.diff(coord) <= 0)
        or len(energies) != len(coord)
        or len(intensities) != len(coord)
        or order not in (1, 2)
    ):
        raise ValueError("Supply aligned spectra with strictly increasing H and background order 1 or 2.")
    res = float(resolution_mev)
    ph = phonon_mev
    signed = _signed_mode is not None
    if signed and (order != 1 or extended):
        raise ValueError("Signed response uses a smoothed linear continuum.")
    if extended and order != 2:
        raise ValueError("The extended continuum is quadratic.")
    if ph is not None and (not (extended or signed) or not 35.0 <= ph <= 95.0):
        raise ValueError("An optional 35–95 meV phonon requires the extended or signed continuum.")
    if signed:
        from ._thermal_bank import _basis, _sample, _signed_bank

        templates, peaks = _signed_bank(res, float(temperature_k), _signed_mode)
        sample = _sample
    else:
        templates, peaks = _bank(res, float(temperature_k))
        sample = _on_axis
    bank = templates.reshape(-1, templates.shape[-1])
    if predict_at is None:
        predict_at = energies
    if len(predict_at) != len(coord):
        raise ValueError("Supply one prediction grid per input.")
    scans = []
    for x, y in zip(energies, intensities):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if (
            x.shape != y.shape
            or x.ndim != 1
            or len(x) < 16
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or x[0] > 55
            or (signed and (np.sum(x >= 0) < 16 or np.min(np.abs(x)) > 60))
            or x[-1] < 315
            or y.max() <= 0
            or np.median(y[x >= 280]) <= 0
            or np.any(np.diff(x) <= 0)
            or np.max(np.diff(x)) > 105
        ):
            raise ValueError(
                "Need at least 16 ordered total-intensity bins from near zero to beyond 315 meV."
            )
        curves = sample(bank, x)
        scale = np.median(y[x >= 280])
        scans.append((x, y / scale, curves, scale, _noise(y[x >= 0], x[x >= 0]) / scale))
    mean = np.array([0.28, 0.62, 1.10]) if order == 2 else np.array([0.28, 1.10])
    sd = np.array([0.42, 0.48, 0.6]) if order == 2 else np.array([0.42, 0.6])
    if extended:
        mean = np.array([0.0, 1.0, 0.0] + ([0.0] if ph is not None else []))
        sd = np.array([0.23, 0.32, 0.16] + ([2.0] if ph is not None else []))
    if signed and ph is not None:
        mean = np.append(mean, 0.0)
        sd = np.append(sd, 2.0)
    pw, pg = np.meshgrid(_W, _G, indexing="ij")
    energy_cost = (((pw - 110.0) / 55.0) ** 2 + ((pg - 90.0) / 65.0) ** 2).ravel()
    if extended:
        energy_cost = (((pw - 110.0) / 45.0) ** 2 + ((pg - 90.0) / 45.0) ** 2).ravel()

    def local(i, prior, spread):
        x, y, curves, scale, sigma = scans[i]
        cost, coeff, null = _profile(
            x,
            y,
            curves,
            res,
            prior,
            spread,
            sigma,
            extended=extended,
            ph=ph,
            design=_basis(x, res, temperature_k, ph) if signed else None,
        )
        weights = _weight(cost + energy_cost[None, :])
        norm = weights.sum(axis=0)
        return norm / norm.sum(), weights / np.maximum(norm[None, :], 1.0e-250), coeff, null - cost.min()

    first = [local(i, mean, sd) for i in range(len(coord))]
    if pooled and len(coord) > 1:
        initial = np.stack([np.einsum("j,ij,ijk->k", w, p, c[:, :, 1:-1]) for w, p, c, _ in first])

        # One empirical shrinkage step. Each scan borrows a background
        # center only from *other* scans on the line.
        def refine(i):
            center = np.median(np.delete(initial, i, axis=0), axis=0)
            if signed and ph is not None:
                center[-1] = 0.0
                return local(i, 0.85 * center + 0.15 * mean, sd * np.array([0.48, 0.48, 1.0]))
            if extended and ph is not None:
                center[-1] = 0.0
                return local(i, 0.8 * center + 0.2 * mean, sd * np.array([0.6, 0.6, 0.6, 1.0]))
            return local(i, 0.85 * center + 0.15 * mean, 0.48 * sd)

        del first
        fits = [refine(i) for i in range(len(coord))]
        posterior = _messages([a[0] for a in fits], coord)
    else:
        fits = first
        posterior = [a[0] for a in fits]
    output = []
    for w, (_, cond, coefs, gain), (_, _, _, scale, _), grid in zip(posterior, fits, scans, predict_at):
        xp = np.asarray(grid, float)
        a = w[None, :] * cond
        amplitude = np.sum(a * coefs[:, :, -1], axis=0) * scale
        profile = amplitude @ (bank[:, 250:] if signed else bank)
        mag = amplitude @ sample(bank, xp)
        el = (np.sum(a * coefs[:, :, 0], axis=1) @ _elastic(xp, res, extended)[0]) * scale
        nuisance = np.einsum("ij,ijk->k", a, coefs[:, :, 1:-1]) * scale
        design = (
            _basis(xp, res, temperature_k, ph)
            if signed
            else (_continuum(xp, res, ph) if extended else _background(xp, order))
        )
        phonon = nuisance[-1] * design[:, -1] if ph is not None else np.zeros_like(xp)
        bg = design @ nuisance - phonon
        peak = _peak(profile)
        spread = float(np.sqrt(w @ ((peaks.ravel() - peak) ** 2)))
        issues = []
        if gain < 20 or profile.max() <= 1.0e-10 * scale:
            issues.append("weak_mode")
        if np.min(el + bg + phonon) < -1.0e-6 * scale:
            issues.append("negative_nonmagnetic")
        if spread > 14:
            issues.append("broad_peak_range")
        if peak < 0.8 * res:
            issues.append("elastic_overlap")
        if w[((pw == _W[0]) | (pw == _W[-1]) | (pg == _G[0]) | (pg == _G[-1])).ravel()].sum() > 0.18:
            issues.append("bank_edge")
        state = "unresolved" if "weak_mode" in issues else "review" if issues else "candidate"
        output.append(
            UnpairedFit(
                peak,
                float(w @ pw.ravel()),
                float(w @ pg.ravel()),
                spread,
                float(gain),
                state,
                tuple(issues),
                mag,
                el,
                bg,
                phonon,
            )
        )
    return output
