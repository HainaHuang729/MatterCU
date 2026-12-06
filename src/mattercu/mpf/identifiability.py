"""Local information, global sensitivity, nonlinear profiles and partial pooling."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, least_squares, minimize_scalar
from scipy.stats import chi2, qmc

from mattercu.contracts.mpf import IdentifiabilityReport
from mattercu.rixs.secno_closure import compute_dynamical_magnetic_rixs
from .dataset import FILMS, _csv_rows, load_secno_ccby_dispersions, secno_specimen_catalog
from .hierarchy import FEATURE_SIGMA, PROBE_FEATURES, MPFForwardModel


def _design(observables):
    if isinstance(observables, dict):
        design = dict(observables)
    else:
        names = (observables,) if isinstance(observables, str) else observables
        design = {key: FEATURE_SIGMA[key] for name in names for key in PROBE_FEATURES.get(name, (name,))}
    if any(not np.isfinite(s) or s <= 0 for s in design.values()):
        raise ValueError("Feature standard errors must be finite and positive")
    return design


def local_information(model, level, specimen, nominal_params, observables, *, rank_rtol=1e-2):
    """SVD of Sigma^-1/2 J in coordinates (theta - lower) / prior width."""
    if not 0 < rank_rtol < 1:
        raise ValueError("rank_rtol must be between zero and one")
    design = _design(observables)
    names = level.free_parameter_names
    p = model.parameters(level.level_id, nominal_params, specimen)
    lo = np.array([level.parameter_bounds[k][0] for k in names])
    hi = np.array([level.parameter_bounds[k][1] for k in names])
    widths = hi - lo
    nominal = np.array([p[k] for k in names])
    x0 = (nominal - lo) / widths
    sigma = np.array(list(design.values()))

    def forward(x):
        params = dict(zip(names, np.clip(lo + x * widths, lo, hi)))
        return (
            model.features(level.level_id, params, specimen, tuple(design)) / sigma if design else np.empty(0)
        )

    info = information_from_forward(forward, x0, names, rank_rtol)
    return {**info, "design": design, "forward": forward, "lo": lo, "widths": widths, "x0": x0}


def normalized_jacobian(forward, x0):
    jac = np.zeros((len(forward(x0)), len(x0)))
    for i in range(len(x0)):
        step = np.zeros(len(x0))
        step[i] = 1.0e-4
        if step[i] <= x0[i] <= 1.0 - step[i]:
            jac[:, i] = (forward(x0 + step) - forward(x0 - step)) / (2 * step[i])
        else:  # Second-order inward derivative at a prior boundary.
            step[i] = 1.0e-4 if x0[i] < 0.5 else -1.0e-4
            jac[:, i] = (-3 * forward(x0) + 4 * forward(x0 + step) - forward(x0 + 2 * step)) / (2 * step[i])
    # The 1/h factor amplifies eigensolver noise. Resolve standardized slopes to 1e-7,
    # relative to the peak slope for a weak probe so a small overall signal retains its rank.
    scale = min(1.0, np.max(abs(jac), initial=0.0)) or 1.0
    return scale * np.round(jac / scale, 7)


def information_from_forward(forward, x0, names, rank_rtol=1e-2):
    jac = normalized_jacobian(forward, x0)
    _, s, vh = np.linalg.svd(jac, full_matrices=True)
    singular = np.zeros(len(names))
    singular[: len(s)] = s
    threshold = float(rank_rtol * singular.max(initial=0.0))
    rank = int(np.sum(singular > max(threshold, 1.0e-10)))
    # LAPACK can return any basis of the exact kernel. Project the best-resolved named axis
    # into that space at each step. This leaves all nonzero singular directions intact.
    numerical_rank = int(np.sum(s > np.finfo(float).eps * max(jac.shape) * s.max(initial=0.0)))
    kernel = vh[numerical_rank:]
    projector = kernel.T @ kernel
    for vector in kernel:
        pivot = np.argmax(np.round(np.diag(projector), 12))
        vector[:] = projector[:, pivot] / np.linalg.norm(projector[:, pivot])
        projector -= np.outer(vector, vector)
    for v in vh:
        if v[np.argmax(np.round(abs(v), 12))] < 0:
            v *= -1

    def direction(i):
        v = vh[i]
        return {
            "singular_value": float(singular[i]),
            "dominant_components": {
                names[j]: float(v[j])
                for j in np.argsort(-np.round(abs(v), 12), kind="stable")[:3]
                if abs(v[j]) > 1.0e-7
            },
            "coefficients": dict(zip(names, v.tolist())),
        }

    return {
        "rank": rank,
        "singular": singular,
        "threshold": threshold,
        "directions": [direction(i) for i in range(rank, len(names))],
        "identified": [direction(i) for i in range(rank)],
        "fisher": jac.T @ jac,
        "jacobian": jac,
    }


def _saltelli(forward, n, seed, n_base=64):
    """Trace-weighted multivariate Saltelli S1 and Jansen ST of whitened features."""
    a, b = np.hsplit(qmc.Sobol(2 * n, scramble=True, seed=seed).random_base2(int(np.log2(n_base))), 2)

    def run(rows):
        return np.array([forward(x) for x in rows])

    ya, yb = run(a), run(b)
    variance = np.var(np.vstack([ya, yb]), axis=0, ddof=1).sum()
    first, total = np.zeros(n), np.zeros(n)
    if variance > 1.0e-15:
        for i in range(n):
            ab = a.copy()
            ab[:, i] = b[:, i]
            delta = run(ab) - ya
            first[i] = np.mean(np.sum((yb - yb.mean(axis=0)) * delta, axis=1)) / variance
            total[i] = np.mean(np.sum(delta * delta, axis=1)) / (2 * variance)
    # Preserve raw finite-sample estimates as well as their projection onto the physical interval.
    st = np.clip(total, 0.0, 1.0)
    return (
        np.clip(first, 0.0, st),
        st,
        {"base_samples": n_base, "raw_s1": first.tolist(), "raw_st": total.tolist()},
    )


def _profiles(info):
    """Invert the conditional likelihood ratio, reoptimizing all other coordinates.

    These are design (Asimov) intervals at the nominated model. A prior-bound
    endpoint is explicitly marked censored. The box is the independent prior support.
    """
    x0, forward = info["x0"], info["forward"]
    y = forward(x0)
    cutoff = chi2.ppf(0.95, 1)
    intervals, status = [], []
    for i in range(len(x0)):
        other = np.arange(len(x0)) != i

        def objective(t):
            x = x0.copy()
            x[i] = t

            def resid(rest):
                x[other] = rest
                return forward(x) - y

            initial = resid(x0[other])
            # A feasible nuisance vector certifies inclusion; near the crossing minimize fully.
            norm = float(initial @ initial)
            if norm < 1.0e-12 or not other.any():
                return norm - cutoff
            fit = least_squares(
                resid,
                x0[other],
                bounds=(0.0, 1.0),
                method="dogbox",
                diff_step=2.0e-5,
                ftol=2.0e-6,
                xtol=2.0e-6,
                gtol=2.0e-6,
                max_nfev=100,
            )
            return float(fit.fun @ fit.fun) - cutoff

        limits = []
        for bound in (0.0, 1.0):
            x = x0.copy()
            x[i] = bound
            r = forward(x) - y
            if r @ r <= cutoff or objective(bound) <= 0:
                limits.append(bound)
            else:
                limits.append(brentq(objective, *sorted((x0[i], bound)), xtol=1.0e-4))
        intervals.append(tuple(float(info["lo"][i] + v * info["widths"][i]) for v in limits))
        status.append(
            (
                "prior_limited"
                if limits == [0.0, 1.0]
                else "lower_prior_bound"
                if limits[0] == 0.0
                else "upper_prior_bound"
                if limits[1] == 1.0
                else "two_sided"
            )
        )
    return intervals, status


def analyze_identifiability(
    model, level, specimen, nominal_params, observables, *, rank_rtol=1e-2, seed=2401
):
    if isinstance(level, str):
        level = model.levels[level]
    info = local_information(model, level, specimen, nominal_params, observables, rank_rtol=rank_rtol)
    names = level.free_parameter_names
    n = len(names)
    s = info["singular"]
    s1, st, sobol = (
        _saltelli(info["forward"], n, seed) if n and info["design"] else (np.zeros(n), np.zeros(n), {})
    )
    bounds, profiles = _profiles(info)
    profiles = [
        "flat" if status == "prior_limited" and st[i] < 1.0e-14 else status
        for i, status in enumerate(profiles)
    ]
    cov = np.linalg.inv(info["fisher"] + 12 * np.eye(n))  # moment-matched uniform prior in unit coordinates
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    condition = float(s[0] / s[-1]) if n and s[-1] > max(1.0e-10, s[0] * np.finfo(float).eps * n) else None
    diagnostics = {
        "fisher_information": info["fisher"].tolist(),
        "identifiable_combinations": info["identified"],
        "parameter_coordinates": "unit prior width",
        "feature_standard_errors": info["design"],
        "profile_status": dict(zip(names, profiles)),
        "profile_reference": "Nonlinear nominal-data likelihood, bounded nuisance refit; delta chi-square = 3.84146.",
        "sobol_estimator": sobol,
        "posterior_covariance": "Local Gaussian with independent prior variance 1/12 in unit coordinates.",
        "scope": "Single specimen, instrument fixed. The hierarchical fit estimates between-specimen effects and experimental nuisance separately.",
    }
    return IdentifiabilityReport(
        level.level_id,
        tuple(info["design"]),
        names,
        tuple(s.tolist()),
        condition,
        info["rank"],
        info["threshold"],
        info["directions"],
        dict(zip(names, s1.tolist())),
        dict(zip(names, st.tolist())),
        dict(zip(names, bounds)),
        corr.tolist(),
        diagnostics,
        info["rank"],
    )


def _pool_poles(y, noise, ids, strain, doping, *, identical):
    """Exact conditional Gaussian posterior, with marginal-likelihood log-energy discrepancy."""
    count = len(strain)
    z = (
        np.ones((len(y), 1))
        if identical
        else np.column_stack((np.ones(len(y)), doping[ids], np.eye(count)[ids]))
    )
    sd = np.array([0.6] if identical else [0.6, 1.0, *([0.18] * count)])
    response = y if identical else y - strain[ids]

    def solve(disc):
        var = noise**2 + disc**2
        prec = z.T @ (z / var[:, None]) + np.diag(sd**-2)
        chol = cho_factor(prec)
        cov = cho_solve(chol, np.eye(len(sd)))
        mu = cov @ (z.T @ (response / var))
        resid = response - z @ mu
        # Parameter-integrated Gaussian evidence via the determinant lemma.
        nll = (
            np.sum(resid**2 / var + np.log(2 * np.pi * var))
            + np.sum((mu / sd) ** 2)
            + 2 * np.log(np.diag(chol[0])).sum()
            + 2 * np.log(sd).sum()
        ) / 2
        return nll, mu, cov, resid

    fit = minimize_scalar(lambda x: solve(x)[0], bounds=(1.0e-5, 1.0), method="bounded")
    nll, mu, cov, resid = solve(fit.x)
    return float(fit.x), mu, cov, resid, float(nll)


def _fit_profile_nuisance(model, specimen, exchange_ratio, root):
    """Conditional OP intensity likelihood; one common scale retains inter-scan KH weights."""
    rows = _csv_rows("secno_op_fig2c.csv", root)
    conditions = _csv_rows("secno_op_scan_conditions.csv", root)
    q = np.array(
        [[r["h_fig2c_rlu"], r["h_fig2c_rlu"] if r["direction"] == "hh" else 0.0] for r in conditions]
    )
    axis = np.linspace(-0.11, 0.46, 115)
    pred = model.evaluate(
        "H0",
        {},
        specimen,
        q_points=q,
        alpha_deg=[r["alpha_deg"] for r in conditions],
        loss_ev=axis,
        channels=("dispersion_fig3e", "waterfall_fig2c"),
    )
    poles = pred["dispersion_fig3e"]["pole_mev"] * exchange_ratio
    weights = pred["waterfall_fig2c"]["kh_weight"]
    base = pred["waterfall_fig2c"]["intensity"]
    # Recover the oscillator strengths from the common H0 forward calculation.
    scans = []
    for i, c in enumerate(conditions):
        pairs = [
            (r["loss_mev"] / 1000, r["intensity_au"])
            for r in rows
            if r["direction"] == c["direction"]
            and r["h_fig2c_rlu"] == c["h_fig2c_rlu"]
            and 25 <= r["loss_mev"] <= 340
        ]
        x, y = np.array(pairs).T
        old = poles[i] / exchange_ratio
        ref = compute_dynamical_magnetic_rixs(
            axis,
            old,
            old / 2,
            temperature_k=specimen.temperature_k,
            instrument_fwhm_ev=specimen.instrument_fwhm_mev / 1000,
        )["convolved_intensity"]
        amp = base[i].max() / ref.max()
        scans.append((poles[i], amp, x, y))
    observed = np.concatenate([s[-1] for s in scans])
    initial_scale = observed.max() / base.max()

    def residuals(u):
        scale, res, gamma, b0, b1 = u
        resids = []
        for pole, amp, x, y in scans:
            dho = compute_dynamical_magnetic_rixs(
                axis,
                pole,
                pole * gamma,
                amplitude=amp * exchange_ratio,
                temperature_k=specimen.temperature_k,
                instrument_fwhm_ev=(specimen.instrument_fwhm_mev + res) / 1000,
            )
            pred = (
                initial_scale * np.exp(scale) * np.interp(x, axis, dho["convolved_intensity"])
                + b0
                + b1 * (x - 0.15)
            )
            resids.extend((pred - y) / (0.08 * observed.max() * np.sqrt(len(x))))
        return np.r_[
            resids, scale / 2, res / 5, (gamma - 0.5) / 0.3, b0 / (0.15 * observed.max()), b1 / observed.max()
        ]

    fit = least_squares(
        residuals,
        [0.0, 0.0, 0.5, 0.0, 0.0],
        bounds=([-6, -15, 0.15, -np.inf, -np.inf], [6, 15, 1.3, np.inf, np.inf]),
        jac="3-point",
        max_nfev=35,
    )
    # Keep the fitted coordinates to the precision of the nuisance solver's 1e-8 tolerances.
    scale, res, gamma, b0, b1 = np.round(fit.x, 8)
    return {
        "overall_scale": float(initial_scale * np.exp(scale)),
        "resolution_offset_mev": float(res),
        "linear_background": [float(b0), float(b1)],
        "gamma_over_w0": float(gamma),
        "fit_scan_count": len(weights),
        "status": "conditional_on_poles",
        "intensity_error_model": "8% of maximum intensity, equal total weight per scan; 5 meV resolution prior.",
    }


def fit_hierarchical_mpf_posterior(root=None, *, model=None, specimen_ids=FILMS, force_identical=False):
    """Fit shared log exchange, structural/doping contrasts and shrunk specimen offsets.

    The secondary Fig. 2c fit conditions on the pole posterior to avoid adding
    another independent vote for the same momentum series. Missing intensities
    leave the corresponding instrument parameters at their priors.
    """
    model = model or MPFForwardModel(root)
    catalog = secno_specimen_catalog()
    films = tuple(specimen_ids)
    if not films or len(set(films)) != len(films) or not set(films) <= set(FILMS):
        raise ValueError("Supply distinct observed specimen IDs")
    data = [r for r in load_secno_ccby_dispersions(model.root) if r["specimen_id"] in films]
    ids = np.array([films.index(r["specimen_id"]) for r in data])
    q = [[r["h_rlu"], r["h_rlu"] if r["direction"] == "hh" else 0.0] for r in data]
    measured = np.array([r["pole_mev"] for r in data])
    log_y = np.log(measured / model.poles("H0", {}, q))
    noise = np.array([r["pole_error_mev"] for r in data]) / measured
    strain = -7 * np.log([catalog[k].lattice_a_ang / 3.86 for k in films])
    doping = np.array([catalog[k].nominal_doping_p - 0.19 for k in films])
    disc, mu, cov, resid, nll = _pool_poles(log_y, noise, ids, strain, doping, identical=force_identical)
    _, _, _, control, control_nll = _pool_poles(log_y, noise, ids, strain, doping, identical=True)
    slope = 0.0 if force_identical else float(mu[1])
    delta = np.zeros(len(films)) if force_identical else mu[2:]
    trend = np.zeros(len(films)) if force_identical else strain + doping * slope
    unpooled = [
        float(np.average(log_y[ids == i] - mu[0] - trend[i], weights=1 / (noise[ids == i] ** 2 + disc**2)))
        for i in range(len(films))
    ]
    nuisance = {
        k: {
            "overall_scale": 1.0,
            "resolution_offset_mev": 0.0,
            "linear_background": [0.0, 0.0],
            "status": "prior_only",
        }
        for k in films
    }
    if "OP_SECNO" in films:
        i = films.index("OP_SECNO")
        nuisance["OP_SECNO"] = _fit_profile_nuisance(
            model, catalog["OP_SECNO"], np.exp(mu[0] + trend[i] + delta[i]), model.root
        )
    return {
        "specimen_ids": list(films),
        "theta_shared": {"log_exchange_ratio": float(mu[0]), "nominal_doping_slope": slope},
        "specimen_deltas": dict(zip(films, delta.tolist())),
        "structural_and_doping_offsets": dict(zip(films, trend.tolist())),
        "unpooled_deltas": dict(zip(films, unpooled)),
        "nuisance_parameters": nuisance,
        "sigma_disc": disc,
        "discrepancy_unit": "log pole energy",
        "conditional_posterior_covariance": cov.tolist(),
        "covariance_order": ["log_exchange_ratio"]
        if force_identical
        else ["log_exchange_ratio", "nominal_doping_slope", *films],
        "partial_pooling_sd": 0.18,
        "marginal_nll": nll,
        "force_identical": force_identical,
        "negative_control": {
            "pooled_log_rmse": float(np.sqrt(np.mean(control**2))),
            "hierarchical_log_rmse": float(np.sqrt(np.mean(resid**2))),
            "forced_identical_marginal_nll": control_nll,
        },
        "scope": "Retrospective target-calibrated decomposition. No posterior estimate from this fit enters a blind prediction.",
    }
