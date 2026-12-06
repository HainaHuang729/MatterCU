"""Predeclared, scan-grouped MPF transfers on published SECNO plotting tables."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from mattercu.contracts.mpf import (
    CrossExperimentTransferResult,
    MPFParetoPoint,
    MPFStudyReport,
    NestedPhysicsLevelSpec,
)
from mattercu.rixs.secno_closure import compute_dynamical_magnetic_rixs
from .dataset import (
    FILMS,
    _csv_rows,
    _inventory,
    audit_source_data_directory,
    default_input_tiers,
    enforce_tier_anti_leakage,
    load_secno_ccby_dispersions,
    load_secno_ccby_rixs_fig1f,
    load_secno_ccby_xas,
    secno_lineage_manifest,
    secno_specimen_catalog,
)
from .hierarchy import MPFForwardModel, peak_position, xas_branching_ratio, xas_features
from .identifiability import (
    analyze_identifiability,
    fit_hierarchical_mpf_posterior,
    information_from_forward,
    normalized_jacobian,
)

# Issue 24's frozen tolerances: pole fit uncertainty, resolved dd scale, width and shape agreement.
PREDECLARED_ACCURACY_THRESHOLDS = MappingProxyType(
    dict(pole_mae_mev=12.0, dd_peak_abs_err_ev=0.12, linewidth_mae_mev=25.0, rel_intensity_cos=0.85)
)
XAS_SIGMA = {"xas_l3_l2_ratio": 0.15, "xas_satellite_to_main_ratio": 0.06, "xas_pre_edge_weight": 0.03}
PROBE_DESIGN = {"zb_pole_mev": 35.0, **XAS_SIGMA}
_OUTER = ("OP_RIXS", "OP_to_OD", "leave_PSNO_out")


def _xas_probe(rows):
    def trace(panel):
        return np.array([(r["incident_energy_ev"], r["intensity_au"]) for r in rows if r["panel"] == panel]).T

    x, y = trace("Figure1c")
    edge = peak_position(x, y, 845.0, 851.0)

    ratio = xas_branching_ratio(x, y, edge)
    x, y = trace("Figure1d")
    edge_d = peak_position(x, y, 846.5, 849.5)
    features = xas_features(x, y, edge_d)
    return (edge + edge_d) / 2, {"xas_l3_l2_ratio": float(ratio), **features}


def _width(x, y):
    """Observed, resolution-broadened FWHM on measured bins, with 8 meV smoothing."""
    grid = np.arange(np.ceil(x[0]), np.floor(x[-1]) + 1.0)
    signal = gaussian_filter1d(np.interp(grid, x, y), 8.0, mode="nearest")
    region = np.flatnonzero((grid >= 25) & (grid <= 270))
    peak = region[np.argmax(signal[region])]
    half = signal[peak] / 2
    left = np.flatnonzero(signal[:peak] < half)
    right = np.flatnonzero(signal[peak + 1 :] < half)
    if not len(left) or not len(right):
        return None
    i, j = left[-1], peak + right[0] + 1
    return float(
        np.interp(half, signal[j - 1 : j + 1][::-1], grid[j - 1 : j + 1][::-1])
        - np.interp(half, signal[i : i + 2], grid[i : i + 2])
    )


def _cos(a, b):
    return float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))


class _Targets:
    """The fitter receives only blocks selected by registered input IDs."""

    def __init__(self, root):
        tables = load_secno_ccby_dispersions(root)
        self.poles = {}
        for film in FILMS:
            rows = [r for r in tables if r["specimen_id"] == film]
            self.poles[film] = (
                np.array([(r["h_rlu"], r["h_rlu"] if r["direction"] == "hh" else 0.0) for r in rows]),
                np.array([r["pole_mev"] for r in rows]),
                np.array([r["pole_error_mev"] for r in rows]),
            )
        resonant = load_secno_ccby_rixs_fig1f(root)
        self.loss, self.intensity = np.array([(r["loss_ev"], r["intensity_au"]) for r in resonant]).T
        self.dd = peak_position(self.loss, self.intensity, 1.0, 2.4)
        conditions = _csv_rows("secno_op_scan_conditions.csv", root)
        spectra = _csv_rows("secno_op_fig2c.csv", root)
        self.profiles = []
        self.q = []
        self.angles = []
        self.widths = []
        for c in conditions:
            x, y = np.array(
                [
                    (r["loss_mev"], r["intensity_au"])
                    for r in spectra
                    if r["direction"] == c["direction"] and r["h_fig2c_rlu"] == c["h_fig2c_rlu"]
                ]
            ).T
            self.profiles.append((x, y))
            self.widths.append(_width(x, y))
            h = c["h_fig2c_rlu"]
            self.q.append((h, h if c["direction"] == "hh" else 0.0))
            self.angles.append(c["alpha_deg"])
        self.q = np.array(self.q)
        self.xas = _xas_probe(load_secno_ccby_xas(root))
        self.lu = _inventory(root)["paper_summaries"]["lu_bandwidth"]["bandwidth_mev"]

    def fit_blocks(self, inputs):
        blocks = {}
        for obs in inputs:
            if obs.startswith("fig3e_"):
                film = obs.removeprefix("fig3e_")
                blocks[obs] = (film, *self.poles[film])
            elif obs == "fig1f_rixs":
                blocks[obs] = self.dd
            elif obs == "fig2c":
                # A width descriptor for each direction at a predeclared q, with both half-height crossings.
                blocks[obs] = [
                    (q, w)
                    for q, w in zip(self.q, self.widths)
                    if w is not None and tuple(q) in ((0.35, 0.0), (0.25, 0.25))
                ]
            elif obs == "fig1c_xas":
                blocks[obs] = self.xas[1]["xas_l3_l2_ratio"]
            elif obs == "fig1d_xas":
                blocks[obs] = {
                    k: self.xas[1][k] for k in ("xas_satellite_to_main_ratio", "xas_pre_edge_weight")
                }
            elif obs == "lu_bandwidth":
                blocks[obs] = self.lu
        return blocks


@dataclass
class _Calibration:
    model: MPFForwardModel
    level: NestedPhysicsLevelSpec
    catalog: dict
    x: np.ndarray
    lo: np.ndarray
    widths: np.ndarray
    edge_offset: float
    information: dict
    covariance: np.ndarray

    def params(self, film, x=None):
        # Fit family coordinates at the OP reference, then transport the hopping with lattice spacing.
        coords = self.lo + (self.x if x is None else x) * self.widths
        return _film_params(self.level, self.catalog[film], coords)

    def predict_poles(self, film, q, x=None):
        return self.model.poles(self.level.level_id, self.params(film, x), q)


def _film_params(level, specimen, coords):
    values = {}
    strain = (3.86 / specimen.lattice_a_ang) ** 3.5
    for k, v in zip(level.free_parameter_names, coords):
        value = v * strain if k in ("t1_ev", "t2_ev") else v
        values[k] = float(np.clip(value, *level.parameter_bounds[k]))
    return values


def _calibrate(model, level, catalog, blocks, edge_offset, ridge=1.0):
    names = level.free_parameter_names
    lo = np.array([level.parameter_bounds[k][0] for k in names])
    widths = np.array([level.parameter_bounds[k][1] - level.parameter_bounds[k][0] for k in names])
    nominal = model.nominal_params(level.level_id, catalog["OP_SECNO"])
    x0 = (np.array([nominal[k] for k in names]) - lo) / widths
    op, lu = catalog["OP_SECNO"], catalog["Lu2021_NdNiO2"]

    op_momentum_products = 1 + int(bool(blocks.get("fig2c")) and "fig3e_OP_SECNO" in blocks)

    def data_residual(x):
        coords = lo + x * widths
        p = _film_params(level, op, coords)

        def feature(keys):
            return model.features(level.level_id, p, op, keys, edge_offset_ev=edge_offset)

        pieces = []
        for obs, block in blocks.items():
            if obs == "lu_bandwidth":
                val = model.poles(level.level_id, _film_params(level, lu, coords), [[0.5, 0.0]])[0]
                pieces.append([(val - block) / PROBE_DESIGN["zb_pole_mev"]])
            elif obs.startswith("fig3e_"):
                film, q, y, err = block
                pred = model.poles(level.level_id, _film_params(level, catalog[film], coords), q)
                # Each magnetic series is one group; within it retain the reported relative precisions.
                products = op_momentum_products if film == "OP_SECNO" else 1
                pieces.append((pred - y) / (err * np.sqrt(products * len(y))))
            elif obs == "fig1c_xas":
                pieces.append(
                    (feature(("xas_l3_l2_ratio",)) - block) / XAS_SIGMA["xas_l3_l2_ratio"] / np.sqrt(3)
                )
            elif obs == "fig1d_xas":
                pieces.append(
                    (feature(tuple(block)) - list(block.values()))
                    / (np.array([XAS_SIGMA[k] for k in block]) * np.sqrt(3))
                )
            elif obs == "fig1f_rixs":
                pieces.append((feature(("dd_peak_ev",)) - block) / 0.12)
            elif obs == "fig2c":
                axis = np.linspace(-0.12, 0.55, 170)
                for q, w in block:
                    pole = model.poles(level.level_id, p, [q])[0]
                    line = compute_dynamical_magnetic_rixs(
                        axis,
                        pole,
                        pole * p.get("gamma_over_w0", 0.5),
                        temperature_k=op.temperature_k,
                        instrument_fwhm_ev=op.instrument_fwhm_mev / 1000,
                    )["convolved_intensity"]
                    predicted_width = _width(axis * 1000, line)
                    pieces.append(
                        [
                            ((predicted_width if predicted_width is not None else np.ptp(axis) * 1000) - w)
                            / (25.0 * np.sqrt(op_momentum_products * len(block)))
                        ]
                    )
        return np.concatenate(pieces) if pieces else np.empty(0)

    if len(names) and blocks:
        prior_scale = np.sqrt(12 * ridge)
        fit = least_squares(
            lambda x: np.r_[data_residual(x), prior_scale * (x - x0)],
            x0,
            jac=lambda x: np.vstack((normalized_jacobian(data_residual, x), prior_scale * np.eye(len(x)))),
            bounds=(0.0, 1.0),
            ftol=2.0e-6,
            xtol=2.0e-6,
            gtol=2.0e-6,
            max_nfev=70,
        )
        # Resolve changes below the solver tolerance while preserving unfitted prior coordinates exactly.
        x = np.clip(x0 + np.round(fit.x - x0, 8), 0, 1)
    else:
        x = x0
    info = information_from_forward(data_residual, x, names)
    cov = np.linalg.inv(info["fisher"] + 12 * ridge * np.eye(len(names)))
    return _Calibration(model, level, catalog, x, lo, widths, edge_offset, info, cov)


def _nested_ridge(model, level, catalog, donors, tier, manifest, targets, base_inputs, outer_targets, offset):
    """Select prior precision on inner donor-group folds only when two donors are available."""
    if len(donors) < 2 or not level.free_parameter_names:
        return 1.0, {}
    scores = {}
    for ridge in (0.5, 1.0, 2.0):
        errors = []
        for valid in donors:
            inputs = base_inputs + tuple(f"fig3e_{s}" for s in donors if s != valid)
            valid_id = f"fig3e_{valid}"
            enforce_tier_anti_leakage(tier, inputs, (*outer_targets, valid_id), manifest)
            fit = _calibrate(model, level, catalog, targets.fit_blocks(inputs), offset, ridge)
            q, y, _ = targets.poles[valid]
            errors.append(float(np.mean(abs(fit.predict_poles(valid, q) - y))))
        scores[str(ridge)] = float(np.mean(errors))
    return min((0.5, 1.0, 2.0), key=lambda r: (scores[str(r)], abs(r - 1))), scores


def _score(fit, film, targets):
    q, y, err = targets.poles[film]
    specimen = fit.catalog[film]
    level = fit.level.level_id
    p = fit.params(film)
    pred = fit.model.evaluate(level, p, specimen, channels=("dispersion_fig3e",), q_points=q)[
        "dispersion_fig3e"
    ]["pole_mev"]
    residual = pred - y
    jac = normalized_jacobian(lambda x: fit.predict_poles(film, q, x), fit.x)
    var = err**2 + np.einsum("ij,jk,ik->i", jac, fit.covariance, jac)
    nll = float(np.mean(0.5 * (np.log(2 * np.pi * var) + residual**2 / var)))
    coverage = float(np.mean(abs(residual) <= 1.959964 * np.sqrt(var)))
    errors = {"pole_mae_mev": float(np.mean(abs(residual)))}
    if film == "OP_SECNO":
        r = fit.model.evaluate(
            level,
            p,
            specimen,
            channels=("high_energy_rixs", "waterfall_fig2c"),
            edge_offset_ev=fit.edge_offset,
            q_points=targets.q,
            alpha_deg=targets.angles,
            loss_ev=np.arange(-0.2, max(0.8, 4 * np.max(pred) / 1000), 0.0025),
        )
        high = r["high_energy_rixs"]
        sel = (targets.loss >= 0.35) & (targets.loss <= 4.0)
        high_cos = _cos(
            targets.intensity[sel], np.interp(targets.loss[sel], high["loss_ev"], high["spectrum"])
        )
        block = r["waterfall_fig2c"]
        a, b, width_errors = [], [], []
        for i, (x, y) in enumerate(targets.profiles):
            yp = np.interp(x, block["loss_ev"] * 1000, block["intensity"][i])
            sel = (x >= 25) & (x <= 340)
            # Energy-bin integration weights keep unequal point spacing from changing the cosine.
            wt = np.sqrt(np.gradient(x[sel]))
            a.extend(y[sel] * wt)
            b.extend(yp[sel] * wt)
            w = _width(block["loss_ev"] * 1000, block["intensity"][i])
            if w is not None and targets.widths[i] is not None:
                width_errors.append(abs(w - targets.widths[i]))
        water_cos = _cos(a, b)
        errors.update(
            dd_peak_abs_err_ev=abs(high["dd_peak_ev"] - targets.dd),
            high_energy_rixs_cos=high_cos,
            waterfall_cos=water_cos,
            rel_intensity_cos=min(water_cos, high_cos),
            linewidth_scans=float(len(width_errors)),
            linewidth_observed_scans=float(sum(w is not None for w in targets.widths)),
        )
        if width_errors:
            errors["linewidth_mae_mev"] = float(np.mean(width_errors))
    return errors, nll, coverage


def _adequate(film, errors):
    limits = PREDECLARED_ACCURACY_THRESHOLDS
    required = limits if film == "OP_SECNO" else ("pole_mae_mev",)
    if film == "OP_SECNO" and errors["linewidth_scans"] != errors["linewidth_observed_scans"]:
        return False
    return all(
        k in errors and (errors[k] >= limits[k] if k == "rel_intensity_cos" else errors[k] <= limits[k])
        for k in required
    )


def _group_error(film, errors):
    lim = PREDECLARED_ACCURACY_THRESHOLDS
    pole = errors["pole_mae_mev"] / lim["pole_mae_mev"]
    if film != "OP_SECNO":
        return pole
    magnetic = max(
        pole,
        errors["linewidth_mae_mev"] / lim["linewidth_mae_mev"],
        (1 - errors["waterfall_cos"]) / (1 - lim["rel_intensity_cos"]),
    )
    resonant = max(
        errors["dd_peak_abs_err_ev"] / lim["dd_peak_abs_err_ev"],
        (1 - errors["high_energy_rixs_cos"]) / (1 - lim["rel_intensity_cos"]),
    )
    return (magnetic + resonant) / 2


def pareto_ranks(points):
    """Peel nondominated fronts, minimizing all four coordinates, including measurement cost."""
    metrics = np.array(
        [
            (p.effective_rank, p.independent_measurement_cost, p.computational_cost, p.out_of_group_error)
            for p in points
        ]
    )
    remaining = list(range(len(points)))
    ranks = {}
    while remaining:
        front = [
            i
            for i in remaining
            if not any(
                np.all(metrics[j] <= metrics[i]) and np.any(metrics[j] < metrics[i]) for j in remaining
            )
        ]
        rank = 1 + max(ranks.values(), default=0)
        ranks.update((i, rank) for i in front)
        remaining = [i for i in remaining if i not in front]
    return tuple(replace(p, pareto_rank=ranks[i]) for i, p in enumerate(points))


def run_mpf_cross_experiment_study(root=None, seed=2401):
    audit = audit_source_data_directory(root=root)
    model = MPFForwardModel(root)
    tiers = default_input_tiers()
    levels = tuple(model.levels.values())
    manifest = secno_lineage_manifest(root)
    catalog = secno_specimen_catalog()
    targets = _Targets(model.root)
    reports, points, ident = [], [], []
    ablation, fold_fits = {}, {}
    for level in levels:
        lid = level.level_id
        p = model.nominal_params(lid, catalog["OP_SECNO"])
        ident.append(analyze_identifiability(model, level, catalog["OP_SECNO"], p, PROBE_DESIGN, seed=seed))
        ablation[lid] = {}
        for ti, tier in enumerate(tiers):
            base = (
                "op_dft",
                "parent_dft",
                *(("lu_bandwidth",) if ti >= 1 else ()),
                *(("fig1c_xas", "fig1d_xas") if ti >= 2 else ()),
            )
            group_errors, costs, ranks, adequate = [], [], [], []
            tasks = list(zip(_OUTER, FILMS))
            if ti == 3:
                tasks.append(("target_calibrated_reconstruction", "OP_SECNO"))
            fits = {}
            for task, film in tasks:
                reconstruct = task == "target_calibrated_reconstruction"
                scored = (f"fig3e_{film}", *(("fig2c", "fig1f_rixs") if film == "OP_SECNO" else ()))
                held = () if reconstruct else scored
                donors = ()
                if ti == 3:
                    donors = (
                        (film,)
                        if reconstruct
                        else {
                            "OP_SECNO": ("OD_SECNO", "PSNO_OP"),
                            "OD_SECNO": ("OP_SECNO",),
                            "PSNO_OP": ("OP_SECNO", "OD_SECNO"),
                        }[film]
                    )
                conditions = tuple(
                    f"conditions_{s}" for s in sorted({film, *donors, *(("OP_SECNO",) if ti >= 2 else ())})
                )
                inputs = (
                    *conditions,
                    *base,
                    *(f"fig3e_{s}" for s in donors),
                    *(("fig2c", "fig1f_rixs") if "OP_SECNO" in donors else ()),
                )
                enforce_tier_anti_leakage(tier, inputs, held, manifest)
                offset = targets.xas[0] - model.edge.atomic_edge_energy_ev if "fig1c_xas" in inputs else 0.0
                ridge, inner = _nested_ridge(
                    model, level, catalog, donors, tier, manifest, targets, base, held, offset
                )
                fit_key = (donors, ridge)
                if fit_key not in fits:
                    fits[fit_key] = _calibrate(
                        model, level, catalog, targets.fit_blocks(inputs), offset, ridge
                    )
                fit = fits[fit_key]
                errors, nll, coverage = _score(fit, film, targets)
                ok = _adequate(film, errors)
                groups = tuple(sorted({manifest[obs].correlated_scan_group for obs in held}))
                flags = []
                if film == "OD_SECNO":
                    flags.append("OP_electronic_archive_transferred_to_overdoped_film")
                if film == "PSNO_OP":
                    flags.extend(("rare_earth_substitution", "different_substrate_and_instrument"))
                if ti >= 1:
                    flags.append("undoped_Nd_bandwidth_prior_transferred")
                result = CrossExperimentTransferResult(
                    f"{tier.tier_id[0]}_{lid}_{task}",
                    tier.tier_id,
                    lid,
                    f"{film} "
                    + (
                        "in-sample RIXS reconstruction"
                        if reconstruct
                        else "held-out RIXS"
                        if film == "OP_SECNO"
                        else "held-out Fig. 3e poles"
                    ),
                    "published_paper_data",
                    tier.is_blind_prediction,
                    groups,
                    errors,
                    nll,
                    coverage,
                    tuple(flags),
                    ok,
                    None if ok else "predeclared_channel_threshold_failed",
                    inputs,
                    held,
                    scored,
                )
                reports.append(result)
                fold_fits[result.experiment_id] = {
                    "family_coordinates": fit.params("OP_SECNO"),
                    "target_coordinates": fit.params(film),
                    "energy_zero_offset_ev": offset,
                    "rank": fit.information["rank"],
                    "prior_precision_multiplier": ridge,
                    "inner_group_pole_mae_mev": inner,
                }
                if not reconstruct:
                    adequate.append(ok)
                    group_errors.append(_group_error(film, errors))
                    costs.append(len({manifest[k].correlated_scan_group for k in inputs} - {""}))
                    ranks.append(fit.information["rank"])
                if task == "OP_RIXS":
                    ablation[lid][tier.tier_id[0]] = {
                        "rank": fit.information["rank"],
                        "identifiable_combinations": fit.information["identified"],
                        "pole_mae_mev": errors["pole_mae_mev"],
                        "dd_peak_abs_err_ev": errors["dd_peak_abs_err_ev"],
                        "relative_intensity_cosine": errors["rel_intensity_cos"],
                        "edge_offset_ev": offset,
                    }
            points.append(
                MPFParetoPoint(
                    f"{tier.tier_id[0]}_{lid}",
                    tier.tier_id,
                    lid,
                    len(level.free_parameter_names),
                    max(ranks),
                    float(np.mean(costs)) * level.independent_measurement_cost_weight,
                    level.computational_cost_weight,
                    float(np.mean(group_errors)),
                    0,
                    all(adequate),
                    "blind_prediction" if ti < 3 else "target_calibrated_reconstruction",
                )
            )
    pareto = pareto_ranks(points)
    tier_a = (
        "adequate_blind_model_found_under_tier_a"
        if any(p.is_adequate for p in pareto if p.tier_id == tiers[0].tier_id)
        else "no_adequate_blind_model_found_under_tier_a"
    )
    # AAC candidates are ordered by global total sensitivity of the richest prospective probe design.
    priority = tuple(sorted(ident[-1].parameter_names, key=lambda k: -ident[-1].sobol_st[k]))
    return MPFStudyReport(
        catalog,
        manifest,
        tiers,
        levels,
        tuple(reports),
        pareto,
        tuple(ident),
        ablation,
        fit_hierarchical_mpf_posterior(model=model),
        dict(PREDECLARED_ACCURACY_THRESHOLDS),
        tier_a,
        priority,
        {
            "issue": 22,
            "charge_transfer": "Windowed intensity and onset are proxies. Sub-eV intensity includes all local transitions.",
            "rare_earth": "Two archived hopping amplitudes constrain a diagonal R-bath approximation.",
            "self_energy": "Two orbital shifts and a causal auxiliary pole approximate dynamical self-energy.",
            "magnetic": "The DHO omits explicit phonon and particle-hole continua.",
            "transport": "Fig. 1a onset near 35 K is a separate transport task with no predicted Tc.",
        },
        {
            "outer_tasks": list(_OUTER),
            "fold_fits": fold_fits,
            "aac_issue": 23,
            "source_csv_hashes": {k: v["sha256"] for k, v in audit["bundled_csvs"].items()},
            "fit_scope": "A uses archived parameters. B fits the approximate 200 meV Nd bandwidth with a 35 meV cross-material scale. C adds only OP XAS, including its independent beam energy zero. OD and PSNO have no bundled XAS.",
            "nuisance": "Only C and D register the absolute atomic edge to the observed XAS peak. The RIXS incident setting is 847.8 eV.",
            "outer_score": "Three equally weighted destination folds. OP averages two scan groups, with the worst threshold-normalized loss within each group. OD and PSNO supply pole targets only.",
            "linewidth": "Convolved Fig. 2c FWHM after 8 meV smoothing; linewidth_scans counts paired resolved widths.",
            "likelihood": "Mean Gaussian pole NLL and pointwise coverage use the Fig. 3e fit errors and training-only Laplace parameter covariance. No detector-level likelihood is available.",
            "rank": "Pareto uses the maximum training-probe rank across outer folds. Independent measurements count distinct scan groups; D in-sample scores do not enter the frontier.",
            "identifiability": "Full SVD/Sobol/profile reports use a prospective OP bandwidth plus XAS design at nominal coordinates. Ablations use only actual tier inputs at fitted coordinates.",
        },
        int(seed),
    )
