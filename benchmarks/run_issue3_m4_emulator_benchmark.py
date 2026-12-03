"""Regenerate the Issue #3 M4 benchmark from native bilayer Hamiltonians.

The acquisition protocol is fixed before querying the high solver on the test set.
The resulting JSON contains the designs, training choices and figure source data.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache, partial
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
if __name__ == "__main__":
    for variable in THREAD_ENV:
        os.environ[variable] = "1"
    os.environ["MPLBACKEND"] = "Agg"

import numpy as np
from scipy.linalg import eigvalsh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from mattercu.contracts import ValidatedModelRecord
from mattercu.contracts.hashing import canonical_hash, file_hash

from nickelsim.rixs.bilayer_embedding import BilayerEmbeddingConfig, BilayerEmbeddingModel
from nickelsim.rixs.schur_embedding import FeshbachSchurSolver
from nickelsim.rixs.spectrometer import RIXSGeometry
from nickelsim.rixs.emulator import (
    FidelitySpec, MultiFidelityRIXSEmulator, ParameterBounds, SplitIsolationContract,
    generate_qmc_design, run_closed_loop_verification, select_active_learning_batch,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
NAMES = ("ten_dq_ev", "t_perp_ev", "v_planar_bath_ev", "delta_planar_ev")
LOSS_EV = np.linspace(1.0, 2.5, 151)
INCIDENT_EV = np.array([854.5])
MIN_SEPARATION = 0.10
FWHM_EV = 0.12
TEMPERATURE_K = 20.0
NATIVE_WORKERS = 3
GEOMETRY = RIXSGeometry(omega_in_ev=854.5, two_theta_deg=150.0, theta_deg=65.0)
PEAK_WINDOW = (float(LOSS_EV[0]), float(LOSS_EV[-1]))
MODEL_KINDS = {"high": "bilayer_ni2o_embedded", "medium": "bilayer_ni2o_minimal"}
MODEL_SETTINGS = dict(n_components=6, hidden_width=12, n_blocks=1, max_iter=100, seed=42,
                      local_k=24, min_separation=MIN_SEPARATION)
SEEDS = dict(initial=42, calibration=43, pool=44, test=45, random=46)


@lru_cache(maxsize=1)
def make_problem() -> tuple[ParameterBounds, FidelitySpec, FidelitySpec]:
    """Return the parameter box, embedded high tier and minimal medium tier."""
    bounds = ParameterBounds(NAMES, np.array([1.1, 0.48, 0.88, 2.7]), np.array([1.5, 0.82, 1.12, 3.3]))
    def spec(tier: Literal["medium", "high"]) -> FidelitySpec:
        return FidelitySpec(tier=tier, model_kind=MODEL_KINDS[tier], supported_channels=("bilayer_dd_ct",),
                            eloss_ev=LOSS_EV, ominc_ev=INCIDENT_EV, provenance="native_solver_simulation",
                            purpose="synthetic_benchmark")
    source = ROOT/"src"/"mattercu"/"quantum"
    high = replace(spec("high"), material="M4 synthetic bilayer", domain="M4 numerical benchmark",
                   model_hash=canonical_hash([file_hash(source/name) for name in
                       ("bilayer_embedding.py", "cluster_multiplet.py", "schur_embedding.py")]),
                   input_hash=canonical_hash([asdict(BilayerEmbeddingConfig(max_bath_holes=1)), TEMPERATURE_K,
                                              FWHM_EV, asdict(GEOMETRY), NAMES]),
                   observable_definition="20 K intrinsic pi-in, mean pi/sigma-out, 0.12 eV FWHM")
    # These extra numerical probes are outside the AL, calibration and scored test designs.
    # The one-parameter regression fixes the other three native coordinates at (1.3, .38, 3).
    ranges = (("ten_dq_ev", 1.1, 1.5), ("t_perp_ev", .48, .92), ("v_planar_bath_ev", .38, 1.25),
              ("delta_planar_ev", 2.7, 3.3))
    records = (_reference_record(high, [1.273, .6341, 1.013, 2.979], ranges),
               _reference_record(high, [1.3, .6341, .38, 3.], (ranges[1],)))
    return bounds, replace(high, validated_records=records), spec("medium")


def _native_model(x, tier, dense):
    config = BilayerEmbeddingConfig(model_type=MODEL_KINDS[tier], max_bath_holes=1,
                                    provenance="native_solver_simulation", **dict(zip(NAMES, x, strict=True)))
    model = BilayerEmbeddingModel(config)
    solver = model
    if tier == "high" and not dense:
        # A weakly coupled bath can give ARPACK nearly degenerate lowest levels.
        # Only the lowest eigenvalue of each exact connected block is needed for the edge.
        intermediate = csr_matrix(model.H_inter)
        n_blocks, labels = connected_components(intermediate.astype(bool), directed=False)
        blocks = (np.flatnonzero(labels == i) for i in range(n_blocks))
        ground = min(eigvalsh(model.H_inter[np.ix_(idx, idx)], subset_by_index=(0, 0),
                              check_finite=False)[0] for idx in blocks)
        solver = FeshbachSchurSolver(model.H_init, intermediate, model.D_abs,
                                     config.edge_energy_ev, config.gamma_ev,
                                     e_inter_ground=float(ground),
                                     initial_eigensystem=(model.evals_init_ev, model.evecs_init))
    return model, solver


def _cut(solver):
    return solver.compute_rixs_2d(INCIDENT_EV, LOSS_EV, GEOMETRY.polarization_in("pi"),
                                  [GEOMETRY.polarization_out(pol) for pol in ("pi", "sigma")],
                                  intrinsic_fwhm_ev=FWHM_EV, temperature_k=TEMPERATURE_K)[0]


def native_spectrum(x: np.ndarray, tier: Literal["high", "medium"] = "high", *,
                    dense: bool = False) -> np.ndarray:
    """Calculate one native thermal pi-in cut, averaging outgoing pi and sigma."""
    return _cut(_native_model(x, tier, dense)[1])


def _reference_record(spec, point, ranges):
    """Check the actual synthetic Schur solver against independent FP64 dense ED."""
    model, solver = _native_model(point, "high", False)
    dense, schur = _cut(model), _cut(solver)
    states = model.evecs_init
    eigen = np.max(np.linalg.norm(model.H_init @ states-states*model._initial_ed[0], axis=0))
    rhs = np.tensordot(GEOMETRY.polarization_in("pi"), model.D_abs, axes=1) @ states[:, :1]
    z = complex(INCIDENT_EV[0], model.gamma_ev)
    phi = solver._response(rhs, np.eye(len(rhs)), "exact", 0)(z)[0]
    residual = np.linalg.norm((z-solver.e_inter_shift)*phi-model.H_inter @ phi-rhs)/np.linalg.norm(rhs)
    data = dict(model_hash=spec.model_hash, input_hash=spec.input_hash, material=spec.material,
                channel="bilayer_dd_ct", domain=spec.domain, observable_definition=spec.observable_key,
                purpose=spec.purpose, fit_group="M4 QMC design", validation_group=canonical_hash(point),
                validation_count=1, parameter_bounds=ranges, probe=point, dense_spectrum_hash=canonical_hash(dense),
                dense_schur_max_error=float(np.max(abs(dense-schur))), eigen_residual=float(eigen),
                shifted_residual=float(residual), converged=bool(eigen <= 1e-10 and residual <= 1e-8),
                validation_passed=bool(np.allclose(dense, schur, rtol=1e-9, atol=1e-10)))
    payload = json.dumps(data, sort_keys=True)
    return ValidatedModelRecord.from_evidence(payload, hashlib.sha256(payload.encode()).hexdigest())


def _batch(points: np.ndarray, tier: Literal["high", "medium"]) -> np.ndarray:
    with ThreadPoolExecutor(max_workers=NATIVE_WORKERS) as workers:
        return np.stack(list(workers.map(partial(native_spectrum, tier=tier), points)))


def _design(bounds: ParameterBounds) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    initial = generate_qmc_design(bounds, 8, "sobol", SEEDS["initial"])
    cal = generate_qmc_design(bounds, 6, "lhs", SEEDS["calibration"])
    pool = generate_qmc_design(bounds, 12, "lhs", SEEDS["pool"])
    proposed = generate_qmc_design(bounds, 32, "sobol", SEEDS["test"])
    # In these projected e_g bilayers 10Dq acts only on omitted t2g states.
    # Enforce separation even after removing that inactive coordinate.
    available = bounds.normalize(np.vstack([initial, cal, pool]))[:, 1:]
    distances = cdist(bounds.normalize(proposed)[:, 1:], available).min(axis=1)
    test = proposed[distances >= MIN_SEPARATION][:6]
    if len(test) != 6:
        raise ValueError("Insufficient isolated QMC holdout points")
    return initial, cal, pool, test


def _archive_native(
    storage: dict[tuple[float, ...], np.ndarray], tier: Literal["medium", "high"],
) -> Callable[[np.ndarray], np.ndarray]:
    """Retain fresh verification solves for post-training scoring of each round."""
    def solve(point: np.ndarray) -> np.ndarray:
        spectrum = native_spectrum(point, tier=tier)
        storage[tuple(point)] = spectrum
        return spectrum
    return solve


def run_benchmark() -> dict[str, Any]:
    """Fit fixed-budget baselines and two acquisition rounds before holdout evaluation."""
    from nickelsim.rixs.emulator import _spectral_metrics

    bounds, high, base = make_problem()
    x0, xcal, pool, xtest = _design(bounds)
    isolation = SplitIsolationContract(bounds, min_separation=MIN_SEPARATION)
    pool_isolation = isolation.validate(np.vstack([x0, pool]), xcal, xtest)
    candidates = np.concatenate([x0, pool])
    medium = _batch(candidates, "medium")
    medium_cal = _batch(xcal, "medium")
    high_cal = _batch(xcal, "high")
    known = dict(enumerate(_batch(x0, "high")))
    active = list(range(len(x0)))
    random = active.copy()
    random_order = np.random.Generator(np.random.Philox(SEEDS["random"])).permutation(len(pool)) + len(x0)
    rounds = []
    for round_index in range(3):
        missing = sorted(set(active + random).difference(known))
        if missing:
            known.update(zip(missing, _batch(candidates[missing], "high"), strict=True))

        def fit(ids: list[int], paired: bool) -> MultiFidelityRIXSEmulator:
            model = MultiFidelityRIXSEmulator(bounds, high, base if paired else None, **MODEL_SETTINGS)
            model.fit(candidates[ids], np.stack([known[i] for i in ids]), medium[ids] if paired else None,
                      X_cal=xcal, Y_high_cal=high_cal, Y_base_cal=medium_cal if paired else None)
            return model

        multi, single = fit(active, True), fit(active, False)
        random_model = fit(random, True) if round_index else multi
        rounds.append((active.copy(), random.copy(), multi, single, random_model))
        if round_index < 2:
            picked = select_active_learning_batch(
                multi, pool, medium[len(x0):], batch_size=2, energy_window=PEAK_WINDOW,
                sensitivity_weights=np.array([0., 1., 1., 1.]),
            )
            active.extend((len(x0) + picked).tolist())
            random.extend(random_order[2 * round_index:2 * round_index + 2].tolist())

    # Neither high holdout draws nor the evaluation-only landmark enter fits or acquisition.
    probes = np.array([[1.30, 0.92, 1.00, 3.00], [1.30, 0.65, 1.25, 3.00]])
    high_solves: dict[tuple[float, ...], np.ndarray] = {}
    base_solves: dict[tuple[float, ...], np.ndarray] = {}
    report = run_closed_loop_verification(
        multi, xtest, _archive_native(high_solves, "high"), _archive_native(base_solves, "medium"),
        reference_peak_ev=1.60, peak_window=PEAK_WINDOW, X_ood=probes, native_workers=NATIVE_WORKERS,
    )
    ytest = np.stack([high_solves[tuple(x)] for x in xtest])
    btest = np.stack([base_solves[tuple(x)] for x in xtest])
    dense_high = native_spectrum(xtest[0], "high", dense=True)
    np.testing.assert_allclose(ytest[0], dense_high, atol=1e-10, rtol=1e-9)
    dense_error = float(np.max(np.abs(ytest[0] - dense_high)))
    progression = []
    for ids, random_ids, mf, sf, random_mf in rounds:
        row = dict(n_high_train=len(ids), active_indices=ids, random_indices=random_ids)
        for label, model in (("multi", mf), ("high_only", sf), ("random_multi", random_mf)):
            pred = model.predict(xtest, btest if model.base_spec else None, fallback_on_ood=False)
            row[label] = _spectral_metrics(ytest, pred.mean_spectra, LOSS_EV, peak_window=PEAK_WINDOW)
        progression.append(row)
    pred = multi.predict(xtest, btest, fallback_on_ood=False)
    distance = cdist(bounds.normalize(candidates[active])[:, 1:], bounds.normalize(xtest)[:, 1:]).min()
    return {
        "milestone": "Issue 3 M4", "provenance": "native_solver_simulation",
        "native_solver": {"models": MODEL_KINDS, "baseline_config": asdict(BilayerEmbeddingConfig(
                              max_bath_holes=1, provenance="native_solver_simulation")),
                          "medium_solver": "native dense ED", "high_solver": "exact sparse Feshbach-Schur",
                          "dense_ed_crosscheck": {"holdout_index": 0, "max_abs_error": dense_error,
                                                   "abs_tol": 1e-10, "rel_tol": 1e-9},
                          "incident_ev": INCIDENT_EV.tolist(), "eloss_ev": LOSS_EV.tolist(),
                          "geometry": asdict(GEOMETRY), "pol_in": "pi", "pol_out": "unpolarized",
                          "temperature_k": TEMPERATURE_K, "intrinsic_fwhm_ev": FWHM_EV,
                          "inactive_parameters": {"high": ["ten_dq_ev"], "medium": [
                              "ten_dq_ev", "v_planar_bath_ev", "delta_planar_ev"]}},
        "design": {"parameter_names": NAMES, "lower_ev": bounds.lower.tolist(), "upper_ev": bounds.upper.tolist(),
                   "methods": {"initial": "scrambled Sobol", "calibration": "LHS", "pool": "LHS",
                               "holdout": "first six isolated scrambled Sobol draws"},
                   "seeds": SEEDS, "initial": x0.tolist(), "calibration": xcal.tolist(),
                   "candidates": pool.tolist(), "holdout": xtest.tolist(), "ood": probes.tolist(),
                   "min_separation": MIN_SEPARATION, "pool_isolation": pool_isolation,
                   "min_active_coordinate_test_train_distance": float(distance)},
        "emulator_settings": MODEL_SETTINGS, "peak_window_ev": PEAK_WINDOW,
        "final_calibration": {
            "coverage_unit": "spectral bin", "multiplier_68": multi.multiplier_68,
            "multiplier_95": multi.multiplier_95, "ood_thresholds": dict(zip(
                ("nearest_neighbor_distance", "mahalanobis_distance", "latent_gp_uncertainty_ratio"),
                multi.ood_gate.thresholds.tolist(), strict=True)),
        },
        "acquisition": {"batch_size": 2, "n_rounds": 2, "sensitivity_weights": [0, 1, 1, 1],
                        "diversity_weight": 0.5, "energy_window_ev": PEAK_WINDOW,
                        "index_order": "initial rows followed by candidate pool",
                        "high_only_design": "same acquired high labels as multi at each budget"},
        "progression": progression, "closed_loop": report,
        "holdout_spectra": {"high_native": ytest.tolist(), "medium_native": btest.tolist(),
                            "multi_mean": pred.mean_spectra.tolist(), "lower_95": pred.lower_95.tolist(),
                            "upper_95": pred.upper_95.tolist(), "ood": pred.is_ood.tolist()},
    }


def plot_results(data: dict[str, Any], path: Path) -> None:
    """Draw all four panels from archived values without solving a Hamiltonian."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    blue, rust, purple, gray, black = "#2166AC", "#B2182B", "#762A83", "#777777", "#222222"
    style = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
             "font.size": 8, "axes.titlesize": 9, "axes.titleweight": "semibold", "axes.labelsize": 8,
             "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
             "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
             "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.6,
             "ytick.major.width": 0.6}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(183 / 25.4, 136 / 25.4), layout="constrained")
        outer = fig.add_gridspec(2, 2, wspace=.12, hspace=.15)
        a = fig.add_subplot(outer[0, 0])
        loss = np.asarray(data["native_solver"]["eloss_ev"])
        spectra = data["holdout_spectra"]
        a.fill_between(loss, spectra["lower_95"][0], spectra["upper_95"][0], color=blue, alpha=.23,
                       lw=0, label="95% interval")
        a.plot(loss, spectra["medium_native"][0], color=gray, ls=":", lw=1.4, label="Medium native")
        a.plot(loss, spectra["high_native"][0], color=black, lw=1.55, label="High native")
        a.plot(loss, spectra["multi_mean"][0], color=blue, ls="--", lw=1.25, label="Multi-fidelity")
        a.set(xlabel="Energy loss (eV)", ylabel="RIXS intensity (arb. units)", xlim=(loss[0], loss[-1]),
              ylim=(0, None))
        a.set_title("a    First holdout spectrum", loc="left", pad=8)
        handles, labels = a.get_legend_handles_labels()
        order = (2, 1, 3, 0)
        a.legend([handles[i] for i in order], [labels[i] for i in order],
                 loc="upper right", handlelength=1.6, borderaxespad=.2, labelspacing=.25)

        curves = data["progression"]
        n = [row["n_high_train"] for row in curves]
        # A shared acquisition budget and separate units keep RMSE and peak displacement legible.
        inner = outer[0, 1].subgridspec(2, 1, height_ratios=(1, 1), hspace=.05)
        bri, bpk = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        bri.set_title("b    Holdout learning curves", loc="left", pad=8)
        for label, text, color, ls, marker in (
            ("multi", "Multi-fidelity", blue, "-", "o"),
            ("high_only", "High-only", purple, "--", "s"),
            ("random_multi", "Random multi", gray, ":", "^"),
        ):
            for ax, metric in ((bri, "rmse"), (bpk, "peak_mae_mev")):
                scale = 1000 if metric == "rmse" else 1
                ax.plot(n, [scale * r[label][metric] for r in curves], marker=marker, ms=3.5,
                        lw=1.15, ls=ls, color=color, label=text)
        for ax in (bri, bpk):
            ax.set_xticks(n)
            ax.yaxis.set_major_locator(MaxNLocator(3, min_n_ticks=2))
            ax.margins(y=.16)
        bri.tick_params(axis="x", labelbottom=False)
        bri.set_ylabel(r"RMSE ($10^{-3}$ a.u.)")
        bpk.set(xlabel="High-fidelity training points", ylabel="Peak MAE (meV)")
        bpk.legend(loc="upper center", bbox_to_anchor=(.5, -.63), ncols=3, fontsize=6.4,
                   handlelength=1.4, columnspacing=1.0)

        gate = data["closed_loop"]["ood_verification"]
        c = fig.add_subplot(outer[1, 0])
        test_scores = gate["holdout_scores"]
        scores = np.r_[test_scores, [p["score"] for p in gate["probes"]]]
        fallback = np.r_[spectra["ood"], [p["used_native_fallback"] for p in gate["probes"]]]
        ids = np.arange(1, len(scores) + 1)
        c.axhline(1, color=black, ls="--", lw=.8, label="Gate threshold")
        c.axvline(len(test_scores) + .5, color="#BBBBBB", ls=":", lw=.75)
        c.scatter(ids[~fallback], scores[~fallback], color=blue, s=24, label="Accepted", zorder=3)
        c.scatter(ids[fallback], scores[fallback], color=rust, marker="^", s=31,
                  label="Native fallback", zorder=3)
        c.set_xticks(ids, [f"H{i + 1}" for i in range(len(test_scores))]
                     + [f"O{i + 1}" for i in range(len(gate["probes"]))])
        c.set(xlabel="Holdout (H) and outside-box (O) points", ylabel="Maximum normalized gate score",
              xlim=(.45, len(ids) + .55), ylim=(0, max(1., scores.max()) * 1.24))
        c.set_title("c    Out-of-distribution routing", loc="left", pad=8)
        c.legend(loc="upper left", handlelength=1.55, labelspacing=.22)

        d = fig.add_subplot(outer[1, 1])
        high_peaks = loss[np.argmax(spectra["high_native"], axis=1)]
        quantities = [
            1000 * np.abs(loss[np.argmax(spectra["multi_mean"], axis=1)] - high_peaks),
            1000 * np.abs(loss[np.argmax(spectra["medium_native"], axis=1)] - high_peaks),
            1000 * np.abs(high_peaks - data["closed_loop"]["physical_model_discrepancy"]["reference_peak_ev"]),
        ]
        maximum = max(q.max() for q in quantities)
        for i, (q, color) in enumerate(zip(quantities, [blue, gray, rust], strict=True)):
            d.barh(i, q.mean(), height=.48, color=color, alpha=.30)
            d.plot([q.mean()] * 2, [i - .24, i + .24], lw=1.5, color=color)
            d.scatter(q, i + np.linspace(-.15, .15, len(q)), s=12, color=color, zorder=3)
        d.set_yticks([0, 1, 2], ["Emulator\nvs high", "Medium\nvs high", "High vs\n1.60 eV"])
        d.set(ylim=(2.60, -.6), xlim=(0, max(1., maximum * 1.05)),
              xlabel="Absolute peak displacement (meV)")
        d.set_title("d    Sources of peak error", loc="left", pad=8)
        d.text(.99, .96, "Bars show holdout means", transform=d.transAxes, ha="right", va="top",
               fontsize=7, color="#555555")
        fig.savefig(path, dpi=320, facecolor="white")
        plt.close(fig)


def main() -> None:
    """Run all native solves, write the verification archive and render Figure 14."""
    started = perf_counter()
    data = run_benchmark()
    sources = [Path(__file__).resolve(), ROOT / "src/nickelsim/uncertainty/gp.py"]
    sources.extend(ROOT / f"src/nickelsim/rixs/{name}.py" for name in
                   ("emulator", "bilayer_embedding", "schur_embedding", "cluster_multiplet", "spectrometer"))
    data["reproducibility"] = {
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {p: version(p) for p in ("numpy", "scipy", "matplotlib")},
        "threads": {k: os.environ[k] for k in THREAD_ENV}, "native_batch_workers": NATIVE_WORKERS,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    RESULTS.mkdir(exist_ok=True)
    plot_results(data, RESULTS / "fig14_issue3_m4_emulator.png")
    data["reproducibility"]["wall_time_s_including_figure"] = perf_counter() - started
    path = RESULTS / "issue3_m4_emulator_benchmark.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    final = data["closed_loop"]
    print(f"Holdout RMSE {final['emulator_error']['rmse']:.6g}; "
          f"peak MAE {final['emulator_error']['peak_mae_mev']:.3g} meV; "
          f"fallback max error {final['ood_verification']['fallback_error']:.3g}")
    print(f"Wall time {perf_counter() - started:.2f} s")
    print(path)


if __name__ == "__main__":
    main()
