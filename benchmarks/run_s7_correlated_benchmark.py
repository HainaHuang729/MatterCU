"""Reproduce the controlled S7 ED, DMFT, continuation and spectroscopy archive."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

# Apply even on a shell with a multi-thread default, before NumPy loads BLAS.
os.environ.update(
    VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
)

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import expit

import mattercu as mc
from mattercu.contracts import ProvenanceRecord
from mattercu.platform.registry import run_platform_doctor


ROOT = Path(__file__).resolve().parents[1]
ND_HR = "data/electronic/ndnio2_wannier90_hr.dat"
LA_SOURCE = "benchmarks/results/abinitio_la3ni2o7_phy_summary.json"
DEFAULT_OUTPUT = ROOT / "benchmarks/results/s7_correlated_dmft_arpes_summary.json"
SEED = 1607
CONTROL = ProvenanceRecord("synthetic", "S7 controlled model parameters", "synthetic_benchmark", seed=SEED)


def _canonical(value):
    """Round once on export while preserving small residuals and JSON scalar types."""
    if isinstance(value, np.ndarray):
        return _canonical(value.tolist())
    if isinstance(value, np.generic):
        return _canonical(value.item())
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, float):
        return float(format(value, ".12g"))
    return value


def _max_abs(values):
    return float(np.max(np.abs(values)))


def _spectral_checks(gf):
    passed, minimum = gf.check_causality()
    return {
        "causality_passed": passed,
        "min_causality_eigenvalue": minimum,
        "min_spectral_eigenvalue": gf.check_spectral_positivity()[1],
        "spectral_sum_rule": gf.spectral_weight_sum_rule(),
    }


def _grid_settings(iw, real):
    return {
        "beta_ev_inv": iw.beta_ev_inv,
        "n_matsubara": len(iw.values_ev),
        "window_ev": real.values_ev[[0, -1]],
        "n_energy_points": len(real.values_ev),
        "eta_ev": real.broadening_eta_ev,
    }


def _free_anderson():
    beta = 14.0
    iw = mc.FrequencyGrid.matsubara_fermionic(beta, 97)
    real = mc.FrequencyGrid.real_axis(-6, 6, 601, 0.08)
    model = mc.AndersonImpurityModel(
        eps_d_ev=0.27,
        mu_ev=-0.07,
        bath_energies_ev=[-0.6, 0.21, 0.81],
        bath_hybridizations_ev=[0.32, 0.43j, -0.16],
    )
    ed = mc.EDImpuritySolver().solve(model, iw)
    retarded = ed.on_grid(real)
    axes = {}
    for name, gf in (("matsubara", ed.greens_function), ("real", retarded)):
        z = gf.grid.complex_frequencies
        delta = sum(
            abs(v) ** 2 / (z - e) for v, e in zip(model.bath_hybridizations_ev[0], model.bath_energies_ev)
        )
        g0_inv = z + model.mu_ev - model.eps_d_ev[0, 0] - delta
        g = gf.local_G[:, 0, 0]
        axes[name] = {
            "max_abs_g_minus_g0": _max_abs(g - 1 / g0_inv),
            "max_abs_sigma_ev": _max_abs(gf.self_energy_Sigma),
            "max_abs_dyson_sigma_ev": _max_abs(g0_inv - 1 / g),
        }
    return {
        "u_ev": 0.0,
        "n_bath": 3,
        **_grid_settings(iw, real),
        "axes": axes,
        "eps_d_ev": 0.27,
        "mu_ev": model.mu_ev,
        "bath_energies_ev": model.bath_energies_ev,
        "hybridizations_real_ev": model.bath_hybridizations_ev.real[0],
        "hybridizations_imag_ev": model.bath_hybridizations_ev.imag[0],
        **_spectral_checks(retarded),
    }


def _hubbard_atom(mu):
    u, beta = 2.4, 3.2
    iw = mc.FrequencyGrid.matsubara_fermionic(beta, 48)
    real = mc.FrequencyGrid.real_axis(-4, 4, 401, 0.08)
    ed = mc.EDImpuritySolver().solve(mc.AndersonImpurityModel(u_ev=u, mu_ev=mu), iw)
    weights = np.exp(-beta * np.array([0.0, -mu, -mu, u - 2 * mu]))
    weights /= weights.sum()
    p = weights[1] + weights[3]  # other-spin occupation in the four-state thermal trace
    axes = {}
    for name, gf in (("matsubara", ed.greens_function), ("real", ed.on_grid(real))):
        z = gf.grid.complex_frequencies
        g = (1 - p) / (z + mu) + p / (z + mu - u)
        sigma = u * p + u**2 * p * (1 - p) / (z + mu - u * (1 - p))
        axes[name] = {
            "max_abs_g_error": _max_abs(gf.local_G[:, 0, 0] - g),
            "max_abs_sigma_error_ev": _max_abs(gf.self_energy_Sigma[:, 0, 0] - sigma),
        }
    exact = np.array([1, u * p - mu, (1 - p) * mu**2 + p * (u - mu) ** 2])
    moments = ed.greens_function.moments_G
    measured = np.array([c[0, 0].real for c in (moments.c0, moments.c1, moments.c2)])
    return {
        "u_ev": u,
        **_grid_settings(iw, real),
        "mu_ev": mu,
        "axes": axes,
        "occupancy": ed.occupancies[0],
        "particle_count_error": abs(ed.occupancies[0] - 2 * p),
        "double_occupancy": ed.double_occupancies[0],
        "double_occupancy_error": abs(ed.double_occupancies[0] - weights[3]),
        "moments_c0_c1_c2": measured,
        "analytic_moments_c0_c1_c2": exact,
        "moment_abs_errors": abs(measured - exact),
    }


def _kanamori_atom():
    u, j, beta, mu = 4.0, 0.6, 3.2, 1.8
    model = mc.AndersonImpurityModel(2, u_ev=u, j_ev=j)
    multiplet = np.sort(
        np.concatenate([np.linalg.eigvalsh(model.sector_hamiltonian(s, 2 - s)) for s in range(3)])
    )
    expected = np.array([u - 3 * j] * 3 + [u - j] * 2 + [u + j])
    sectors = ([0], np.zeros(4), expected, np.full(4, 3 * u - 5 * j), [6 * u - 10 * j])
    partition = np.array(
        [np.exp(-beta * (np.asarray(levels) - n * mu)).sum() for n, levels in enumerate(sectors)]
    )
    exact_n = np.arange(5) @ partition / partition.sum()
    iw = mc.FrequencyGrid.matsubara_fermionic(beta, 64)
    real = mc.FrequencyGrid.real_axis(-14, 14, 1401, 0.08)
    ed = mc.EDImpuritySolver().solve(replace(model, mu_ev=mu), iw)
    return {
        "u_ev": u,
        "j_ev": j,
        "u_prime_ev": u - 2 * j,
        "spin_flip_ev": -j,
        "pair_hopping_ev": j,
        **_grid_settings(iw, real),
        "mu_ev": mu,
        "two_electron_energies_ev": multiplet,
        "analytic_two_electron_energies_ev": expected,
        "multiplet_max_error_ev": _max_abs(multiplet - expected),
        "occupancies": ed.occupancies,
        "analytic_particle_count": exact_n,
        "particle_count_error": abs(ed.occupancies.sum() - exact_n),
        **_spectral_checks(ed.on_grid(real)),
    }


def _double_counting():
    u, j = 4.0, 0.6
    rows = []
    for material, d_count in (("NdNiO2", 9.0), ("La3Ni2O7", 7.5)):
        for shell, m, n in (("Ni_d", 5, d_count), ("Ni_eg", 2, d_count - 6)):
            # Spin-summed, per Ni. Count distinct pairs in the Held average.
            average_u = (m * u + m * (m - 1) * (u - 2 * j) + m * (m - 1) * (u - 3 * j)) / (m * (2 * m - 1))
            fll = u * (n - 0.5) - j * (n / 2 - 0.5)
            expected = {
                "FLL": fll,
                "AMF": (u * (2 * m - 1) - j * (m - 1)) * n / (2 * m),
                "Held": average_u * (n - 0.5),
                "nominal": fll,
                "exact_zero": 0.0,
            }
            actual = {
                s: mc.DoubleCountingSpec(s, u, j, n_nominal=n).compute_potential_ev(n, m) for s in expected
            }
            rows.append(
                {
                    "material": material,
                    "shell": shell,
                    "n_orbitals": m,
                    "nominal_filling": n,
                    "potentials_ev": actual,
                    "max_formula_error_ev": max(abs(actual[s] - v) for s, v in expected.items()),
                }
            )
    return {"u_ev": u, "j_ev": j, "rows": rows}


def _dmft_observables(result):
    d = result.diagnostics
    return {
        "converged": d.converged,
        "iterations": d.iterations,
        "weiss_residual_ev": d.residual,
        "bath_fit_residual_ev": d.bath_fit_residual_ev,
        "mu_ev": result.mu_ev,
        "v_dc_ev": result.v_dc_ev,
        "occupancies": result.occupancies,
        "impurity_occupancies": result.impurity.occupancies,
        "double_occupancies": result.double_occupancies,
        "quasiparticle_weights": result.quasiparticle_weights,
        "causality_passed": d.causality[0],
    }


def _bethe_spectrum(result, real):
    gf = result.on_grid(real)
    dos = mc.compute_local_dos(gf, low_energy_window_ev=0.1)
    w, a = real.values_ev, dos.total_dos
    mid = len(w) // 2
    threshold = 0.02 * np.max(a)
    edges = [0.0, 0.0]
    if a[mid] < threshold:
        # First crossing on each side of zero, interpolated between adjacent samples.
        for side, direction in enumerate((-1, 1)):
            outer = mid + direction * np.flatnonzero(a[mid::direction] >= threshold)[0]
            inner = outer - direction
            edges[side] = np.interp(threshold, a[[inner, outer]], w[[inner, outer]])
    return {
        "a_at_fermi_per_ev": a[mid],
        "weight_within_0p1_ev": dos.low_energy_weight[0],
        "threshold_per_ev": threshold,
        "gap_edges_ev": edges,
        "gap_width_ev": edges[1] - edges[0],
    }


def bethe_dmft():
    lattice = mc.DMFTLatticeProblem.bethe(1.0)
    cfg = mc.DMFTConfig(temperature_k=290, n_matsubara=128, mixing=1.0, tol=1e-6, provenance=CONTROL)
    real = mc.FrequencyGrid.real_axis(-4, 4, 401, 0.025)
    rows = []
    for u in (0.0, 1.0, 2.0, 3.0, 4.0):
        for name, n, solver in (
            ("ED", 3, mc.EDImpuritySolver()),
            ("ED", 5, mc.EDImpuritySolver()),
            ("IPT", None, mc.IPTImpuritySolver()),
        ):
            result = mc.DMFTSolver(lattice, replace(cfg, u_ev=u, n_bath=n or 0), solver).solve()
            rows.append(
                {
                    "u_ev": u,
                    "solver": name,
                    "n_bath": n,
                    **_dmft_observables(result),
                    "real_axis_ed": _bethe_spectrum(result, real) if name == "ED" else None,
                }
            )
    doped_cfg = replace(cfg, u_ev=2, target_occupancy=0.85, n_matsubara=256, n_bath=5, mixing=0.65, tol=1e-7)
    doped = mc.DMFTSolver(lattice, doped_cfg).solve()
    fine = mc.FrequencyGrid.matsubara_fermionic(cfg.beta_ev_inv, 1024)
    gf = doped.on_grid(fine)
    # Analytically sum a reference pole with the same first two high-frequency moments.
    level = gf.moments_G.c1[0, 0].real
    remainder = gf.local_G[:, 0, 0] - 1 / (fine.complex_frequencies - level)
    refined = 2 * expit(-cfg.beta_ev_inv * level) + 4 * remainder.real.sum() / cfg.beta_ev_inv
    truncated = mc.DMFTSolver(lattice, replace(doped_cfg, max_iter=1)).solve()
    return {
        "half_bandwidth_ev": lattice.half_bandwidth_ev,
        "temperature_k": cfg.temperature_k,
        "n_matsubara": cfg.n_matsubara,
        "tol_ev": cfg.tol,
        "mixing": cfg.mixing,
        "half_filled_scan": rows,
        "z_estimator": "1 / (1 - Im Sigma(iw0) / w0)",
        "gap_definition": "Width around zero below 2% of the maximum per-spin lattice DOS on [-4,4] eV; linear crossings",
        "real_axis_step_ev": real.values_ev[1] - real.values_ev[0],
        "eta_ev": real.broadening_eta_ev,
        "ipt_real_axis": "not_evaluated (Matsubara IPT has no ED Lehmann poles or finite bath)",
        "hole_doped": {
            "u_ev": doped_cfg.u_ev,
            "n_bath": doped_cfg.n_bath,
            "target_occupancy": doped_cfg.target_occupancy,
            "n_matsubara": doped_cfg.n_matsubara,
            "tol_ev": doped_cfg.tol,
            "mixing": doped_cfg.mixing,
            **_dmft_observables(doped),
            "occupancy_error": doped.diagnostics.occupancy_error,
            "refinement": {
                "method": "same thermal ED state, fixed mu and bath, analytic first-moment tail",
                "n_matsubara": len(fine.values_ev),
                "occupancy": refined,
                "target_error": abs(refined - doped_cfg.target_occupancy),
                "change_from_coarse": refined - doped.occupancies[0],
            },
        },
        "one_iteration_control": {
            "max_iter": 1,
            "fixture": "hole_doped",
            **_dmft_observables(truncated),
            "occupancy_error": truncated.diagnostics.occupancy_error,
        },
    }


def _fit_private_eg_baths(delta, wn, n_bath, *, initial=None):
    """Fit the two symmetry-diagonal e_g channels, reserving two poles for each."""
    if n_bath != 4 or delta.shape[1:] != (2, 2) or _max_abs(delta[:, (0, 1), (1, 0)]) > 1e-11:
        raise ValueError("The NdNiO2 fixture requires diagonal e_g hybridization and four private poles")
    energies = np.empty(4)
    couplings = np.zeros((2, 4))
    squared_residual = 0.0
    for i in range(2):
        sites = slice(2 * i, 2 * i + 2)
        previous = None
        if initial is not None:
            previous = mc.BathParameters(
                initial.energies_ev[sites], initial.hybridizations_ev[i : i + 1, sites], 0.0
            )
        fit = mc.fit_bath_parameters(delta[:, i, i], wn, 2, initial=previous)
        energies[sites] = fit.energies_ev
        couplings[i, sites] = fit.hybridizations_ev[0].real
        squared_residual += fit.residual_ev**2
    weights = 1 / np.arange(1, len(wn) + 1)
    offdiag = delta[:, (0, 1), (1, 0)] * weights[:, None]
    squared_residual += np.linalg.norm(offdiag) ** 2 / (weights @ weights)
    return mc.BathParameters(energies, couplings, np.sqrt(squared_residual))


def _arpes(spectrum, amplitudes, cfg):
    k, w = spectrum.k_points_rlu, spectrum.grid.values_ev
    polarization = np.array([1.0, 0.0, 0.0])
    modulation = 0.25 * (-1.0) ** np.arange(len(amplitudes))
    matrix = amplitudes * (1 + np.sin(2 * np.pi * (k @ polarization))[:, None] * modulation)
    fermi = expit(-cfg.beta_ev_inv * w)
    photo = mc.ARPESForwardModel()
    resolution = {"energy_fwhm_ev": 0.12, "momentum_fwhm_rlu": 0.08}
    records = {}
    for elements in (None, matrix):
        settings = dict(temperature_k=cfg.temperature_k, matrix_elements=elements, provenance=cfg.provenance)
        raw = photo.simulate(spectrum, **settings)
        measured = photo.simulate(spectrum, **settings, **resolution)
        strengths = np.ones_like(matrix) if elements is None else abs(matrix) ** 2
        expected = np.einsum("kwm,km->kw", spectrum.spectral_orbitals, strengths) * fermi
        before, after = measured.occupied_weight_before_resolution, measured.occupied_weight_after_resolution
        records[measured.mode] = {
            "mode": measured.mode,
            "warning": measured.warning,
            "epistemic_status": measured.epistemic_status,
            "occupied_area_before_resolution": before,
            "occupied_area_after_resolution": after,
            "resolution_area_abs_error": abs(after - before),
            "raw_fermi_max_abs_error": _max_abs(raw.intensity - expected),
            "above_mu_to_occupied_peak_ratio": np.max(measured.intensity[:, w >= 0.5])
            / np.max(measured.intensity[:, w <= 0]),
            "intensity_k_omega": measured.intensity,
        }
    return {
        "temperature_k": cfg.temperature_k,
        **resolution,
        "cutoff_test_energy_ev": 0.5,
        "dipole_model": {
            "amplitudes": amplitudes,
            "modulation": modulation,
            "polarization": polarization,
            "formula": "M_m(k) = a_m [1 + b_m sin(2 pi k dot polarization)], incoherent |M_m|^2",
            "provenance": "controlled geometry and orbital weights in relative units",
        },
        "modes": records,
    }


def _bilayer_splitting(result, gf, at_x, path_trace):
    real = gf.grid
    hk = result.lattice.bloch_matrices(at_x[None])[0]
    bare_levels = np.linalg.eigvalsh(hk)
    gk = np.linalg.inv(
        (real.complex_frequencies + result.mu_ev + result.v_dc_ev)[:, None, None] * np.eye(2)
        - hk
        - gf.self_energy_Sigma
    )
    parity = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    curves = -np.einsum("pa,wab,pb->pw", parity, gk, parity).imag / np.pi
    peaks = real.values_ev[np.argmax(curves, axis=1)]
    return {
        "k_label": "X",
        "k_rlu": at_x,
        "channel_order": ["bonding", "antibonding"],
        "channel_dos_per_ev": curves,
        "peak_energies_ev": peaks,
        "peak_splitting_ev": peaks[1] - peaks[0],
        "bare_eigenvalues_ev": bare_levels,
        "bare_splitting_ev": bare_levels[1] - bare_levels[0],
        "max_trace_error": _max_abs(curves.sum(axis=0) - path_trace),
    }


def material_models():
    hr = mc.parse_wannier90_hr(ROOT / ND_HR)
    nd_mesh, la_mesh = (6, 6, 1), (8, 8, 1)
    nd = mc.DMFTLatticeProblem.from_wannier(hr, nd_mesh, (0, 3))
    bands = json.loads((ROOT / LA_SOURCE).read_text())["wannier_10wf"]
    dz2 = bands["orbital_labels"].index("dz2")
    interlayer, inplane = bands["t_perp_diag_ev"][dz2], bands["t_parallel_dx2y2_ev"]
    la = mc.DMFTLatticeProblem.bilayer(abs(interlayer), abs(inplane), la_mesh)
    nd_cfg = mc.DMFTConfig(
        u_ev=2,
        j_ev=0.3,
        temperature_k=290,
        n_matsubara=128,
        n_bath=4,
        target_occupancy=3,
        double_counting=mc.DoubleCountingSpec("nominal", 2, 0.3, n_nominal=3),
        tol=1e-6,
        provenance=ProvenanceRecord(
            "unverified_prediction",
            ND_HR,
            "synthetic_benchmark",
            notes="Controlled static Kanamori interaction and nominal e_g filling",
        ),
    )
    la_cfg = mc.DMFTConfig(
        u_ev=1.6,
        temperature_k=290,
        n_matsubara=128,
        n_bath=4,
        mixing=0.8,
        tol=1e-6,
        provenance=ProvenanceRecord(
            "unverified_prediction",
            LA_SOURCE,
            "synthetic_benchmark",
            notes="Controlled layer-local U and a half-filled effective dz2 dimer",
        ),
    )
    path = mc.square_2d_path(n_per_segment=5)
    real = mc.FrequencyGrid.real_axis(-5, 5, 251, 0.08)
    records = {}
    for name, solver, mesh, amplitudes in (
        (
            "NdNiO2",
            mc.DMFTSolver(nd, nd_cfg, bath_fitter=_fit_private_eg_baths),
            nd_mesh,
            [0.9, 0.25, 0.25, 0.65, 0.2],
        ),
        ("La3Ni2O7", mc.DMFTSolver(la, la_cfg), la_mesh, [1.0, 0.55]),
    ):
        result = solver.solve()
        cfg, lattice = solver.config, solver.lattice
        gf = result.on_grid(real)
        local = mc.compute_local_dos(gf)
        spec = mc.compute_lattice_spectral_function(
            lattice, path.q_rlu, real, gf, result.mu_ev, result.v_dc_ev
        )
        record = {
            "provenance": cfg.provenance.to_dict(),
            "u_ev": cfg.u_ev,
            "j_ev": cfg.j_ev,
            "temperature_k": cfg.temperature_k,
            "target_occupancy": cfg.target_occupancy,
            "double_counting": cfg.double_counting.scheme if cfg.double_counting else "exact_zero",
            "k_mesh": mesh,
            "n_matsubara": cfg.n_matsubara,
            "n_bath": cfg.n_bath,
            "tol_ev": cfg.tol,
            "active_orbitals": lattice.correlated_orbitals,
            "active_labels": lattice.basis.orbital_labels,
            "dmft": _dmft_observables(result),
            "bath_energies_ev": result.bath_parameters.energies_ev,
            "bath_abs_hybridizations_ev": abs(result.bath_parameters.hybridizations_ev),
            "bath_hybridizations_real_ev": result.bath_parameters.hybridizations_ev.real,
            "bath_hybridizations_imag_ev": result.bath_parameters.hybridizations_ev.imag,
            "real_axis_method": "thermal ED Lehmann self-energy embedded in the Bloch resolvent",
            "omega_ev": real.values_ev,
            "eta_ev": real.broadening_eta_ev,
            "local_dos": {
                "per_spin_per_ev_by_orbital": local.orbital_dos.T,
                "integrated_weight": local.integrated_weight,
                "low_energy_window_ev": local.low_energy_window_ev,
                "low_energy_weight": local.low_energy_weight,
            },
            "path": {
                "labels": path.tick_labels,
                "vertices_rlu": path.points_rlu,
                "k_rlu": path.q_rlu,
                "trace_a_k_omega_per_spin_per_ev": spec.spectral_function,
                "a_at_fermi_per_ev": spec.fermi_surface,
            },
            "arpes": _arpes(spec, np.array(amplitudes), cfg),
            "experimental_arpes_comparison": "not_evaluated",
            "experimental_arpes_reason": "No raw public ARPES counts table is bundled in the repository.",
        }
        if name == "NdNiO2":
            record.update(
                full_wannier_labels=hr.orbital_labels,
                bath_sites_per_orbital=[2, 2],
                model_scope="5-WF resolvent with two correlated e_g orbitals, three spectator orbitals and private diagonal baths",
            )
        else:
            ix = np.flatnonzero(np.all(path.q_rlu == path.points_rlu[1], axis=1))[0]
            coarse = mc.DMFTSolver(lattice, replace(cfg, n_bath=2)).solve()
            record.update(
                model_scope="Reduced two-site dz2 dimer with layer-local Hubbard U and an effective in-plane dispersion",
                coarse_bath_control={"n_bath": 2, **_dmft_observables(coarse)},
                hopping={
                    "source_object": "wannier_10wf",
                    "t_perp_dz2_signed_ev": interlayer,
                    "t_parallel_dx2y2_signed_ev": inplane,
                    "t_perp_used_ev": abs(interlayer),
                    "t_inplane_used_ev": abs(inplane),
                    "inplane_role": "dx2-y2 proxy for the dimer dispersion",
                },
                bonding_antibonding=_bilayer_splitting(
                    result, gf, path.q_rlu[ix], spec.spectral_function[ix]
                ),
            )
        records[name] = record
    return records


def analytic_continuation():
    iw = mc.FrequencyGrid.matsubara_fermionic(24, 40)
    real = mc.FrequencyGrid.real_axis(-3, 3, 241, 0.05)
    model = mc.AndersonImpurityModel(
        u_ev=2, mu_ev=0.94, bath_energies_ev=[-0.65, 0.05, 0.74], bath_hybridizations_ev=[0.25, 0.19, 0.27]
    )
    ed = mc.EDImpuritySolver().solve(model, iw)
    g = ed.greens_function.local_G[:, 0, 0]
    exact = ed.on_grid(real).spectral_function_matrix()[:, 0, 0].real
    w = real.values_ev
    peak = w[np.argmax(exact)]
    rng = np.random.default_rng(SEED)
    # Paired noise experiment: both methods and all scales see the same unit realization.
    noise = rng.standard_normal(len(g)) + 1j * rng.standard_normal(len(g))
    rows = []
    for sigma in (0.0, 1e-4, 1e-3):
        data = g + sigma * noise
        for estimate in (
            mc.pade_continue(iw.values_ev, data, real, orders=(8, 12, 16, 24, 32), provenance=CONTROL),
            mc.tikhonov_mem_continue(
                iw.values_ev,
                data,
                real,
                noise_std=sigma,
                n_bootstrap=8,
                rng_seed=SEED + 1,
                provenance=CONTROL,
            ),
        ):
            a = estimate.spectral_function
            error = a - exact
            inferred_peak = w[np.argmax(a)]
            rows.append(
                {
                    "sigma": sigma,
                    "method": estimate.report.method,
                    "epistemic_status": estimate.report.epistemic_status,
                    "integrated_weight": estimate.sum_rule,
                    "peak_ev": inferred_peak,
                    "peak_abs_error_ev": abs(inferred_peak - peak),
                    "l2_error": np.sqrt(trapezoid(error**2, x=w)),
                    "pointwise_rmse": np.sqrt(np.mean(error**2)),
                    "pointwise_mae": np.mean(abs(error)),
                    "matsubara_reconstruction_rms": estimate.matsubara_residual,
                    "mean_uncertainty_per_ev": estimate.uncertainty_std.mean(),
                    "uncertainty_method": estimate.report.uncertainty_method,
                    "regularization": estimate.report.regularization,
                    "diagnostics": estimate.diagnostics,
                    "spectrum_per_ev": a,
                    "uncertainty_std_per_ev": estimate.uncertainty_std,
                }
            )
    return {
        "epistemic_status": rows[0]["epistemic_status"],
        "reference_solver": "EDImpuritySolver",
        "seed": SEED,
        "noise_model": "paired iid Gaussian components, each with standard deviation sigma",
        "u_ev": model.u_ev,
        "mu_ev": model.mu_ev,
        "n_bath": 3,
        "bath_energies_ev": model.bath_energies_ev,
        "bath_hybridizations_ev": model.bath_hybridizations_ev[0].real,
        "beta_ev_inv": iw.beta_ev_inv,
        "n_matsubara": len(iw.values_ev),
        "omega_ev": w,
        "omega_n_ev": iw.values_ev,
        "exact_g_iw_real": g.real,
        "exact_g_iw_imag": g.imag,
        "eta_ev": real.broadening_eta_ev,
        "exact_spectrum_per_ev": exact,
        "exact_integrated_weight": trapezoid(exact, x=w),
        "exact_peak_ev": peak,
        "rows": rows,
    }


def _rejection(operation, expected_message):
    try:
        operation()
    except ValueError as exc:
        if expected_message not in str(exc):
            raise
        return {"rejected": True, "reason": str(exc)}
    raise RuntimeError(f"Boundary accepted a control expected to raise {expected_message!r}")


def _static_atom_reference(atom):
    return {
        "ground_energy_ev": atom.ground_energy_ev,
        "coherent_weight": atom.quasiparticle_weight,
        "pole_energies_ev": atom.pole_energies_ev,
        "pole_weights": atom.pole_weights,
        "satellite_weight": atom.satellite_weights.sum(),
    }


def dynamical_screening_and_boundaries():
    spec = mc.DynamicalInteractionSpec("plasmon_pole", 2.4, 3.0, 1.5, provenance=CONTROL)
    real = mc.FrequencyGrid.real_axis(-6, 6, 601, 0.035)
    screening = mc.eval_dynamical_screening(spec, real, mc.FrequencyGrid.matsubara_bosonic(20, 16))
    bad = mc.DynamicalInteractionSpec(
        "tabulated_crpa", 2.4, 3.0, grid=real, u_values_ev=screening.u_real_ev.conj(), provenance=CONTROL
    )
    rejected_u = _rejection(lambda: mc.eval_dynamical_screening(bad, real), "Noncausal retarded interaction")
    rows = []
    for cutoff in (2, 4, 8):
        ed = mc.solve_holstein_hubbard_atom_ed(spec, real, max_bosons=cutoff)
        atom = ed.dynamic
        first = atom.excitation_index == 1
        order = np.argsort(atom.pole_energies_ev[first])
        rows.append(
            {
                "max_bosons": cutoff,
                "ground_energy_ev": atom.ground_energy_ev,
                "ground_occupancy": atom.ground_occupancy,
                "cutoff_probability": atom.cutoff_probability,
                "coherent_weight": atom.quasiparticle_weight,
                "z_b_abs_error": abs(atom.quasiparticle_weight - screening.z_b),
                "total_pole_weight": atom.pole_weights.sum(),
                "first_satellite_energies_ev": atom.pole_energies_ev[first][order],
                "first_satellite_weights": atom.pole_weights[first][order],
                "total_satellite_weight": atom.satellite_weights.sum(),
            }
        )
    rejected_rixs = {}
    for kind in ("single_particle_A", "bare_bubble_chi0"):
        boundary = mc.TwoParticleRIXSBoundary(CONTROL, kind, True, True)
        rejected_rixs[kind] = _rejection(boundary.assert_kramers_heisenberg, "Kramers-Heisenberg")
    return {
        "u_static_ev": screening.u_static_ev,
        "u_bare_ev": screening.u_bare_ev,
        "omega_plasmon_ev": spec.omega_plasmon_ev,
        "g_squared_ev2": spec.coupling_g2_ev2,
        "plasmon_pole_causality_passed": screening.causality[0],
        "max_im_u_positive_grid_ev": screening.u_real_ev[real.values_ev > 0].imag.max(),
        "noncausal_tabulated_u": {**rejected_u, "max_im_u_positive_grid_ev": bad.check_causality()[1]},
        "holstein_hubbard": {
            "mu_ev": ed.mu_ev,
            "analytic_z_b": np.exp(-spec.coupling_g2_ev2 / spec.omega_plasmon_ev**2),
            "analytic_ground_energy_ev": -screening.u_static_ev / 2,
            "cutoffs": rows,
            "static_screened_reference": _static_atom_reference(ed.static_screened),
            "static_bare_reference": _static_atom_reference(ed.static_bare),
        },
        "two_particle_rixs_vertex": "not_implemented_research_task",
        "rixs_rejections": rejected_rixs,
        "gw_bse_status": "external_interface_only_no_gw_bse_run",
        "gw_interface": {
            m: mc.build_gw_bse_spec(m, provenance=CONTROL).epistemic_status for m in ("G0W0", "bare_bubble")
        },
        "bse_without_kernel": _rejection(lambda: mc.build_gw_bse_spec("BSE", provenance=CONTROL), "kernel"),
        "tc_prediction_claim": "none (exploratory single-particle/screening boundary only)",
    }


def _bundle_roundtrips():
    cfg = mc.DMFTConfig(u_ev=1.6, j_ev=0.2, n_matsubara=12, provenance=CONTROL)
    model = mc.AndersonImpurityModel(
        2,
        u_ev=cfg.u_ev,
        j_ev=cfg.j_ev,
        eps_d_ev=[[0, 0.14j], [-0.14j, 0]],
        bath_energies_ev=[0.4],
        bath_hybridizations_ev=[[0.1j], [0.25]],
    )
    iw = mc.FrequencyGrid.matsubara_fermionic(cfg.beta_ev_inv, cfg.n_matsubara)
    gf = mc.EDImpuritySolver().solve(model, iw).greens_function
    adapter = mc.TRIQSCTHYBAdapter()
    records = {}
    with TemporaryDirectory() as tmp:
        for fmt in ("json", "hdf5"):
            if fmt == "hdf5" and util.find_spec("h5py") is None:
                records[fmt] = {"status": "unavailable", "reason": "h5py is absent"}
                continue
            src = adapter.export_input_bundle(
                Path(tmp) / f"input.{fmt}", gf, cfg, mc_settings={"random_seed": SEED}
            )
            meta, arrays = adapter.read_input_bundle(src)
            dst = adapter.write_output_bundle(Path(tmp) / f"output.{fmt}", gf, CONTROL)
            decoded = adapter.import_output_bundle(dst)
            other = decoded.greens_function
            errors = {
                "input_frequency": _max_abs(arrays["omega_n_ev"] - iw.values_ev),
                "input_g0": _max_abs(arrays["bath_G0"] - gf.bath_G0),
                "input_delta": _max_abs(arrays["hybridization_Delta"] - gf.hybridization_Delta),
                "output_frequency": _max_abs(other.grid.values_ev - iw.values_ev),
                **{
                    f"output_{k}": _max_abs(getattr(other, k) - getattr(gf, k))
                    for k in (
                        "local_G",
                        "self_energy_Sigma",
                        "bath_G0",
                        "hybridization_Delta",
                        "sigma_inf_ev",
                    )
                },
            }
            metadata_equal = (
                decoded.provenance == CONTROL
                and meta["provenance"] == CONTROL.to_dict()
                and other.basis == gf.basis
                and other.grid.beta_ev_inv == cfg.beta_ev_inv
                and meta["mc_settings"]["random_seed"] == SEED
                and meta["beta_ev_inv"] == cfg.beta_ev_inv
            )
            records[fmt] = {
                "schema": meta["schema"],
                "status": "passed" if metadata_equal and max(errors.values()) == 0 else "failed",
                "max_abs_errors": errors,
                "metadata_match": metadata_equal,
            }
    return records


def external_solvers_and_doctor():
    modules = ("triqs", "triqs_cthyb", "triqs_dft_tools")
    capabilities = (
        "full_dmft_solver_internal",
        "band_structure_arpes_model",
        "dynamical_screening_rixs_vertex",
    )
    doctor = run_platform_doctor()
    return {
        "local": {
            "host_os": platform.system(),
            "evidence": "importlib.util.find_spec in the driver interpreter",
            "packages": {p: "available" if util.find_spec(p) is not None else "unavailable" for p in modules},
            "cthyb_adapter_available": mc.TRIQSCTHYBAdapter.is_available(),
        },
        "phy-gpus": {
            "packages": dict.fromkeys(modules, "unavailable"),
            "independently_probed": False,
            "evidence": "Runtime status supplied in the Slice 7C specification. No remote probe transcript is bundled.",
        },
        "offline_bundle_fixture": "Native ED input/output protocol fixture. No CT-HYB Monte Carlo worker was run.",
        "offline_bundle_roundtrips": _bundle_roundtrips(),
        "doctor_optional_packages": {p: doctor["optional_packages"][p] for p in modules},
        "doctor_capability_matrix": {c: doctor["capability_matrix"][c] for c in capabilities},
    }


def run_benchmark():
    sources = [
        Path(__file__).resolve(),
        *(ROOT / "src/mattercu/correlated").glob("*.py"),
        *(
            ROOT / p
            for p in (
                ND_HR,
                LA_SOURCE,
                "src/mattercu/constants.py",
                "src/mattercu/contracts/correlated.py",
                "src/mattercu/contracts/_platform_records.py",
                "src/mattercu/electronic/wannier90.py",
                "src/mattercu/hamiltonian/hubbard.py",
                "src/mattercu/platform/registry.py",
                "src/mattercu/spectroscopy/kpath.py",
            )
        ),
    ]
    return {
        "metadata": {
            "schema": "mattercu.s7.correlated.v1",
            "seed": SEED,
            "blas_threads": 1,
            "float_significant_digits": 12,
            "python": platform.python_version(),
            "versions": {p: metadata.version(p) for p in ("numpy", "scipy", "h5py") if util.find_spec(p)},
            "source_sha256": {
                p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sources
            },
        },
        "exact_limits": {
            "noninteracting_anderson": _free_anderson(),
            "hubbard_atom": {"half_filled": _hubbard_atom(1.2), "doped": _hubbard_atom(0.32)},
            "kanamori_atom": _kanamori_atom(),
            "double_counting": _double_counting(),
        },
        "bethe_dmft": bethe_dmft(),
        "material_models": material_models(),
        "analytic_continuation": analytic_continuation(),
        "dynamical_screening_and_boundaries": dynamical_screening_and_boundaries(),
        "external_solvers_and_doctor": external_solvers_and_doctor(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    output = parser.parse_args().output
    payload = json.dumps(_canonical(run_benchmark()), sort_keys=True, allow_nan=False, indent=2) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete archive, even when interrupted or two drivers share a destination.
    with TemporaryDirectory(dir=output.parent) as staging:
        path = Path(staging) / output.name
        path.write_bytes(payload.encode("utf-8"))
        path.replace(output)
    print(f"{sha256(payload.encode('utf-8')).hexdigest()}  {output}")


if __name__ == "__main__":
    main()
