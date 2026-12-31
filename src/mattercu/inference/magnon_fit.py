"""Profile fits of energy-calibrated magnetic RIXS scans. All energies are meV."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.special import voigt_profile

from mattercu.constants import KB_MEV_PER_K
from mattercu.rixs.secno_closure import _FWHM, _resolution_convolution, _thermal_response
from mattercu.spectroscopy.square_magnon import hubbard_magnons, square_magnons


@dataclass(frozen=True)
class MagnonScan:
    """One spectrum, zero registered at the elastic peak. sigma is absolute 1σ."""

    q_rlu: tuple[float, float] | tuple[float, float, float]
    loss_mev: np.ndarray
    intensity: np.ndarray
    resolution_fwhm_mev: float
    temperature_k: float
    sigma: np.ndarray | float | None = None
    phonon_mev: float | None = None  # fixed energy, resolution-limited Stokes pair
    continuum: np.ndarray | None = None  # measured shape, on the detector grid


@dataclass(frozen=True)
class FittedSpectrum:
    magnetic: np.ndarray
    elastic: np.ndarray
    background: np.ndarray
    residual: np.ndarray  # measurement minus sum of components
    phonon: np.ndarray | None = None
    continuum: np.ndarray | None = None


@dataclass(frozen=True)
class MagnonFit:
    """Scan arrays follow input order. Covariance follows parameters insertion order."""

    parameters: dict[str, float]
    stderr: dict[str, float]
    covariance: np.ndarray
    omega0_mev: np.ndarray
    gamma_mev: np.ndarray
    omega0_stderr_mev: np.ndarray
    gamma_stderr_mev: np.ndarray
    z_q: np.ndarray | None
    derived_mev: dict[str, float]
    derived_stderr_mev: dict[str, float]
    spectra: tuple[FittedSpectrum, ...]
    dof: int
    rss: float  # weighted when sigma supplied
    issues: tuple[str, ...]
    magnetic_area: np.ndarray | None = None  # trapezoidal integral on each observed grid
    line_covariance: np.ndarray | None = None  # all poles, all gammas, all areas in input order

    @property
    def secno_gamma_mev(self):
        """Damping coefficient of -iγω in Yan et al., arXiv:2507.18373, Eq. (2)."""
        return 2 * self.gamma_mev


def _profile(scan, order, elastic):
    """Eliminate scan-local background and nonnegative peak amplitudes at each step."""
    x = np.asarray(scan.loss_mev, dtype=float)
    y = np.asarray(scan.intensity, dtype=float)
    width = scan.resolution_fwhm_mev / _FWHM
    kbt = KB_MEV_PER_K * scan.temperature_k
    peaks = 1 + int(elastic is not None) + int(scan.phonon_mev is not None) + int(scan.continuum is not None)
    if (
        x.ndim != 1
        or x.shape != y.shape
        or x.size <= peaks + order + 1
        or not np.isfinite([x, y]).all()
        or np.any(np.diff(x) <= 0)
    ):
        raise ValueError("Need aligned finite intensities on a strictly increasing energy grid.")
    if not np.isfinite([width, kbt]).all() or width < 0 or kbt < 0:
        raise ValueError("Require finite nonnegative resolution and temperature.")
    if width == 0 and elastic in (0, "fit"):
        raise ValueError("A zero-width elastic line is undefined on a sampled grid.")
    sigma = np.broadcast_to(1.0 if scan.sigma is None else scan.sigma, y.shape).astype(float)
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Every sigma must be finite and positive.")
    background = np.vander((x - x.mean()) / np.ptp(x), order + 1, increasing=True)
    lower = np.r_[np.zeros(peaks), np.full(order + 1, -np.inf)]
    target = y / sigma
    fixed = {}
    if scan.phonon_mev is not None:
        e = float(scan.phonon_mev)
        if width == 0 or not np.isfinite(e) or e <= 0 or not x[0] <= e <= x[-1]:
            raise ValueError("A phonon needs positive resolution and positive energy in the measured window.")
        fixed["phonon"] = voigt_profile(x - e, width, 0)
        if kbt > 0:
            fixed["phonon"] += np.exp(-e / kbt) * voigt_profile(x + e, width, 0)
    if scan.continuum is not None:
        template = np.asarray(scan.continuum, float)
        if template.shape != x.shape or not np.isfinite(template).all() or np.any(template < 0):
            raise ValueError("Expected a finite nonnegative continuum on the same energy grid.")
        fixed["continuum"] = template
    # Detector-window integral with trapezoidal weights, including irregular grids.
    bins = np.diff(x) / 2
    weights = np.r_[bins, 0.0] + np.r_[0.0, bins]

    @lru_cache(maxsize=4)
    def solve(omega, gamma, hwhm):
        def intrinsic(w):
            return _thermal_response(w, omega, gamma, 1.0, kbt, True)

        magnetic = _resolution_convolution(x, intrinsic, width, omega, gamma) if width else intrinsic(x)
        columns = [magnetic]
        if hwhm is not None:
            columns.append(voigt_profile(x, width, hwhm))
        extra = {key: len(columns) + i for i, key in enumerate(fixed)}
        design = np.column_stack([*columns, *fixed.values(), background]) / sigma[:, None]
        norms = np.linalg.norm(design, axis=0)
        if np.any(norms == 0):
            raise ValueError("A fitted component has no support on this energy grid.")
        design /= norms
        opt = lsq_linear(design, target, bounds=(lower, np.inf), method="bvls")
        if not opt.success or np.linalg.matrix_rank(design) != design.shape[1]:
            raise ValueError("Unresolved peak or background components.")
        components = design * opt.x * sigma[:, None]
        residual = y - components.sum(axis=1)
        spectrum = FittedSpectrum(
            components[:, 0],
            components[:, 1] if hwhm is not None else np.zeros_like(x),
            components[:, peaks:].sum(axis=1),
            residual,
            **{key: components[:, index] for key, index in extra.items()},
        )
        # Local amplitude covariance conditional on the nonlinear parameters.
        # Project out elastic / background / other fitted components as well.
        area_per_unit = weights @ magnetic / norms[0]
        cond_var = area_per_unit**2 * np.linalg.norm(np.linalg.pinv(design)[0]) ** 2
        return (
            residual / sigma,
            spectrum,
            int(np.count_nonzero(opt.active_mask)),
            float(weights @ spectrum.magnetic),
            float(cond_var),
        )

    return solve


def _damping_basis(q, damping, groups):
    if damping == "constant":
        return np.ones((len(q), 1)), ["gamma_mev"]
    if damping == "lattice":
        a, b = np.cos(2 * np.pi * q.T)
        f = ((a - b) / 2) ** 2
        return np.column_stack((1 - f, f)), ["gamma_diagonal_mev", "gamma_x_mev"]
    if damping == "per_q":
        return np.eye(max(groups) + 1)[groups], [f"gamma_{i}_mev" for i in range(max(groups) + 1)]
    raise ValueError("damping must be constant, lattice or per_q")


def _uncertainty(opt, transform, dof, absolute, issues):
    """Delta method for transformed fit parameters and scan-resolved pole and width."""
    jac = opt.jac
    scale = np.linalg.norm(jac, axis=0)
    scale[scale == 0] = 1
    _, singular, vt = np.linalg.svd(jac / scale, full_matrices=False)
    if singular[-1] <= 1e-7 * singular[0]:
        issues.append("rank deficient or ill-conditioned fit")
    if opt.active_mask.any():
        issues.append("nonlinear parameter on a bound")
    n = len(transform(opt.x))
    if issues:
        return np.full((n, n), np.nan)
    inv = (vt.T / singular) / scale[:, None]
    if not absolute:
        inv *= np.sqrt(2 * opt.cost / dof)
    steps = np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(opt.x), 1)
    deriv = np.column_stack(
        [(transform(opt.x + d) - transform(opt.x - d)) / (2 * h) for d, h in zip(np.diag(steps), steps)]
    )
    factors = deriv @ inv
    return factors @ factors.T


def _dispersion_model(q, groups, model, initial, zc, hopping_ratios, mesh):
    """Build the dispersion callable and bounds in optimizer coordinates."""
    n_q = max(groups) + 1
    derived = []
    if model == "free":
        names = [f"omega0_{i}_mev" for i in range(n_q)]
        start = np.broadcast_to(initial, (n_q,))
        lo, hi = np.full(n_q, 0.01), np.full(n_q, np.inf)

        def dispersion(p):
            return p[groups], None, ()

    elif model in ("j1j2", "hubbard"):
        if n_q < 2:
            raise ValueError("A two-parameter dispersion needs multiple momenta.")
        first, second = initial
        if first <= 0:
            raise ValueError("Initial J1 or t must be positive.")
        if model == "j1j2":
            names = ["j1_mev", "j2_mev"]
            start = [first, second / first]
            lo, hi = [0.01, -np.inf], [np.inf, 0.49999]

            def dispersion(p):
                modes = square_magnons(q, p[0], p[0] * p[1], zc=1.0 if zc is None else zc)
                return modes.omega0_mev, modes.z_q, ()

        else:
            names = ["t_mev", "u_over_t"]
            derived = ["U", "tp", "tpp", "J1", "J2", "J3", "ring"]
            start = [first, second]
            tp, tpp = hopping_ratios
            stiffness = 1 - 2 * tp**2 - 4 * tpp**2
            if stiffness <= 0:
                raise ValueError("Hopping ratios destabilize the bare Néel state.")
            lo, hi = [0.01, max(5.0, np.sqrt(12 / stiffness) * 1.001)], [np.inf, np.inf]

            def dispersion(p):
                modes = hubbard_magnons(q, p[0], p[1], tp_over_t=tp, tpp_over_t=tpp, mesh=mesh)
                energies = (p[0] * p[1], p[0] * tp, p[0] * tpp, *modes.exchange_mev)
                return modes.omega0_mev, modes.z_q, energies
    else:
        raise ValueError("model must be free, j1j2 or hubbard")

    return dispersion, names, derived, start, lo, hi


def fit_magnon_spectra(
    scans: Sequence[MagnonScan],
    *,
    model: str,
    initial="auto",
    gamma_mev=None,
    damping: str = "constant",
    background_order: int = 2,
    elastic_hwhm_mev=0.0,
    zc: float | None = None,
    hopping_ratios=(-0.4, 0.2),
    mesh: int = 64,
    max_nfev: int = 200,
    omega_bounds_mev: tuple[float, float] | None = None,
    gamma_bounds_mev: tuple[float, float] = (0.01, np.inf),
) -> MagnonFit:
    """Fit all bins at once with a common dispersion and profiled scan amplitudes.

    initial is (J1, J2) in meV for "j1j2", (t in meV, U/t) for "hubbard",
    a scalar / one energy per distinct q in first-seen order for "free",
    or "auto" to seed from the frozen closed-form spectroscopy heuristic
    (:func:`mattercu.inference.magnon_init.estimate_magnon_initial_params`)
    before deterministic nonlinear least-squares refinement.
    j1j2 defaults to bare LSWT (zc=1). Hubbard always solves for Z(q).
    gamma_mev multiplies -2iω, as in compute_dynamical_magnetic_rixs (defaults
    to 40.0 for explicit initial values, or the heuristic estimate when
    initial="auto" / gamma_mev="auto").
    Damping may be constant, per_q, or lattice (diagonal and X endpoints).
    In free mode, equal (H,K,L) share poles and per_q widths across repeats.
    Use all pairs or all triples. The exchange models require 2D q.
    Fixed scan-local phonons and continuum templates have nonnegative amplitudes.
    line_covariance is a local approximation for the poles, widths and observed
    convolved areas, without calibration or model-selection uncertainty.
    Set background_order=-1 and elastic_hwhm_mev=None for subtracted data.
    Otherwise the elastic Voigt uses the experimental Gaussian FWHM and
    a fixed Lorentzian HWHM or a shared fitted one ("fit").
    """
    if not scans or not isinstance(background_order, int) or background_order not in (-1, 0, 1, 2):
        raise ValueError("Need scans and background_order in {-1, 0, 1, 2}.")
    if zc is not None and model != "j1j2":
        raise ValueError("Only j1j2 accepts a fixed zc.")
    q = np.asarray([s.q_rlu for s in scans], dtype=float)
    if q.ndim != 2 or q.shape[1] not in (2, 3) or not np.isfinite(q).all():
        raise ValueError("Expected one finite (h,k) or (h,k,l) per spectrum.")
    if q.shape[1] == 3 and model != "free":
        raise ValueError("Only the free model accepts 3D q. Exchange dispersions are in-plane.")
    if omega_bounds_mev is not None and model != "free":
        raise ValueError("omega_bounds_mev requires the free model.")
    for bounds in (omega_bounds_mev, gamma_bounds_mev):
        if bounds is not None and not 0 < bounds[0] < bounds[1]:
            raise ValueError("Fit bounds must be positive and strictly increasing.")
    absolute = scans[0].sigma is not None
    if any((s.sigma is not None) != absolute for s in scans):
        raise ValueError("Supply sigma for every scan or omit it for all.")
    fit_width = elastic_hwhm_mev == "fit"
    if not fit_width and elastic_hwhm_mev is not None:
        if isinstance(elastic_hwhm_mev, str) or not np.isfinite(elastic_hwhm_mev) or elastic_hwhm_mev < 0:
            raise ValueError("Invalid elastic HWHM.")
    solvers = [_profile(s, background_order, elastic_hwhm_mev) for s in scans]
    unique = {}
    groups = np.array([unique.setdefault(tuple(row), len(unique)) for row in q])
    basis, widths = _damping_basis(q[:, :2], damping, groups)
    if np.linalg.matrix_rank(basis) < len(widths):
        raise ValueError("The momentum coverage cannot distinguish these damping parameters.")

    auto_initial = isinstance(initial, str) and initial == "auto"
    auto_gamma = isinstance(gamma_mev, str) and gamma_mev == "auto"
    if isinstance(initial, str) and not auto_initial:
        raise ValueError(f"Unsupported string initial={initial!r}; expected 'auto' or numeric values.")
    if isinstance(gamma_mev, str) and not auto_gamma:
        raise ValueError(f"Unsupported string gamma_mev={gamma_mev!r}; expected 'auto' or numeric values.")

    resolved_initial = initial
    resolved_gamma = 40.0 if (gamma_mev is None and not auto_initial) else gamma_mev

    if auto_initial or auto_gamma:
        if model not in ("free", "j1j2", "hubbard"):
            raise ValueError("model must be free, j1j2 or hubbard")
        n_q = max(groups) + 1
        if model in ("j1j2", "hubbard") and n_q < 2:
            raise ValueError("A two-parameter dispersion needs multiple momenta.")
        from mattercu.inference.magnon_init import estimate_magnon_initial_params

        guess = estimate_magnon_initial_params(
            scans,
            model=model,
            zc=zc,
            subtracted=(background_order == -1 and elastic_hwhm_mev is None),
            hopping_ratios=hopping_ratios,
        )
        if auto_initial:
            if model == "j1j2":
                assert guess.j1_mev is not None and guess.j2_mev is not None
                resolved_initial = (guess.j1_mev, guess.j2_mev)
            elif model == "hubbard":
                assert guess.t_mev is not None and guess.u_over_t is not None
                resolved_initial = (guess.t_mev, guess.u_over_t)
            else:
                w0_scan = np.asarray(guess.omega0_mev, dtype=float)
                w0_q = np.array([float(np.median(w0_scan[groups == g])) for g in range(n_q)], dtype=float)
                if omega_bounds_mev is not None:
                    lo_w, hi_w = float(omega_bounds_mev[0]), float(omega_bounds_mev[1])
                    hi_clip = hi_w - 1e-6 if np.isfinite(hi_w) else np.inf
                    w0_q = np.clip(w0_q, lo_w + 1e-6, hi_clip)
                resolved_initial = w0_q
        if auto_gamma or (auto_initial and gamma_mev is None):
            lo_g, hi_g = float(gamma_bounds_mev[0]), float(gamma_bounds_mev[1])
            hi_g_clip = hi_g - 1e-6 if np.isfinite(hi_g) else np.inf
            if damping == "per_q":
                g_scan = np.asarray(guess.gamma_per_scan_mev, dtype=float)
                g_q = np.array([float(np.median(g_scan[groups == g])) for g in range(n_q)], dtype=float)
                resolved_gamma = np.clip(g_q, lo_g + 1e-6, hi_g_clip)
            else:
                resolved_gamma = float(np.clip(guess.gamma_mev, lo_g + 1e-6, hi_g_clip))

    dispersion, names, derived, start, lo, hi = _dispersion_model(
        q, groups, model, resolved_initial, zc, hopping_ratios, mesh
    )
    count = len(names)
    names += widths
    start = np.r_[start, np.broadcast_to(resolved_gamma, (len(widths),))]
    if fit_width:
        names.append("elastic_hwhm_mev")
        start = np.r_[start, 3.0]
    if omega_bounds_mev is not None:
        lo, hi = (np.full(count, bound) for bound in omega_bounds_mev)
    lower = np.r_[lo, np.full(len(widths), gamma_bounds_mev[0])]
    if fit_width:
        lower = np.r_[lower, 0.0]
    upper = np.r_[hi, np.full(len(widths), gamma_bounds_mev[1])]
    if fit_width:
        upper = np.r_[upper, np.inf]
    if not np.isfinite(start).all() or np.any(start < lower) or np.any(start > upper):
        raise ValueError("Initial parameters outside the supported domain.")
    n_local = 1 + int(elastic_hwhm_mev is not None) + background_order + 1
    dof = sum(
        len(s.intensity) - n_local - int(s.phonon_mev is not None) - int(s.continuum is not None)
        for s in scans
    ) - len(start)
    if dof <= 0:
        raise ValueError("Too few energy bins for this fit.")

    def outputs(p):
        omega, z, energies = dispersion(p)
        if np.any(omega <= 0):
            raise ValueError("The DHO requires a positive pole. Exclude Goldstone points.")
        gamma = basis @ p[count : count + len(widths)]
        return omega, gamma, z, energies

    def transform(p):
        omega, gamma, _, energies = outputs(p)
        physical = p.copy()
        if model == "j1j2":
            physical[1] *= p[0]
        areas = [row[3] for row in evaluate(p)]
        return np.r_[physical, energies, omega, gamma, areas]

    def evaluate(p):
        omega, gamma, _, _ = outputs(p)
        hwhm = p[-1] if fit_width else elastic_hwhm_mev
        return [solve(w, g, hwhm) for solve, w, g in zip(solvers, omega, gamma)]

    # Absolute termination criteria must not depend on arbitrary intensity units.
    scale = 1.0 if absolute else max(np.max(np.abs(s.intensity)) for s in scans) or 1.0

    def residual(p):
        return np.concatenate([row[0] for row in evaluate(p)]) / scale

    opt = least_squares(
        residual, start, bounds=(lower, upper), x_scale="jac", jac="3-point", max_nfev=max_nfev
    )
    if not opt.success:
        raise RuntimeError(f"Magnon fit failed: {opt.message}")
    rows = evaluate(opt.x)
    active = sum(row[2] for row in rows)
    issues = ["peak amplitude on a bound"] if active else []
    dof += active
    cov = _uncertainty(opt, transform, dof, absolute, issues)
    # Total area variance = profiled parameter variance + scan-local amplitude variance.
    n = len(scans)
    var_scale = 1.0 if absolute else 2 * opt.cost * scale**2 / dof
    cov[-n:, -n:] += np.diag([row[4] * var_scale for row in rows])
    errors = np.sqrt(np.diag(cov))
    k = len(names)
    j = k + len(derived)
    omega, gamma, z, energies = outputs(opt.x)
    return MagnonFit(
        parameters=dict(zip(names, transform(opt.x)[:k])),
        stderr=dict(zip(names, errors[:k])),
        covariance=cov[:k, :k],
        omega0_mev=omega,
        gamma_mev=gamma,
        omega0_stderr_mev=errors[j : j + len(q)],
        gamma_stderr_mev=errors[j + n : j + 2 * n],
        magnetic_area=np.array([row[3] for row in rows]),
        line_covariance=cov[j:, j:],
        z_q=z,
        derived_mev=dict(zip(derived, energies)),
        derived_stderr_mev=dict(zip(derived, errors[k:j])),
        spectra=tuple(row[1] for row in rows),
        dof=dof,
        rss=float(2 * opt.cost * scale**2),
        issues=tuple(issues),
    )
