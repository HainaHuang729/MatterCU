"""Fast resolution-convolved DHO spectrum profiler and nonlinear joint fitter for RIXS audits."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.special import voigt_profile

from mattercu.constants import KB_MEV_PER_K
from mattercu.inference.magnon_fit import MagnonScan
from mattercu.inference.magnon_init import estimate_magnon_initial_params
from mattercu.rixs.secno_closure import _FWHM, _resolution_convolution, _thermal_response
from .audit_models import (
    AssumptionFitRow,
    LoadedSpectrum,
    ModelFitSummary,
    dispersion_j1j2,
    dispersion_j1j2jperp,
)


# ---------------------------------------------------------------------------
# Fast exact-equivalent DHO spectrum profiler & nonlinear solver
# ---------------------------------------------------------------------------


class _ScanWorkspace:
    """Precomputed scan-local workspace for exact DHO convolution + linear profiling."""

    def __init__(
        self,
        scan: MagnonScan,
        *,
        background_order: int,
        elastic_hwhm_mev: float | None,
        energy_shift_mev: float = 0.0,
    ) -> None:
        self.x = np.asarray(scan.loss_mev, dtype=float) + float(energy_shift_mev)
        self.y = np.asarray(scan.intensity, dtype=float)
        self.has_sigma = scan.sigma is not None
        self.sigma = np.broadcast_to(1.0 if scan.sigma is None else scan.sigma, self.y.shape).astype(float)
        self.target = self.y / self.sigma
        self.width = float(scan.resolution_fwhm_mev) / _FWHM
        self.kbt = KB_MEV_PER_K * float(scan.temperature_k)
        self.background_order = int(background_order)
        self.elastic_hwhm_mev = elastic_hwhm_mev

        self.elastic_col: np.ndarray | None = None
        if elastic_hwhm_mev is not None and self.width > 0:
            ec = voigt_profile(self.x, self.width, float(elastic_hwhm_mev)) / self.sigma
            en = float(np.linalg.norm(ec))
            if en > 0:
                self.elastic_col = ec / en

        self.bg_cols: np.ndarray | None = None
        if background_order >= 0:
            span = float(np.ptp(self.x)) or 1.0
            v = np.vander((self.x - float(np.mean(self.x))) / span, background_order + 1, increasing=True)
            bw = v / self.sigma[:, None]
            norms = np.linalg.norm(bw, axis=0)
            norms[norms == 0] = 1.0
            self.bg_cols = bw / norms

        self.n_local = 1 + int(self.elastic_col is not None) + (background_order + 1 if background_order >= 0 else 0)
        self._cache: dict[tuple[float, float], np.ndarray] = {}

    def convolved_dho(self, omega0: float, gamma: float) -> np.ndarray:
        w0 = float(omega0)
        g = float(gamma)
        key = (w0, g)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        def intrinsic(w: np.ndarray) -> np.ndarray:
            return _thermal_response(w, w0, g, 1.0, self.kbt, True)

        conv = _resolution_convolution(self.x, intrinsic, self.width, w0, g) if self.width > 0 else intrinsic(self.x)
        if len(self._cache) > 256:
            self._cache.clear()
        self._cache[key] = conv
        return conv

    def weighted_residual(self, omega0: float, gamma: float) -> np.ndarray:
        """Return (y - y_hat) / sigma with nonnegative peak amplitude(s) profiled out."""
        m = self.convolved_dho(omega0, gamma)
        mw = m / self.sigma
        mn = float(np.linalg.norm(mw))
        if mn <= 0 or not math.isfinite(mn):
            return self.target.copy()
        mw_u = mw / mn

        # Fast closed-form path for subtracted spectra (pure magnetic peak).
        if self.elastic_col is None and self.bg_cols is None:
            amp = max(0.0, float(np.dot(mw_u, self.target)))
            return self.target - amp * mw_u

        # Small active-set NNLS over 1 or 2 constrained peak columns + unconstrained polynomial bg.
        cols = [mw_u]
        if self.elastic_col is not None:
            cols.append(self.elastic_col)
        n_nonneg = len(cols)
        if self.bg_cols is not None:
            cols.append(self.bg_cols)
        design = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(design, self.target, rcond=None)
        if np.all(coef[:n_nonneg] >= 0.0):
            return self.target - design @ coef

        # Exhaustive active-set check on the 1 or 2 nonnegative columns (exact BVLS solution).
        best_res = None
        best_rss = float("inf")
        n_bg = design.shape[1] - n_nonneg
        bg_indices = list(range(n_nonneg, n_nonneg + n_bg))
        for mask in range(1 << n_nonneg):
            active_nn = [i for i in range(n_nonneg) if (mask >> i) & 1]
            idx = active_nn + bg_indices
            if not idx:
                res = self.target
                rss = float(np.dot(res, res))
            else:
                sub = design[:, idx]
                c_sub, *_ = np.linalg.lstsq(sub, self.target, rcond=None)
                if np.any(c_sub[: len(active_nn)] < -1e-12):
                    continue
                c_sub[: len(active_nn)] = np.maximum(c_sub[: len(active_nn)], 0.0)
                res = self.target - sub @ c_sub
                rss = float(np.dot(res, res))
            if rss < best_rss:
                best_rss = rss
                best_res = res
        return best_res if best_res is not None else self.target.copy()


def _estimate_initial_j1(
    spectra: Sequence[LoadedSpectrum],
    *,
    zc: float,
    subtracted: bool,
) -> float:
    """Fast scale-invariant initial J1 estimate from rough magnetic peak maxima."""
    ratios = []
    q_hk = np.array([[sp.h, sp.k] for sp in spectra], dtype=float)
    w_unit = dispersion_j1j2(q_hk, 1.0, 0.0, zc=zc)
    for sp, wu in zip(spectra, w_unit):
        x = sp.scan.loss_mev
        y = sp.scan.intensity
        lo = 10.0 if subtracted else max(25.0, 0.65 * sp.scan.resolution_fwhm_mev)
        mask = x >= lo
        if not np.any(mask):
            mask = x > 0
        if not np.any(mask):
            continue
        e_pk = float(x[mask][int(np.argmax(y[mask]))])
        if wu > 0.25 and e_pk > 10.0:
            ratios.append(e_pk / float(wu))
    if not ratios:
        return 60.0
    return float(np.clip(np.median(ratios), 8.0, 260.0))


def _estimate_heuristic_initial_params(
    spectra: Sequence[LoadedSpectrum],
    *,
    zc: float,
    subtracted: bool,
) -> dict[str, float]:
    """Return closed-form heuristic initial (J1, J2, gamma) seed for `_fit_joint_model`."""
    guess = estimate_magnon_initial_params(
        [sp.scan for sp in spectra],
        model="j1j2",
        zc=zc,
        subtracted=subtracted,
    )
    return guess.as_audit_dict()


def _estimate_initial_gap(
    spectra: Sequence[LoadedSpectrum],
    *,
    j1_est: float,
    zc: float,
    subtracted: bool,
) -> float:
    """Estimate rough low-q energy excess for initializing Delta / J_perp."""
    q_hk = np.array([[sp.h, sp.k] for sp in spectra], dtype=float)
    w_2d = dispersion_j1j2(q_hk, j1_est, 0.0, zc=zc)
    excess_sq = []
    for sp, w2 in zip(spectra, w_2d):
        if math.hypot(sp.h, sp.k) > 0.18:
            continue
        x = sp.scan.loss_mev
        y = sp.scan.intensity
        lo = 10.0 if subtracted else max(25.0, 0.65 * sp.scan.resolution_fwhm_mev)
        mask = x >= lo
        if not np.any(mask):
            continue
        e_pk = float(x[mask][int(np.argmax(y[mask]))])
        if e_pk > w2:
            excess_sq.append(max(0.0, e_pk * e_pk - float(w2) * float(w2)))
    if not excess_sq:
        return 25.0
    return float(np.clip(math.sqrt(float(np.median(excess_sq))), 8.0, 120.0))


def _local_param_stderr(
    opt: Any,
    param_names: Sequence[str],
    transform_fn: Callable[[np.ndarray], np.ndarray],
    *,
    dof: int,
    has_uncertainties: bool,
    scale: float,
) -> dict[str, float | None]:
    """Compute local 1-sigma uncertainties via SVD delta method; None if ill-conditioned."""
    jac = opt.jac
    if hasattr(jac, "toarray"):
        jac = jac.toarray()
    jac = np.asarray(jac, dtype=float)
    if jac.ndim != 2 or jac.shape[1] == 0 or not np.isfinite(jac).all():
        return {name: None for name in param_names}
    col_scale = np.linalg.norm(jac, axis=0)
    col_scale[col_scale == 0] = 1.0
    try:
        _, svals, vt = np.linalg.svd(jac / col_scale, full_matrices=False)
    except np.linalg.LinAlgError:
        return {name: None for name in param_names}
    if svals.size == 0 or svals[0] <= 0 or svals[-1] <= 1e-7 * svals[0]:
        return {name: None for name in param_names}
    inv = (vt.T / svals) / col_scale[:, None]
    # opt residuals were divided by `scale`; restore raw / weighted variance scale.
    inv = inv / scale
    if not has_uncertainties and dof > 0:
        inv = inv * math.sqrt(max(2.0 * float(opt.cost) * scale * scale / dof, 0.0))

    x0 = np.asarray(opt.x, dtype=float)
    steps = np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(x0), 1.0)
    f0 = transform_fn(x0)
    deriv = np.zeros((len(f0), len(x0)), dtype=float)
    for j in range(len(x0)):
        d = np.zeros_like(x0)
        d[j] = steps[j]
        try:
            fp = transform_fn(x0 + d)
            fm = transform_fn(x0 - d)
            deriv[:, j] = (fp - fm) / (2.0 * steps[j])
        except ValueError:
            deriv[:, j] = (transform_fn(x0 + d) - f0) / steps[j]
    cov = (deriv @ inv) @ (deriv @ inv).T
    diag = np.diag(cov)
    out: dict[str, float | None] = {}
    for name, var in zip(param_names, diag):
        out[name] = float(math.sqrt(var)) if (math.isfinite(var) and var >= 0) else None
    return out


def _fit_joint_model(
    spectra: Sequence[LoadedSpectrum],
    *,
    fit_name: str,
    model_kind: str,
    initial_params: dict[str, float],
    zc: float = 1.18,
    damping: str = "constant",
    background_order: int = -1,
    elastic_hwhm_mev: float | None = None,
    energy_shift_mev: float = 0.0,
    fixed_j2_mev: float | None = None,
    fixed_jperp_mev: float | None = None,
    gamma_bounds: tuple[float, float] = (2.0, 280.0),
    max_nfev: int = 120,
    ftol: float = 1e-6,
    xtol: float = 1e-6,
    use_heuristic_init: bool = False,
) -> ModelFitSummary:
    """Fast joint DHO-dispersion fitter supporting 2D J1-J2, 3D J1-J2-J_perp-Delta, and sparse per-q damping."""
    n = len(spectra)
    if use_heuristic_init:
        is_sub = background_order == -1 and elastic_hwhm_mev is None
        h_seed = _estimate_heuristic_initial_params(spectra, zc=zc, subtracted=is_sub)
        initial_params = {**initial_params, **h_seed}
    workspaces = [
        _ScanWorkspace(
            sp.scan,
            background_order=background_order,
            elastic_hwhm_mev=elastic_hwhm_mev,
            energy_shift_mev=energy_shift_mev,
        )
        for sp in spectra
    ]
    has_uncertainties = all(ws.has_sigma for ws in workspaces)
    q_hkl = np.array([[sp.h, sp.k, sp.l_rlu] for sp in spectra], dtype=float)

    unique_q: dict[tuple[float, float, float], int] = {}
    q_groups = np.array(
        [unique_q.setdefault((round(sp.h, 6), round(sp.k, 6), round(sp.l_rlu, 6)), len(unique_q)) for sp in spectra],
        dtype=int,
    )
    n_groups = len(unique_q)

    g_init = float(np.clip(initial_params.get("gamma_mev", 60.0), gamma_bounds[0] + 0.5, gamma_bounds[1] - 0.5))
    j1_init = float(np.clip(initial_params.get("j1_mev", 60.0), 3.0, 450.0))
    j2_init = float(initial_params.get("j2_mev", 0.0))
    ratio_init = float(np.clip(j2_init / max(j1_init, 1.0), -0.85, 0.44))
    jp_init = float(np.clip(initial_params.get("jperp_mev", 4.0), 0.0, 120.0))
    delta_init = float(np.clip(initial_params.get("delta_mev", 20.0), 0.0, 250.0))

    # Build dispersion coordinate mapping and physical parameter transform.
    is_3d = model_kind.startswith("j1j2jperp")
    if model_kind == "j1j2":
        disp_names, x0_disp, lo_disp, hi_disp = ["j1_mev", "j2_mev"], [j1_init, ratio_init], [1.0, -0.95], [500.0, 0.47]
    elif model_kind == "j1j2_null":
        disp_names, x0_disp, lo_disp, hi_disp = ["j1_mev"], [j1_init], [1.0], [500.0]
    elif model_kind == "j1j2_fixed_j2":
        assert fixed_j2_mev is not None
        fj2 = float(fixed_j2_mev)
        j1_lo = max(2.0, 2.0 * fj2 + 2.0)
        disp_names, x0_disp, lo_disp, hi_disp = ["j1_mev"], [max(j1_lo + 1.0, j1_init)], [j1_lo], [500.0]
    elif model_kind == "j1j2jperp_mixed":
        disp_names = ["j1_mev", "j2_mev", "jperp_mev", "delta_mev"]
        x0_disp, lo_disp, hi_disp = [j1_init, ratio_init, jp_init, delta_init], [1.0, -0.95, 0.0, 0.0], [500.0, 0.47, 150.0, 300.0]
    elif model_kind == "j1j2jperp_pure_jperp":
        disp_names = ["j1_mev", "j2_mev", "jperp_mev"]
        x0_disp, lo_disp, hi_disp = [j1_init, ratio_init, max(jp_init, 0.5)], [1.0, -0.95, 0.0], [500.0, 0.47, 150.0]
    elif model_kind == "j1j2jperp_pure_delta":
        disp_names = ["j1_mev", "j2_mev", "delta_mev"]
        x0_disp, lo_disp, hi_disp = [j1_init, ratio_init, max(delta_init, 1.0)], [1.0, -0.95, 0.0], [500.0, 0.47, 300.0]
    elif model_kind == "j1j2jperp_fixed_jperp":
        assert fixed_jperp_mev is not None
        fjp = max(0.0, float(fixed_jperp_mev))
        disp_names = ["j1_mev", "j2_mev", "delta_mev"]
        x0_disp, lo_disp, hi_disp = [j1_init, ratio_init, delta_init], [1.0, -0.95, 0.0], [500.0, 0.47, 300.0]
    else:
        raise ValueError(f"Unknown internal model_kind '{model_kind}'.")

    def disp_phys(pd: np.ndarray) -> dict[str, float]:
        j1 = float(pd[0])
        if model_kind == "j1j2":
            return {"j1_mev": j1, "j2_mev": float(pd[0] * pd[1])}
        if model_kind == "j1j2_null":
            return {"j1_mev": j1, "j2_mev": 0.0}
        if model_kind == "j1j2_fixed_j2":
            return {"j1_mev": j1, "j2_mev": fj2}
        j2 = float(pd[0] * pd[1])
        if model_kind == "j1j2jperp_mixed":
            return {"j1_mev": j1, "j2_mev": j2, "jperp_mev": float(pd[2]), "delta_mev": float(pd[3])}
        if model_kind == "j1j2jperp_pure_jperp":
            return {"j1_mev": j1, "j2_mev": j2, "jperp_mev": float(pd[2]), "delta_mev": 0.0}
        if model_kind == "j1j2jperp_pure_delta":
            return {"j1_mev": j1, "j2_mev": j2, "jperp_mev": 0.0, "delta_mev": float(pd[2])}
        return {"j1_mev": j1, "j2_mev": j2, "jperp_mev": fjp, "delta_mev": float(pd[2])}

    def disp_eval(pd: np.ndarray) -> np.ndarray:
        p = disp_phys(pd)
        if is_3d:
            return dispersion_j1j2jperp(q_hkl, p["j1_mev"], p["j2_mev"], p["jperp_mev"], p["delta_mev"], zc=zc)
        return dispersion_j1j2(q_hkl[:, :2], p["j1_mev"], p["j2_mev"], zc=zc)

    n_disp = len(x0_disp)
    if damping == "constant":
        x0_g = [g_init]
        lo_g = [gamma_bounds[0]]
        hi_g = [gamma_bounds[1]]
        n_g = 1
    elif damping == "per_q":
        x0_g = [g_init] * n_groups
        lo_g = [gamma_bounds[0]] * n_groups
        hi_g = [gamma_bounds[1]] * n_groups
        n_g = n_groups
    else:
        raise ValueError(f"Unsupported damping mode '{damping}'.")

    x0 = np.asarray(x0_disp + x0_g, dtype=float)
    lo = np.asarray(lo_disp + lo_g, dtype=float)
    hi = np.asarray(hi_disp + hi_g, dtype=float)
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)

    lengths = [len(ws.x) for ws in workspaces]
    offsets = np.cumsum([0] + lengths)
    total_bins = int(offsets[-1])
    n_local_total = sum(ws.n_local for ws in workspaces)
    dof = max(1, total_bins - n_local_total - len(x0))

    scale = 1.0 if has_uncertainties else (max(float(np.max(np.abs(ws.y))) for ws in workspaces) or 1.0)
    y_norm = math.sqrt(sum(float(np.dot(ws.y, ws.y)) for ws in workspaces)) or 1.0

    # Exploit block-diagonal sparsity when damping is per_q (10-15x faster Jacobians!).
    jac_sparsity = None
    if damping == "per_q":
        sp_mat = lil_matrix((total_bins, len(x0)), dtype=int)
        for c in range(n_disp):
            sp_mat[:, c] = 1
        for i, grp in enumerate(q_groups):
            sp_mat[offsets[i] : offsets[i + 1], n_disp + int(grp)] = 1
        jac_sparsity = sp_mat

    def eval_residuals(p: np.ndarray) -> np.ndarray:
        w0s = disp_eval(p[:n_disp])
        w0s = np.maximum(w0s, 1.0)
        gs = np.full(n, p[n_disp], dtype=float) if n_g == 1 else p[n_disp:][q_groups]
        parts = [ws.weighted_residual(float(w0), float(g)) for ws, w0, g in zip(workspaces, w0s, gs)]
        return np.concatenate(parts) / scale

    opt = least_squares(
        eval_residuals,
        x0,
        bounds=(lo, hi),
        x_scale="jac",
        jac="2-point",
        jac_sparsity=jac_sparsity,
        ftol=ftol,
        xtol=xtol,
        gtol=ftol,
        max_nfev=max_nfev,
    )

    p_best = opt.x
    phys = disp_phys(p_best[:n_disp])
    w0_best = disp_eval(p_best[:n_disp])
    g_best = np.full(n, float(p_best[n_disp])) if n_g == 1 else p_best[n_disp:][q_groups]
    phys["gamma_mev"] = float(np.median(g_best))

    weighted_res = opt.fun * scale
    rss = float(np.dot(weighted_res, weighted_res))
    raw_res_parts = [
        ws.weighted_residual(float(w0), float(g)) * ws.sigma
        for ws, w0, g in zip(workspaces, np.maximum(w0_best, 1.0), g_best)
    ]
    raw_res = np.concatenate(raw_res_parts)
    rms_res = float(math.sqrt(float(np.mean(raw_res**2))))
    norm_l2 = float(np.linalg.norm(raw_res) / y_norm)

    issues: list[str] = []
    if not opt.success:
        issues.append(f"NON_CONVERGED: {opt.message}")
    if np.any(opt.active_mask[:n_disp]):
        issues.append("dispersion_parameter_on_bound")

    # Compute local uncertainties for dispersion parameters (+ shared gamma when constant).
    se_names = list(disp_names) + (["gamma_mev"] if n_g == 1 else [])

    def _se_transform(p_vec: np.ndarray) -> np.ndarray:
        d_map = disp_phys(p_vec[:n_disp])
        vals = [d_map[k] for k in disp_names]
        if n_g == 1:
            vals.append(float(p_vec[n_disp]))
        return np.asarray(vals, dtype=float)

    stderr = _local_param_stderr(
        opt,
        se_names,
        _se_transform,
        dof=dof,
        has_uncertainties=has_uncertainties,
        scale=scale,
    )
    if (not stderr) or any(v is None or not math.isfinite(v) for v in stderr.values()):
        issues.append("ILL_CONDITIONED_COVARIANCE")

    return ModelFitSummary(
        name=fit_name,
        model="j1j2" if model_kind.startswith("j1j2") and "jperp" not in model_kind else "j1j2jperp",
        params=phys,
        stderr=stderr,
        rss=rss,
        dof=dof,
        reduced_chi2=(rss / dof) if has_uncertainties else None,
        rms_residual=rms_res,
        normalized_l2=norm_l2,
        omega0_mev=[float(v) for v in w0_best],
        gamma_mev=[float(v) for v in g_best],
        converged=bool(opt.success),
        nfev=int(opt.nfev),
        issues=issues,
    )


def fit_joint_model_safe_fallback(
    spectra: Sequence[LoadedSpectrum],
    *,
    fit_name: str = "safe_fallback",
    model_kind: str = "j1j2",
    baseline_initial_params: dict[str, float] | None = None,
    zc: float = 1.18,
    damping: str = "constant",
    background_order: int = -1,
    elastic_hwhm_mev: float | None = None,
    energy_shift_mev: float = 0.0,
    fixed_j2_mev: float | None = None,
    fixed_jperp_mev: float | None = None,
    gamma_bounds: tuple[float, float] = (2.0, 280.0),
    max_nfev: int = 120,
    ftol: float = 1e-6,
    xtol: float = 1e-6,
) -> tuple[ModelFitSummary, dict[str, Any]]:
    """Run deterministic refinement from both heuristic and baseline seeds, returning min(RSS).

    Final physics parameters always come from deterministic nonlinear least squares;
    the heuristic seed is strictly an initializer (`data_category="unverified_prediction"`).
    """
    is_sub = background_order == -1 and elastic_hwhm_mev is None
    guess = estimate_magnon_initial_params(
        [sp.scan for sp in spectra],
        model="j1j2",
        zc=zc,
        subtracted=is_sub,
    )
    if baseline_initial_params is None:
        j1_base = _estimate_initial_j1(spectra, zc=zc, subtracted=is_sub)
        base_init = {"j1_mev": j1_base, "j2_mev": 0.0, "gamma_mev": 55.0}
    else:
        base_init = dict(baseline_initial_params)
    heur_init = {**base_init, **guess.as_audit_dict()}

    common = dict(
        model_kind=model_kind,
        zc=zc,
        damping=damping,
        background_order=background_order,
        elastic_hwhm_mev=elastic_hwhm_mev,
        energy_shift_mev=energy_shift_mev,
        fixed_j2_mev=fixed_j2_mev,
        fixed_jperp_mev=fixed_jperp_mev,
        gamma_bounds=gamma_bounds,
        max_nfev=max_nfev,
        ftol=ftol,
        xtol=xtol,
    )
    heur_fit = _fit_joint_model(spectra, fit_name=f"{fit_name}_heuristic", initial_params=heur_init, **common)
    base_fit = _fit_joint_model(spectra, fit_name=f"{fit_name}_baseline", initial_params=base_init, **common)

    if heur_fit.converged and (not base_fit.converged or heur_fit.rss <= base_fit.rss):
        chosen, source = heur_fit, "heuristic"
    elif base_fit.converged:
        chosen, source = base_fit, "baseline"
    else:
        chosen, source = (heur_fit, "heuristic") if heur_fit.rss <= base_fit.rss else (base_fit, "baseline")

    diagnostics = {
        "selected_source": source,
        "heuristic_rss": float(heur_fit.rss),
        "baseline_rss": float(base_fit.rss),
        "heuristic_nfev": int(heur_fit.nfev),
        "baseline_nfev": int(base_fit.nfev),
        "heuristic_guess": guess.to_dict(),
    }
    return chosen, diagnostics


def _estimate_single_spectrum_init(
    sp: LoadedSpectrum,
    *,
    subtracted: bool,
) -> tuple[float, float]:
    """Scan-local heuristic initial guess (omega0, gamma) using ONLY this single spectrum."""
    x = sp.scan.loss_mev
    y = sp.scan.intensity
    res = max(float(sp.scan.resolution_fwhm_mev), 10.0)
    lo = 10.0 if subtracted else max(25.0, 0.65 * res)
    mask = x >= lo
    if not np.any(mask):
        mask = x > 0
    if not np.any(mask):
        return 95.0, 50.0
    xm = x[mask]
    ym = y[mask]
    pk_idx = int(np.argmax(ym))
    w_init = float(np.clip(float(xm[pk_idx]), 12.0, 340.0))
    # Estimate rough intrinsic width from FWHM above half-maximum minus instrument FWHM.
    y_max = float(ym[pk_idx])
    y_min = float(np.min(ym))
    half = y_min + 0.5 * (y_max - y_min)
    above = xm[ym >= half]
    if len(above) >= 2:
        obs_fwhm = float(above[-1] - above[0])
        g_est = 0.5 * math.sqrt(max(obs_fwhm**2 - res**2, 100.0))
        g_init = float(np.clip(g_est, 12.0, 160.0))
    else:
        g_init = 50.0
    return w_init, g_init


def _extract_individual_poles(
    spectra: Sequence[LoadedSpectrum],
    *,
    background_order: int,
    elastic_hwhm_mev: float | None,
    subtracted: bool = True,
    initial_omega: Sequence[float] | None = None,
    initial_gamma: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit each spectrum independently to extract (omega0_i, gamma_i, omega0_se_i, converged_i)."""
    poles = np.zeros(len(spectra), dtype=float)
    gammas = np.zeros(len(spectra), dtype=float)
    pole_ses = np.full(len(spectra), np.nan, dtype=float)
    converged_mask = np.zeros(len(spectra), dtype=bool)

    for i, sp in enumerate(spectra):
        ws = _ScanWorkspace(
            sp.scan,
            background_order=background_order,
            elastic_hwhm_mev=elastic_hwhm_mev,
        )
        scale = 1.0 if ws.has_sigma else (float(np.max(np.abs(ws.y))) or 1.0)
        w_loc, g_loc = _estimate_single_spectrum_init(sp, subtracted=subtracted)
        w_init = float(initial_omega[i]) if initial_omega is not None else w_loc
        w_init = float(np.clip(w_init, 10.0, 340.0))
        g_init = float(initial_gamma) if initial_gamma is not None else g_loc
        g_init = float(np.clip(g_init, 5.0, 240.0))

        def r_one(p: np.ndarray) -> np.ndarray:
            return ws.weighted_residual(float(p[0]), float(p[1])) / scale

        opt = least_squares(
            r_one,
            [w_init, g_init],
            bounds=([5.0, 2.0], [450.0, 280.0]),
            x_scale="jac",
            jac="2-point",
            ftol=1e-5,
            xtol=1e-5,
            max_nfev=60,
        )
        poles[i] = float(opt.x[0])
        gammas[i] = float(opt.x[1])
        converged_mask[i] = bool(opt.success and math.isfinite(poles[i]))
        dof_i = max(1, len(ws.x) - ws.n_local - 2)
        se_map = _local_param_stderr(
            opt,
            ["omega0_mev", "gamma_mev"],
            lambda v: np.asarray(v, dtype=float),
            dof=dof_i,
            has_uncertainties=ws.has_sigma,
            scale=scale,
        )
        if se_map["omega0_mev"] is not None:
            pole_ses[i] = float(se_map["omega0_mev"])
    return poles, gammas, pole_ses, converged_mask


def _fit_two_step_dispersion(
    spectra: Sequence[LoadedSpectrum],
    poles: np.ndarray,
    pole_ses: np.ndarray,
    *,
    model: str,
    zc: float,
    initial_params: dict[str, float],
    background_order: int,
    elastic_hwhm_mev: float | None,
) -> AssumptionFitRow:
    """Traditional 2-step fit: fit dispersion curve directly to extracted per-q poles."""
    q_hkl = np.array([[sp.h, sp.k, sp.l_rlu] for sp in spectra], dtype=float)
    valid_se = np.isfinite(pole_ses) & (pole_ses > 0.5) & (pole_ses < 150.0)
    weights = 1.0 / np.where(valid_se, pole_ses, np.nanmedian(pole_ses[valid_se]) if np.any(valid_se) else 5.0)
    weights = weights / (float(np.mean(weights)) or 1.0)

    j1_0 = float(np.clip(initial_params.get("j1_mev", 60.0), 3.0, 400.0))
    ratio_0 = float(np.clip(initial_params.get("j2_mev", 0.0) / max(j1_0, 1.0), -0.85, 0.44))

    if model == "j1j2":
        def res2(p: np.ndarray) -> np.ndarray:
            return (dispersion_j1j2(q_hkl[:, :2], p[0], p[0] * p[1], zc=zc) - poles) * weights

        opt = least_squares(res2, [j1_0, ratio_0], bounds=([1.0, -0.95], [500.0, 0.47]), x_scale="jac")
        j1_fit = float(opt.x[0])
        j2_fit = float(opt.x[0] * opt.x[1])
        jp_fit = None
        delta_fit = None
        pred_w0 = dispersion_j1j2(q_hkl[:, :2], j1_fit, j2_fit, zc=zc)
    else:
        jp_0 = float(np.clip(initial_params.get("jperp_mev", 4.0), 0.0, 120.0))
        d_0 = float(np.clip(initial_params.get("delta_mev", 20.0), 0.0, 250.0))

        def res3(p: np.ndarray) -> np.ndarray:
            return (dispersion_j1j2jperp(q_hkl, p[0], p[0] * p[1], p[2], p[3], zc=zc) - poles) * weights

        opt = least_squares(
            res3,
            [j1_0, ratio_0, jp_0, d_0],
            bounds=([1.0, -0.95, 0.0, 0.0], [500.0, 0.47, 150.0, 300.0]),
            x_scale="jac",
        )
        j1_fit = float(opt.x[0])
        j2_fit = float(opt.x[0] * opt.x[1])
        jp_fit = float(opt.x[2])
        delta_fit = float(opt.x[3])
        pred_w0 = dispersion_j1j2jperp(q_hkl, j1_fit, j2_fit, jp_fit, delta_fit, zc=zc)

    # Evaluate implied spectral RSS at the 2-step dispersion poles (using baseline gamma).
    g_nom = float(initial_params.get("gamma_mev", 60.0))
    workspaces = [
        _ScanWorkspace(sp.scan, background_order=background_order, elastic_hwhm_mev=elastic_hwhm_mev)
        for sp in spectra
    ]
    has_sig = all(ws.has_sigma for ws in workspaces)
    w_res = np.concatenate([ws.weighted_residual(float(max(w0, 1.0)), g_nom) for ws, w0 in zip(workspaces, pred_w0)])
    raw_res = np.concatenate(
        [ws.weighted_residual(float(max(w0, 1.0)), g_nom) * ws.sigma for ws, w0 in zip(workspaces, pred_w0)]
    )
    y_norm = math.sqrt(sum(float(np.dot(ws.y, ws.y)) for ws in workspaces)) or 1.0
    rss = float(np.dot(w_res, w_res))
    dof = max(1, sum(len(ws.x) - ws.n_local for ws in workspaces) - (2 if model == "j1j2" else 4))
    pole_rmse = float(math.sqrt(float(np.mean((pred_w0 - poles) ** 2))))

    return AssumptionFitRow(
        assumption="two_step_pole_dispersion",
        status="ok" if opt.success else "nonconverged",
        damping="per_q_step1",
        background_order=background_order,
        energy_shift_mev=0.0,
        n_scans=len(spectra),
        j1_mev=j1_fit,
        j2_mev=j2_fit,
        jperp_mev=jp_fit,
        delta_mev=delta_fit,
        gamma_mev=g_nom,
        rss=rss,
        dof=dof,
        reduced_chi2=(rss / dof) if has_sig else None,
        rms_residual=float(math.sqrt(float(np.mean(raw_res**2)))),
        normalized_l2=float(np.linalg.norm(raw_res) / y_norm),
        note=f"2-step pole fit RMSE={pole_rmse:.2f} meV",
    )


