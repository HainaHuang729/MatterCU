"""Per-emission strict replay and analyser-resolved spectral parity checks."""

from dataclasses import replace
from itertools import permutations
from time import perf_counter

import numpy as np

from .base import precision_failure
from .krylov import ScanMethods


def _peaks(axis, y, atol):
    if len(y) < 2 or y.max() <= atol:
        return np.empty(0)
    from scipy.signal import find_peaks

    # Resolve all peaks prominent at the spectral tolerance, including endpoint peaks.
    indices, _ = find_peaks(np.r_[0., y, 0.], prominence=max(atol, .02*y.max()))
    return axis[indices-1]


def check_parity(candidate, reference, policy, *, loss_edges_ev, xas_energies_ev, sample_axis_ev=None):
    """Return the first violated physical gate, or None. Areas are sums of actual bin masses."""
    dark = policy.dark_channel_atol
    area_tol = min(policy.max_area_relative_error, .01)
    spectral_tol = min(policy.max_spectral_relative_error, .02)
    peak_tol = min(policy.max_peak_shift_ev, .005)
    ratio_tol = min(policy.max_polarization_relative_error, .01)

    def within(a, b, tol):
        return np.all(abs(a-b) <= np.where(abs(b) <= dark, dark, tol*abs(b)))

    for label, result in (("candidate", candidate), ("strict", reference)):
        invalid = _invalid(result, policy)
        if invalid:
            return f"{label} {invalid}"

    def spectrum(a, b, axis=None):
        if a.shape != b.shape:
            return "spectral shape mismatch"
        if not a.size:
            return None
        scale = np.max(b)
        if np.max(abs(a-b)) > (dark if scale <= dark else spectral_tol*scale):
            return "normalized spectral L-infinity error"
        if axis is not None:
            pa, pb = _peaks(axis, a, dark), _peaks(axis, b, dark)
            if len(pa) != len(pb) or np.any(abs(pa-pb) > peak_tol):
                return "resolved peak shift"
        return None

    ca, ra = candidate.resolved_masses, reference.resolved_masses
    if ca.shape != ra.shape:
        return "analyser or bin shape mismatch"
    for name in ("xas", "xas_masses", "resolved_samples"):
        a, b = getattr(candidate, name), getattr(reference, name)
        if (a is None) != (b is None) or (a is not None and a.shape != b.shape):
            return f"{name} shape mismatch"
    ac, ar = ca.sum(-1), ra.sum(-1)
    if not within(ac, ar, area_tol):
        return "integrated bin-mass area error"
    for i, j in permutations(range(ac.shape[1]), 2):
        bright = ar[:, j] > dark
        if np.any(ac[bright, j] <= dark):
            return "polarization denominator became dark"
        if not within(ac[bright, i]/ac[bright, j], ar[bright, i]/ar[bright, j], ratio_tol):
            return "polarization ratio error"
        if np.any(abs(ac[~bright, j]-ar[~bright, j]) > dark):
            return "dark polarization denominator error"
    edges = np.asarray(loss_edges_ev, float)
    finite = np.isfinite(edges[:-1]) & np.isfinite(edges[1:])
    if not within(ca[...,finite].sum(-1), ra[...,finite].sum(-1), area_tol):
        return "in-window bin-mass area error"
    centers = (edges[:-1][finite]+edges[1:][finite])*.5
    widths = edges[1:][finite]-edges[:-1][finite]
    for k, p in np.ndindex(ac.shape):
        a, b = ca[k,p], ra[k,p]
        failure = spectrum(a, b)
        if ar[k,p] > dark:
            failure = failure or spectrum(a[finite]/widths, b[finite]/widths, centers)
        if failure:
            return failure
        if sample_axis_ev is not None:
            axis, indices = np.unique(sample_axis_ev, return_index=True)
            failure = spectrum(candidate.resolved_samples[k,p,indices], reference.resolved_samples[k,p,indices], axis)
            if failure:
                return failure
    axis, ids = np.unique(np.atleast_1d(xas_energies_ev), return_index=True)
    a, b = candidate.xas[ids], reference.xas[ids]
    failure = spectrum(a, b, axis)
    if not failure and reference.xas_masses is not None:
        masses, strict = candidate.xas_masses, reference.xas_masses
        if masses is None or not within(masses.sum(), strict.sum(), area_tol):
            return "XAS bin-mass area error"
        failure = spectrum(masses, strict)
    return failure


def _invalid(result, policy):
    for name in ("resolved_masses", "resolved_samples", "xas", "xas_masses"):
        y = getattr(result, name)
        if y is not None and (not np.isfinite(y).all() or np.any(y < 0)):
            return f"{name} contains nonfinite or negative intensity"
    for name, limit in (("eigen_residual", policy.eigen_tolerance), ("shifted_residual", policy.resolvent_tolerance)):
        value = getattr(result, name)
        if not np.isfinite(value) or value > limit:
            return f"{name} {value:g} exceeds {limit:g}"
    return None


class VerifiedSolver(ScanMethods):
    """One candidate and one independent FP64 solver for this exact microscopic model."""

    def __init__(self, candidate, strict_factory, requested, *, reason=None, fallback_time=None):
        self.candidate = candidate
        self._make_strict = strict_factory
        self.requested = requested
        self._reference = None
        self.reason = reason
        self.validation_time = 0.
        self.check_time = 0.
        self.accepted_emissions = 0
        self.fallback_time = fallback_time
        self.passed = False if reason else None

    @property
    def reference(self):
        if self._reference is None:
            self._reference = self._make_strict()
            if (self.candidate is not None and
                    self._reference.operator.profile.problem_hash != self.candidate.operator.profile.problem_hash):
                raise ValueError("Strict replay and candidate have different Fock inputs")
        return self._reference

    @property
    def effective(self):
        return self.reference if self.reason else self.candidate

    def __getattr__(self, name):
        # Collective KH amplitudes and their spin isometry must use the same FP64 gauge.
        if name in ("projected_kh", "spin_isometry", "projected_spin_basis", "l3_scalar_numerator",
                    "matches_local_block", "ground_state_character", "evecs_init"):
            return getattr(self.reference, name)
        return getattr(self.effective, name)

    def profile_report(self):
        p = self.effective.profile_report()
        if self.candidate is not None and self._reference is not None:
            other = (self.candidate if self.reason else self.reference).profile_report()
            p = replace(p)
            for name in ("wall_time_s", "operator_prep_s", "basis_prep_s", "eigensolve_s", "matvec_count",
                         "matvec_s", "dipole_count", "dipole_s", "krylov_steps", "krylov_s", "reorthogonalization_s",
                         "shifted_solves", "shifted_solve_s", "projected_eigensolves", "projected_eigensolve_s",
                         "h2d_bytes", "d2h_bytes", "h2d_s", "d2h_s", "cold_context_s", "jit_s", "warmup_s"):
                a, b = getattr(p, name), getattr(other, name)
                if a is not None or b is not None:
                    setattr(p, name, (a or 0)+(b or 0))
            if other.peak_vram_bytes:
                p.peak_vram_bytes = other.peak_vram_bytes
                p.device_used_bytes = other.device_used_bytes
                p.device_reserved_bytes = other.device_reserved_bytes
        wall = p.wall_time_s + self.check_time
        return replace(p, requested=self.requested, parity_s=self.validation_time, parity_passed=self.passed,
                       fallback_reason=self.reason, fallback_s=self.fallback_time,
                       matvecs_per_s=p.matvec_count/p.matvec_s if p.matvec_s else None,
                       wall_time_s=wall, spectra_per_s=self.effective._spectra/wall if wall else None)

    def compute_scan_batch(self, ominc_ev, loss_edges_ev, eps_in, eps_out, **options):
        args = (ominc_ev, loss_edges_ev, eps_in, eps_out)
        if self.reason:
            start = perf_counter()
            output = self.reference.compute_scan_batch(*args, **options)
            self.fallback_time = (self.fallback_time or 0.) + perf_counter()-start
            invalid = _invalid(output, self.requested)
            if invalid:
                raise FloatingPointError(f"Strict Fock replay failed: {invalid}")
            return output
        failure = None
        try:
            candidate = self.candidate.compute_scan_batch(*args, **options)
        except (ImportError, OSError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            if not precision_failure(exc):
                raise
            failure = str(exc)
        start = perf_counter()
        strict = self.reference.compute_scan_batch(*args, **options)
        check_start = perf_counter()
        if not failure:
            xas = options.get("xas_energies_ev")
            failure = check_parity(candidate, strict, self.requested, loss_edges_ev=loss_edges_ev,
                                   xas_energies_ev=ominc_ev if xas is None else xas,
                                   sample_axis_ev=options.get("sample_axis_ev"))
        elapsed = perf_counter()-start
        self.check_time += perf_counter()-check_start
        self.validation_time += elapsed
        self.passed = failure is None
        if failure:
            self.reason, self.fallback_time = failure, elapsed
            invalid = _invalid(strict, self.requested)
            if invalid:
                raise FloatingPointError(f"Strict Fock replay failed: {invalid}")
            return strict
        self.accepted_emissions += 1
        return candidate
