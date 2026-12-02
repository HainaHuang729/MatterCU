"""Mode C sample-level multi-probe Bayesian constraints and identifiability diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import numpy as np

from mattercu.contracts.prediction_config import (
    ParameterSpec,
    PredictionConfig,
    ProvenanceViolationError,
)
from mattercu.uncertainty.inference import AffineInvariantMCMC, compute_split_rhat

ProbeKind = Literal["xrd", "xas", "xps", "exafs", "composition"]
VALID_PROBE_KINDS: tuple[str, ...] = ("xrd", "xas", "xps", "exafs", "composition")


@dataclass
class SampleObservable:
    """Single experimental characterization constraint from the target sample."""

    name: str
    probe: ProbeKind
    value: float
    sigma: float
    unit: str = "eV"
    target_parameter: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.probe not in VALID_PROBE_KINDS:
            raise ValueError(f"Unsupported sample probe '{self.probe}'. Expected {VALID_PROBE_KINDS}.")
        if float(self.sigma) <= 0.0:
            raise ValueError(f"SampleObservable '{self.name}' sigma must be > 0, got {self.sigma}.")
        self.value = float(self.value)
        self.sigma = float(self.sigma)


@dataclass
class SampleObservations:
    """Collection of heterogeneous sample measurements (missing probes are permitted)."""

    sample_id: str
    observables: list[SampleObservable] = field(default_factory=list)
    missing_probes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        present = {o.probe for o in self.observables}
        self.missing_probes = sorted(set(VALID_PROBE_KINDS) - present)


@dataclass
class SampleConstraintResult:
    """Posterior parameter estimates, correlation matrix, and identifiability report."""

    parameter_names: list[str]
    prior_means: np.ndarray
    prior_stds: np.ndarray
    posterior_means: np.ndarray
    posterior_stds: np.ndarray
    correlation_matrix: np.ndarray
    contraction_ratios: dict[str, float]
    identifiability_status: dict[str, str]
    samples: np.ndarray
    split_rhat: np.ndarray
    acceptance_rate: float
    missing_probes: list[str]


def default_sample_forward_model(theta: np.ndarray, names: list[str], obs: SampleObservable) -> float:
    """Built-in physical proxy linking microscopic/structural parameters to XRD/XAS/XPS/EXAFS."""
    p = {n: float(theta[i]) for i, n in enumerate(names)}
    if obs.target_parameter and obs.target_parameter in p:
        return p[obs.target_parameter]

    if obs.probe == "xas":
        # XAS main-to-satellite splitting grows with sqrt(Delta_CT^2 + 4 V_pd^2)
        d_ct = p.get("delta_ct_ev", 2.5)
        v_pd = p.get("v_pd_mean_ev", 1.1)
        return float(np.sqrt(d_ct ** 2 + 4.0 * v_pd ** 2))
    if obs.probe == "xps":
        # XPS 2p satellite-main separation sensitive to (U_dp, Delta_CT, V_pd)
        u_dp = p.get("F0_dp_ev", p.get("U_dd_ev", 6.0) * 1.1)
        d_ct = p.get("delta_ct_ev", 2.5)
        return float(abs(u_dp - d_ct) + 1.0)
    if obs.probe == "exafs":
        # Mean Ni-O bond length shifts apical/in-plane hopping scale v_pd via Harrison R^{-3.5}
        v_pd = p.get("v_pd_mean_ev", 1.1)
        return float(1.92 * (1.1 / max(v_pd, 0.2)) ** (1.0 / 3.5))
    if obs.probe == "xrd":
        # c-axis compression proxy linked to t_perp via Harrison scaling
        t_perp = p.get("t_perp_ev", 0.65)
        return float(20.5 - 0.8 * (t_perp - 0.65))
    if obs.probe == "composition":
        # Formal hole stoichiometry n_h = 2 + 2*delta_ox calibrated through delta_ct shift
        d_ct = p.get("delta_ct_ev", 2.5)
        return float(2.0 + 0.15 * max(2.5 - d_ct, -0.5))
    raise KeyError(f"No default forward mapping for observable '{obs.name}' ({obs.probe}).")


def constrain_parameters_from_sample(
    config: PredictionConfig,
    observations: SampleObservations,
    parameter_names: list[str] | None = None,
    forward_fn: Callable[[np.ndarray, list[str], SampleObservable], float] | None = None,
) -> tuple[PredictionConfig, SampleConstraintResult]:
    """Run joint Gaussian prior + multi-probe sample likelihood MCMC in Mode C.

    Gracefully tolerates missing sample probes and reports which parameters were identified
    (contraction ratio = posterior_std / prior_std < 0.7) vs prior-dominated.
    """
    if config.mode != "sample_constrained":
        raise ProvenanceViolationError(
            "Sample constraints require mode='sample_constrained' (Mode C)."
        )

    scalar_candidates: list[str] = []
    if parameter_names is None:
        for k in ("U_dd_ev", "delta_ct_ev", "t_perp_ev", "v_pd_mean_ev", "j_exch_mev"):
            if k in config.parameters and isinstance(config.parameters[k].value, (int, float)):
                scalar_candidates.append(k)
        if not scalar_candidates:
            for k, v in config.parameters.items():
                if isinstance(v.value, (int, float)) and v.uncertainty > 0.0:
                    scalar_candidates.append(k)
    else:
        scalar_candidates = list(parameter_names)

    if not scalar_candidates:
        raise ValueError("No scalar continuous parameters available for Mode C sample inference.")

    prior_means = np.array([float(config.parameters[n].value) for n in scalar_candidates], dtype=np.float64)
    prior_stds = np.array(
        [max(float(config.parameters[n].uncertainty), 0.15 * max(abs(float(config.parameters[n].value)), 1.0))
         for n in scalar_candidates],
        dtype=np.float64,
    )
    bounds = [config.parameters[n].prior_bounds for n in scalar_candidates]
    fwd = forward_fn or default_sample_forward_model

    def log_prob(theta: np.ndarray) -> float:
        for idx, b in enumerate(bounds):
            if b is not None and (theta[idx] < b[0] or theta[idx] > b[1]):
                return -np.inf
        # Keep physical energy scales positive
        for idx, name in enumerate(scalar_candidates):
            if name in ("U_dd_ev", "JH_dd_ev", "t_perp_ev", "v_pd_mean_ev", "F0_dp_ev") and theta[idx] <= 0.05:
                return -np.inf
        lp = -0.5 * float(np.sum(((theta - prior_means) / prior_stds) ** 2))
        for obs in observations.observables:
            pred = float(fwd(theta, scalar_candidates, obs))
            lp -= 0.5 * ((pred - obs.value) / obs.sigma) ** 2
        return lp

    ndim = len(scalar_candidates)
    rng = np.random.default_rng(int(config.sample.seed))
    sampler = AffineInvariantMCMC(
        log_prob,
        n_dim=ndim,
        n_walkers=max(int(config.sample.n_walkers), 2 * ndim + 4),
        seed=int(config.sample.seed),
    )
    init_walkers = prior_means[None, :] + 0.1 * prior_stds[None, :] * rng.standard_normal(
        (sampler.n_walkers, ndim)
    )
    n_steps = max(int(config.sample.n_steps), 60)
    burn_in = min(int(config.sample.burn_in), max(n_steps // 2, 10))
    res = sampler.run(
        init_walkers,
        n_steps=n_steps,
        burn_in=burn_in,
        param_names=scalar_candidates,
    )

    samples = res.samples
    post_means = np.mean(samples, axis=0)
    post_stds = np.std(samples, axis=0, ddof=1)
    cov = np.cov(samples.T, ddof=1) if ndim > 1 else np.array([[post_stds[0] ** 2]])
    denom_std = np.outer(post_stds, post_stds)
    corr = np.where(denom_std > 1e-18, cov / np.maximum(denom_std, 1e-18), np.eye(ndim))
    rhat = np.asarray(res.r_hat, dtype=np.float64)

    contraction: dict[str, float] = {}
    ident_status: dict[str, str] = {}
    probe_origin_map = {
        "xrd": "sample_xrd",
        "xas": "sample_xas",
        "xps": "sample_xps",
        "exafs": "sample_exafs",
        "composition": "sample_composition",
    }
    primary_origin = (
        probe_origin_map[observations.observables[0].probe]
        if observations.observables
        else "sample_composition"
    )

    updated = PredictionConfig.from_dict(config.to_dict())
    for i, name in enumerate(scalar_candidates):
        ratio = float(post_stds[i] / prior_stds[i])
        contraction[name] = ratio
        ident_status[name] = "identified" if ratio < 0.70 else "weakly_identified_prior_dominated"
        updated.parameters[name] = ParameterSpec(
            value=float(post_means[i]),
            unit=config.parameters[name].unit,
            origin=primary_origin,
            uncertainty=float(post_stds[i]),
            prior_bounds=config.parameters[name].prior_bounds,
            notes=f"Sample-constrained posterior (contraction={ratio:.2f}, status={ident_status[name]})",
        )
    updated.sample.observables = [
        {"name": o.name, "probe": o.probe, "value": o.value, "sigma": o.sigma, "unit": o.unit}
        for o in observations.observables
    ]

    c_res = SampleConstraintResult(
        parameter_names=scalar_candidates,
        prior_means=prior_means,
        prior_stds=prior_stds,
        posterior_means=post_means,
        posterior_stds=post_stds,
        correlation_matrix=corr,
        contraction_ratios=contraction,
        identifiability_status=ident_status,
        samples=samples,
        split_rhat=rhat,
        acceptance_rate=float(res.acceptance_rate),
        missing_probes=observations.missing_probes,
    )
    return updated, c_res
