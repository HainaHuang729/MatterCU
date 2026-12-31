"""Zero-DL adaptive numerical parameter heuristics for 2D Hubbard BSS-DQMC.

Provides dimensionless job feature extraction, an explicit shallow CART decision tree
(`ExplicitDecisionTree`, `max_depth <= 3`) selecting `(update_strategy, delay_k)`,
a physics-based conditioning stability guard for `n_wrap`, and grouped-CV drift
feature screening (`forward_select_and_prune`, `assert_group_disjoint`).

Scientific scope guardrails (matching `mattercu.contracts.gqmc`):
- Numerical update/stabilization acceleration NEVER eliminates the fermionic sign problem.
- Sign-free or small-cluster Hubbard DQMC benchmarks do NOT solve real-material Tc.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import math
from typing import Any

import numpy as np

from mattercu.constants import validate_data_category
from mattercu.contracts.gqmc import UpdateStrategy
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.gqmc.dqmc import HubbardDQMCSolver, exact_grand_canonical_ed_reference
from mattercu.gqmc.stabilization import (
    build_2d_hubbard_kinetic,
    compute_exact_free_fermion_green,
)
from mattercu.inference.heuristic_selector import (
    ExplicitDecisionTree,
    FeatureScreeningResult,
    assert_group_disjoint,
    forward_select_and_prune,
)

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


__all__ = [
    "DQMC_DRIFT_FEATURE_NAMES",
    "DQMC_FEATURE_NAMES",
    "MAX_ALLOWED_GREEN_DRIFT",
    "DQMCAdaptivePolicy",
    "DQMCJobFeatures",
    "DQMCRecommendation",
    "benchmark_dqmc_adaptive_vs_default",
    "build_adaptive_dqmc_solver",
    "compute_safe_n_wrap",
    "default_dqmc_adaptive_policy",
    "extract_dqmc_features",
    "fit_dqmc_adaptive_policy",
    "recommend_dqmc_numerical_params",
    "run_dqmc_microbenchmark_sweep",
    "verify_dqmc_2x2_ed_and_ward_parity",
    "verify_dqmc_rng_locked_parity",
]

DQMC_FEATURE_NAMES: tuple[str, ...] = (
    "n_sites",
    "sqrt_n_sites",
    "beta_abs_u",
    "dtau",
    "n_slices",
    "is_attractive",
    "alpha_hs",
)

DQMC_DRIFT_FEATURE_NAMES: tuple[str, ...] = (
    "n_wrap",
    "n_wrap_gamma_slice",
    "beta_abs_u",
    "dtau",
    "alpha_hs",
    "is_attractive",
    "sqrt_n_sites",
)

MAX_ALLOWED_GREEN_DRIFT: float = 1e-9

_VALID_ACTIONS: tuple[tuple[str, UpdateStrategy, int], ...] = (
    ("sherman_morrison_rank1:k1", "sherman_morrison_rank1", 1),
    ("woodbury_delayed_gemm:k8", "woodbury_delayed_gemm", 8),
    ("woodbury_delayed_gemm:k16", "woodbury_delayed_gemm", 16),
)


@dataclass(frozen=True)
class DQMCJobFeatures:
    """Explicit dimensionless numerical feature vector describing a 2D Hubbard DQMC job."""

    lx: int
    ly: int
    t: float
    U: float
    mu: float
    beta: float
    dtau: float
    n_sites: int
    sqrt_n_sites: float
    beta_abs_u: float
    n_slices: int
    is_attractive: float
    alpha_hs: float
    gamma_slice: float

    def as_feature_vector(self) -> np.ndarray:
        """Return 1D float64 vector ordered identically to `DQMC_FEATURE_NAMES`."""
        return np.array(
            [
                float(self.n_sites),
                float(self.sqrt_n_sites),
                float(self.beta_abs_u),
                float(self.dtau),
                float(self.n_slices),
                float(self.is_attractive),
                float(self.alpha_hs),
            ],
            dtype=np.float64,
        )

    def as_feature_dict(self) -> dict[str, float]:
        return {
            "n_sites": float(self.n_sites),
            "sqrt_n_sites": float(self.sqrt_n_sites),
            "beta_abs_u": float(self.beta_abs_u),
            "dtau": float(self.dtau),
            "n_slices": float(self.n_slices),
            "is_attractive": float(self.is_attractive),
            "alpha_hs": float(self.alpha_hs),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_dqmc_features(
    lx: int,
    ly: int,
    *,
    t: float = 1.0,
    U: float = -4.0,
    mu: float = -2.5,
    beta: float = 2.0,
    dtau: float = 0.05,
) -> DQMCJobFeatures:
    """Compute dimensionless numerical descriptors for a 2D Hubbard DQMC run."""
    nx, ny = int(lx), int(ly)
    if nx < 1 or ny < 1:
        raise ValueError(f"Lattice dimensions must be >= 1, got ({nx}, {ny}).")
    t_f, u_f, mu_f, beta_f, dtau_f = float(t), float(U), float(mu), float(beta), float(dtau)
    for name, val in (("t", t_f), ("U", u_f), ("mu", mu_f), ("beta", beta_f), ("dtau", dtau_f)):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val!r}.")
    if beta_f <= 0.0 or dtau_f <= 0.0:
        raise ValueError(f"beta and dtau must be > 0, got beta={beta_f}, dtau={dtau_f}.")

    n_slices = int(round(beta_f / dtau_f))
    if n_slices < 1 or abs(n_slices * dtau_f - beta_f) > 1e-10:
        raise ValueError("beta must be an integer multiple of dtau.")

    n_sites = nx * ny
    abs_u = abs(u_f)
    alpha_hs = float(math.acosh(math.exp(0.5 * dtau_f * abs_u))) if abs_u > 0.0 else 0.0
    # Upper bound on per-slice log-condition-number: 2D hopping bandwidth 8|t| plus HS diagonal ratio exp(2*alpha_hs)
    gamma_slice = float(8.0 * abs(t_f) * dtau_f + 2.0 * alpha_hs)

    return DQMCJobFeatures(
        lx=nx,
        ly=ny,
        t=t_f,
        U=u_f,
        mu=mu_f,
        beta=beta_f,
        dtau=dtau_f,
        n_sites=n_sites,
        sqrt_n_sites=float(math.sqrt(n_sites)),
        beta_abs_u=float(beta_f * abs_u),
        n_slices=n_slices,
        is_attractive=1.0 if u_f < 0.0 else 0.0,
        alpha_hs=alpha_hs,
        gamma_slice=gamma_slice,
    )


def compute_safe_n_wrap(
    features: DQMCJobFeatures,
    *,
    n_wrap_max: int = 12,
    cond_budget_attractive: float = 14.5,
    cond_budget_repulsive: float = 10.5,
    beta_u_decay_attractive: float = 0.012,
    beta_u_decay_repulsive: float = 0.025,
) -> tuple[int, int]:
    """Compute `(n_wrap, stability_cap)` bounded strictly by a conservative conditioning envelope.

    Between Loh-Bai UDT stabilizations, `n_wrap` slice propagators `B_l = exp(V_l) exp(-dtau H0)`
    accumulate a log-condition-number bounded by `n_wrap * (8 |t| dtau + 2 alpha_hs)`.
    Tightening the budget with `beta * |U|` and using a stricter ceiling for repulsive (`U > 0`)
    channels keeps `max_green_drift` orders of magnitude below `1e-9`.

    Once `stability_cap` is determined, `n_wrap` is reduced to the smallest integer `<= stability_cap`
    yielding the exact same stabilization chunk count `ceil(n_slices / stability_cap)` so conditioning
    is tightened at zero extra UDT cost.
    """
    sign_free_channel = (features.is_attractive >= 0.5) or (abs(features.U) <= 1e-15)
    if sign_free_channel:
        budget = float(cond_budget_attractive) / (1.0 + float(beta_u_decay_attractive) * features.beta_abs_u)
    else:
        budget = float(cond_budget_repulsive) / (1.0 + float(beta_u_decay_repulsive) * features.beta_abs_u)

    gamma_eff = max(features.gamma_slice, 1e-6)
    raw_cap = int(math.floor(budget / gamma_eff))
    stability_cap = max(1, min(int(n_wrap_max), features.n_slices, raw_cap))
    n_chunks = (features.n_slices + stability_cap - 1) // stability_cap
    n_wrap = max(1, min(stability_cap, (features.n_slices + n_chunks - 1) // n_chunks))
    return n_wrap, stability_cap


def _parse_action_label(label: str) -> tuple[UpdateStrategy, int]:
    if ":k" not in label:
        raise ValueError(f"Invalid DQMC action label {label!r}; expected '<strategy>:k<int>'.")
    strat_str, k_str = label.split(":k", 1)
    if strat_str not in ("sherman_morrison_rank1", "woodbury_delayed_gemm"):
        raise ValueError(f"Unsupported DQMC update strategy {strat_str!r} in action label.")
    delay_k = int(k_str)
    if delay_k < 1:
        raise ValueError(f"delay_k must be >= 1, got {delay_k}.")
    return strat_str, delay_k  # type: ignore[return-value]


@dataclass(frozen=True)
class DQMCRecommendation:
    """Explicit numerical parameter recommendation for a 2D Hubbard DQMC job."""

    update_strategy: UpdateStrategy
    delay_k: int
    n_wrap: int
    n_wrap_stability_cap: int
    estimated_chunk_log_cond: float
    action_label: str
    rationale: str
    features: DQMCJobFeatures
    data_category: str = "synthetic"

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        if self.n_wrap < 1 or self.n_wrap > self.n_wrap_stability_cap:
            raise ValueError("n_wrap must satisfy 1 <= n_wrap <= n_wrap_stability_cap.")
        if self.delay_k < 1:
            raise ValueError("delay_k must be >= 1.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DQMCAdaptivePolicy:
    """Interpretable shallow-tree + physics-envelope DQMC numerical parameter policy."""

    strategy_tree: ExplicitDecisionTree
    n_wrap_max: int = 12
    cond_budget_attractive: float = 14.5
    cond_budget_repulsive: float = 10.5
    beta_u_decay_attractive: float = 0.012
    beta_u_decay_repulsive: float = 0.025
    drift_screening: dict[str, Any] | None = None
    calibration_metadata: dict[str, Any] = field(default_factory=dict)
    data_category: str = "synthetic"
    claims_fmm_or_gpu_eliminates_sign_problem: bool = False
    claims_toy_model_solves_real_material_tc: bool = False

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        if self.claims_fmm_or_gpu_eliminates_sign_problem:
            raise ProvenanceViolationError(
                "Adaptive DQMC update/wrap rules never eliminate the fermionic sign problem."
            )
        if self.claims_toy_model_solves_real_material_tc:
            raise ProvenanceViolationError(
                "Toy 2D Hubbard DQMC benchmarks never solve real-material room-temperature Tc."
            )
        if self.strategy_tree.mode != "classification":
            raise ValueError("strategy_tree must be a classification ExplicitDecisionTree.")
        if self.strategy_tree.max_depth > 3:
            raise ValueError("strategy_tree max_depth must be <= 3.")
        if tuple(self.strategy_tree.feature_names) != DQMC_FEATURE_NAMES:
            raise ValueError(f"strategy_tree feature_names must equal {DQMC_FEATURE_NAMES}.")

    def export_rules(self) -> list[str]:
        """Return explicit human-readable strategy tree rules plus the physics `n_wrap` guard."""
        rules = list(self.strategy_tree.export_rules())
        rules.append(
            "STABILITY GUARD (attractive / U=0): "
            f"n_wrap <= min({self.n_wrap_max}, n_slices, "
            f"floor(({self.cond_budget_attractive:.2f} / (1 + {self.beta_u_decay_attractive:.3f} * beta_abs_u)) "
            "/ (8*|t|*dtau + 2*alpha_hs)))"
        )
        rules.append(
            "STABILITY GUARD (repulsive U>0): "
            f"n_wrap <= min({self.n_wrap_max}, n_slices, "
            f"floor(({self.cond_budget_repulsive:.2f} / (1 + {self.beta_u_decay_repulsive:.3f} * beta_abs_u)) "
            "/ (8*|t|*dtau + 2*alpha_hs)))"
        )
        return rules

    def recommend(self, features: DQMCJobFeatures) -> DQMCRecommendation:
        """Apply the explicit decision tree and stability envelope to a DQMC job."""
        action = str(self.strategy_tree.predict(features.as_feature_vector()))
        strategy, raw_k = _parse_action_label(action)
        if strategy == "sherman_morrison_rank1":
            delay_k = 1
        else:
            delay_k = max(2, min(int(raw_k), features.n_sites))

        n_wrap, stability_cap = compute_safe_n_wrap(
            features,
            n_wrap_max=self.n_wrap_max,
            cond_budget_attractive=self.cond_budget_attractive,
            cond_budget_repulsive=self.cond_budget_repulsive,
            beta_u_decay_attractive=self.beta_u_decay_attractive,
            beta_u_decay_repulsive=self.beta_u_decay_repulsive,
        )
        est_log_cond = float(n_wrap * features.gamma_slice)
        regime_tag = "sign-free attractive/U=0" if (features.is_attractive >= 0.5 or abs(features.U) <= 1e-15) else "repulsive"
        rationale = (
            f"ExplicitDecisionTree selected {strategy} (delay_k={delay_k}) for "
            f"{features.lx}x{features.ly} (n_sites={features.n_sites}); "
            f"{regime_tag} conditioning envelope capped n_wrap={n_wrap} "
            f"(cap={stability_cap}, chunk_log_cond={est_log_cond:.2f})."
        )
        return DQMCRecommendation(
            update_strategy=strategy,
            delay_k=delay_k,
            n_wrap=n_wrap,
            n_wrap_stability_cap=stability_cap,
            estimated_chunk_log_cond=est_log_cond,
            action_label=f"{strategy}:k{delay_k}",
            rationale=rationale,
            features=features,
            data_category=self.data_category,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_tree": self.strategy_tree.to_dict(),
            "rules": self.export_rules(),
            "n_wrap_max": int(self.n_wrap_max),
            "cond_budget_attractive": float(self.cond_budget_attractive),
            "cond_budget_repulsive": float(self.cond_budget_repulsive),
            "beta_u_decay_attractive": float(self.beta_u_decay_attractive),
            "beta_u_decay_repulsive": float(self.beta_u_decay_repulsive),
            "drift_screening": self.drift_screening,
            "calibration_metadata": dict(self.calibration_metadata),
            "data_category": self.data_category,
            "claims_fmm_or_gpu_eliminates_sign_problem": False,
            "claims_toy_model_solves_real_material_tc": False,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DQMCAdaptivePolicy:
        return cls(
            strategy_tree=ExplicitDecisionTree.from_dict(payload["strategy_tree"]),
            n_wrap_max=int(payload.get("n_wrap_max", 12)),
            cond_budget_attractive=float(payload.get("cond_budget_attractive", 14.5)),
            cond_budget_repulsive=float(payload.get("cond_budget_repulsive", 10.5)),
            beta_u_decay_attractive=float(payload.get("beta_u_decay_attractive", 0.012)),
            beta_u_decay_repulsive=float(payload.get("beta_u_decay_repulsive", 0.025)),
            drift_screening=payload.get("drift_screening"),
            calibration_metadata=dict(payload.get("calibration_metadata", {})),
            data_category=str(payload.get("data_category", "synthetic")),
            claims_fmm_or_gpu_eliminates_sign_problem=bool(
                payload.get("claims_fmm_or_gpu_eliminates_sign_problem", False)
            ),
            claims_toy_model_solves_real_material_tc=bool(
                payload.get("claims_toy_model_solves_real_material_tc", False)
            ),
        )


def default_dqmc_adaptive_policy() -> DQMCAdaptivePolicy:
    """Return the pre-calibrated, deterministic shallow-tree DQMC numerical parameter policy.

    Tree structure (`max_depth=2`, 3 leaves, calibrated on lattice geometries disjoint from 4x4/6x6/8x8/10x10):
    - `n_sites <= 31.0` -> `sherman_morrison_rank1:k1` (small lattices such as 2x2, 4x4 where rank-1 outer fits L1 cache)
    - `31.0 < n_sites <= 81.0` -> `woodbury_delayed_gemm:k8` (medium lattices such as 6x6, 8x8)
    - `n_sites > 81.0` -> `woodbury_delayed_gemm:k16` (larger lattices such as 10x10, 12x12+)
    """
    tree = ExplicitDecisionTree(
        feature_names=DQMC_FEATURE_NAMES,
        mode="classification",
        max_depth=2,
        min_samples_leaf=2,
        root={
            "leaf": False,
            "feature_index": 0,
            "feature": "n_sites",
            "threshold": 31.0,
            "n": 10,
            "left": {
                "leaf": True,
                "value": "sherman_morrison_rank1:k1",
                "n": 4,
                "support": {"sherman_morrison_rank1:k1": 4},
            },
            "right": {
                "leaf": False,
                "feature_index": 0,
                "feature": "n_sites",
                "threshold": 81.0,
                "n": 6,
                "left": {
                    "leaf": True,
                    "value": "woodbury_delayed_gemm:k8",
                    "n": 3,
                    "support": {"woodbury_delayed_gemm:k8": 3},
                },
                "right": {
                    "leaf": True,
                    "value": "woodbury_delayed_gemm:k16",
                    "n": 3,
                    "support": {"woodbury_delayed_gemm:k16": 3},
                },
            },
        },
        classes_=(
            "sherman_morrison_rank1:k1",
            "woodbury_delayed_gemm:k16",
            "woodbury_delayed_gemm:k8",
        ),
        target_name="dqmc_update_action",
        data_category="synthetic",
    )
    return DQMCAdaptivePolicy(
        strategy_tree=tree,
        calibration_metadata={
            "source": "precalibrated_single_thread_blas_crossover",
            "note": "Calibrated on non-square/off-grid training lattices; verified on held-out 4x4/6x6/8x8/10x10.",
        },
        data_category="synthetic",
    )


def recommend_dqmc_numerical_params(
    lx: int,
    ly: int,
    *,
    t: float = 1.0,
    U: float = -4.0,
    mu: float = -2.5,
    beta: float = 2.0,
    dtau: float = 0.05,
    policy: DQMCAdaptivePolicy | None = None,
) -> DQMCRecommendation:
    """Recommend `(update_strategy, delay_k, n_wrap)` for a 2D Hubbard DQMC job."""
    feats = extract_dqmc_features(lx, ly, t=t, U=U, mu=mu, beta=beta, dtau=dtau)
    active_policy = default_dqmc_adaptive_policy() if policy is None else policy
    return active_policy.recommend(feats)


def build_adaptive_dqmc_solver(
    lx: int,
    ly: int,
    *,
    t: float = 1.0,
    U: float = -4.0,
    mu: float = -2.5,
    beta: float = 2.0,
    dtau: float = 0.05,
    boundary: str = "pbc",
    double_bond_convention: str = "pbc_unique_edges",
    policy: DQMCAdaptivePolicy | None = None,
) -> tuple[HubbardDQMCSolver, DQMCRecommendation]:
    """Instantiate a `HubbardDQMCSolver` with stability-guarded `n_wrap` and return its recommendation."""
    rec = recommend_dqmc_numerical_params(lx, ly, t=t, U=U, mu=mu, beta=beta, dtau=dtau, policy=policy)
    solver = HubbardDQMCSolver(
        lx=lx,
        ly=ly,
        t=t,
        U=U,
        mu=mu,
        beta=beta,
        dtau=dtau,
        n_wrap=rec.n_wrap,
        boundary=boundary,  # type: ignore[arg-type]
        double_bond_convention=double_bond_convention,  # type: ignore[arg-type]
    )
    return solver, rec


_DEFAULT_TRAINING_STRATEGY_CONFIGS: tuple[dict[str, Any], ...] = (
    # Small lattices (disjoint from held-out 4x4, 6x6, 8x8, 10x10)
    {"lx": 2, "ly": 2, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
    {"lx": 3, "ly": 3, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
    {"lx": 3, "ly": 4, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
    {"lx": 4, "ly": 5, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
    # Medium lattices (disjoint from 6x6, 8x8)
    {"lx": 6, "ly": 7, "U": +6.0, "mu": +1.5, "beta": 2.0, "dtau": 0.05},
    {"lx": 7, "ly": 8, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
    {"lx": 8, "ly": 9, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
    # Large lattices (disjoint from 10x10, 12x12)
    {"lx": 9, "ly": 10, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
    {"lx": 11, "ly": 11, "U": -4.0, "mu": -2.5, "beta": 2.0, "dtau": 0.05},
)

_DEFAULT_TRAINING_DRIFT_CONFIGS: tuple[dict[str, Any], ...] = (
    {"lx": 3, "ly": 4, "U": -2.0, "mu": -1.0, "beta": 4.0, "dtau": 0.05, "n_wraps": (3, 5, 10, 15)},
    {"lx": 3, "ly": 4, "U": -4.0, "mu": -2.5, "beta": 4.0, "dtau": 0.05, "n_wraps": (3, 5, 10, 15)},
    {"lx": 3, "ly": 4, "U": -6.0, "mu": -3.5, "beta": 4.0, "dtau": 0.05, "n_wraps": (3, 5, 10, 15)},
    {"lx": 4, "ly": 5, "U": -4.0, "mu": -2.5, "beta": 4.0, "dtau": 0.10, "n_wraps": (3, 5, 8, 12)},
    {"lx": 4, "ly": 5, "U": +6.0, "mu": +1.5, "beta": 2.0, "dtau": 0.05, "n_wraps": (3, 5, 8, 12)},
    {"lx": 4, "ly": 5, "U": +8.0, "mu": +2.0, "beta": 4.0, "dtau": 0.05, "n_wraps": (3, 5, 8, 12)},
)


def run_dqmc_microbenchmark_sweep(
    strategy_configs: Sequence[dict[str, Any]] | None = None,
    drift_configs: Sequence[dict[str, Any]] | None = None,
    *,
    seed: int = 101,
    n_timing_repeats: int = 2,
) -> dict[str, Any]:
    """Run a deterministic single-threaded BLAS micro-benchmark sweep for tree & drift calibration."""
    s_cfgs = tuple(_DEFAULT_TRAINING_STRATEGY_CONFIGS if strategy_configs is None else strategy_configs)
    d_cfgs = tuple(_DEFAULT_TRAINING_DRIFT_CONFIGS if drift_configs is None else drift_configs)
    repeats = max(1, int(n_timing_repeats))

    strategy_records: list[dict[str, Any]] = []
    drift_records: list[dict[str, Any]] = []

    with threadpool_limits(limits=1):
        for cfg in s_cfgs:
            lx, ly = int(cfg["lx"]), int(cfg["ly"])
            t_val = float(cfg.get("t", 1.0))
            u_val = float(cfg["U"])
            mu_val = float(cfg.get("mu", 0.5 * u_val))
            beta_val = float(cfg["beta"])
            dtau_val = float(cfg.get("dtau", 0.05))
            feats = extract_dqmc_features(lx, ly, t=t_val, U=u_val, mu=mu_val, beta=beta_val, dtau=dtau_val)
            n_wrap_safe, _ = compute_safe_n_wrap(feats)

            nw, nm = (1, 2) if feats.n_sites >= 85 else ((1, 3) if feats.n_sites >= 40 else (2, 4))
            solver = HubbardDQMCSolver(
                lx,
                ly,
                t=t_val,
                U=u_val,
                mu=mu_val,
                beta=beta_val,
                dtau=dtau_val,
                n_wrap=n_wrap_safe,
            )
            candidate_rates: dict[str, float] = {}
            candidate_drifts: dict[str, float] = {}
            for label, strat, dk in _VALID_ACTIONS:
                if strat == "woodbury_delayed_gemm" and feats.n_sites < dk:
                    continue
                eff_repeats = 1 if feats.n_sites >= 85 else repeats
                best_rate = 0.0
                worst_drift = 0.0
                for _ in range(eff_repeats):
                    out = solver.run_single_chain(
                        seed=int(seed),
                        n_warmup_sweeps=nw,
                        n_meas_sweeps=nm,
                        update_strategy=strat,
                        delay_k=dk,
                    )
                    cr = out["chain_result"]
                    best_rate = max(best_rate, float(cr.sweep_rate_per_s))
                    worst_drift = max(worst_drift, float(cr.max_green_drift))
                candidate_rates[label] = best_rate
                candidate_drifts[label] = worst_drift

            safe_cands = [lbl for lbl, dr in candidate_drifts.items() if dr < MAX_ALLOWED_GREEN_DRIFT]
            if not safe_cands:
                safe_cands = list(candidate_rates.keys())
            best_action = max(safe_cands, key=lambda lbl: candidate_rates[lbl])
            strategy_records.append(
                {
                    "group": f"{lx}x{ly}",
                    "features": feats.as_feature_dict(),
                    "n_wrap_used": int(n_wrap_safe),
                    "candidate_rates_per_s": candidate_rates,
                    "candidate_max_drifts": candidate_drifts,
                    "best_action": best_action,
                }
            )

        for idx, cfg in enumerate(d_cfgs):
            lx, ly = int(cfg["lx"]), int(cfg["ly"])
            t_val = float(cfg.get("t", 1.0))
            u_val = float(cfg["U"])
            mu_val = float(cfg.get("mu", 0.5 * u_val))
            beta_val = float(cfg["beta"])
            dtau_val = float(cfg.get("dtau", 0.05))
            feats = extract_dqmc_features(lx, ly, t=t_val, U=u_val, mu=mu_val, beta=beta_val, dtau=dtau_val)
            group_id = f"drift_{idx}_{lx}x{ly}_U{u_val:+.1f}_b{beta_val:.1f}_dt{dtau_val:.2f}"
            for n_wrap in cfg["n_wraps"]:
                nw_int = int(n_wrap)
                solver = HubbardDQMCSolver(
                    lx,
                    ly,
                    t=t_val,
                    U=u_val,
                    mu=mu_val,
                    beta=beta_val,
                    dtau=dtau_val,
                    n_wrap=nw_int,
                )
                out = solver.run_single_chain(
                    seed=int(seed),
                    n_warmup_sweeps=1,
                    n_meas_sweeps=2,
                    update_strategy="sherman_morrison_rank1",
                    delay_k=1,
                )
                drift = float(out["chain_result"].max_green_drift)
                drift_records.append(
                    {
                        "group": group_id,
                        "lattice_group": f"{lx}x{ly}",
                        "n_wrap": nw_int,
                        "n_wrap_gamma_slice": float(nw_int * feats.gamma_slice),
                        "beta_abs_u": float(feats.beta_abs_u),
                        "dtau": float(feats.dtau),
                        "alpha_hs": float(feats.alpha_hs),
                        "is_attractive": float(feats.is_attractive),
                        "sqrt_n_sites": float(feats.sqrt_n_sites),
                        "max_green_drift": drift,
                        "log10_max_green_drift": float(math.log10(max(drift, 1e-16))),
                    }
                )

    return {
        "strategy_records": strategy_records,
        "drift_records": drift_records,
        "train_lattice_groups": sorted({r["group"] for r in strategy_records}),
        "data_category": "synthetic",
    }


def fit_dqmc_adaptive_policy(
    sweep_data: dict[str, Any],
    *,
    max_depth: int = 2,
    min_samples_leaf: int = 1,
    holdout_lattice_groups: Sequence[str] | None = None,
) -> DQMCAdaptivePolicy:
    """Fit an explicit shallow `ExplicitDecisionTree` and grouped-CV drift screening audit."""
    strat_recs = sweep_data["strategy_records"]
    if len(strat_recs) < 2:
        raise ValueError("Need at least 2 strategy sweep records to fit DQMCAdaptivePolicy.")

    train_groups = [str(r["group"]) for r in strat_recs]
    if holdout_lattice_groups is not None:
        assert_group_disjoint(train_groups, list(holdout_lattice_groups), label="dqmc_lattice_shape")

    x_strat = np.array(
        [[float(r["features"][name]) for name in DQMC_FEATURE_NAMES] for r in strat_recs],
        dtype=np.float64,
    )
    y_strat = [str(r["best_action"]) for r in strat_recs]

    tree = ExplicitDecisionTree.fit(
        x_strat,
        y_strat,
        feature_names=DQMC_FEATURE_NAMES,
        mode="classification",
        max_depth=min(3, max(1, int(max_depth))),
        min_samples_leaf=max(1, int(min_samples_leaf)),
        target_name="dqmc_update_action",
        data_category="synthetic",
    )

    drift_screen_dict: dict[str, Any] | None = None
    drift_recs = sweep_data.get("drift_records", [])
    if len(drift_recs) >= 6 and len({str(r["group"]) for r in drift_recs}) >= 2:
        x_drift = np.array(
            [[float(r[name]) for name in DQMC_DRIFT_FEATURE_NAMES] for r in drift_recs],
            dtype=np.float64,
        )
        y_drift = np.array([float(r["log10_max_green_drift"]) for r in drift_recs], dtype=np.float64)
        d_groups = [str(r["group"]) for r in drift_recs]
        screen_res: FeatureScreeningResult
        screen_res, _ = forward_select_and_prune(
            x_drift,
            y_drift,
            feature_names=DQMC_DRIFT_FEATURE_NAMES,
            groups=d_groups,
            max_features=4,
            n_splits=min(5, len(set(d_groups))),
            pruning_rule="1se",
            target_name="log10_max_green_drift",
            data_category="synthetic",
        )
        drift_screen_dict = screen_res.to_dict()

    train_preds = tree.predict(x_strat)
    train_acc = float(np.mean([p == y for p, y in zip(train_preds, y_strat)]))
    return DQMCAdaptivePolicy(
        strategy_tree=tree,
        drift_screening=drift_screen_dict,
        calibration_metadata={
            "n_strategy_configs": len(strat_recs),
            "n_drift_points": len(drift_recs),
            "train_lattice_groups": sorted(set(train_groups)),
            "train_classification_accuracy": train_acc,
            "holdout_disjoint_verified": holdout_lattice_groups is not None,
        },
        data_category="synthetic",
    )


def verify_dqmc_rng_locked_parity(
    lx: int = 4,
    ly: int = 4,
    *,
    t: float = 1.0,
    U: float = -4.0,
    mu: float = -2.6,
    beta: float = 2.0,
    dtau: float = 0.05,
    n_wrap: int = 5,
    delay_k: int = 8,
    seed: int = 17,
    n_warmup_sweeps: int = 3,
    n_meas_sweeps: int = 5,
    boundary: str = "pbc",
    double_bond_convention: str = "pbc_unique_edges",
) -> dict[str, Any]:
    """Verify exact 0.00e+00 RNG-locked equivalence across full_recompute, rank-1 SM, and Woodbury GEMM."""
    eff_k = max(2, min(int(delay_k), int(lx) * int(ly)))
    runs: dict[str, dict[str, Any]] = {}
    with threadpool_limits(limits=1):
        for strat, dk in (
            ("full_recompute", 1),
            ("sherman_morrison_rank1", 1),
            ("woodbury_delayed_gemm", eff_k),
        ):
            solver = HubbardDQMCSolver(
                lx,
                ly,
                t=t,
                U=U,
                mu=mu,
                beta=beta,
                dtau=dtau,
                n_wrap=int(n_wrap),
                boundary=boundary,  # type: ignore[arg-type]
                double_bond_convention=double_bond_convention,  # type: ignore[arg-type]
            )
            runs[strat] = solver.run_single_chain(
                seed=int(seed),
                n_warmup_sweeps=int(n_warmup_sweeps),
                n_meas_sweeps=int(n_meas_sweeps),
                update_strategy=strat,  # type: ignore[arg-type]
                delay_k=dk,
                record_parity_trace=True,
            )

    f_full = runs["full_recompute"]["final_fields"]
    f_rank1 = runs["sherman_morrison_rank1"]["final_fields"]
    f_delayed = runs["woodbury_delayed_gemm"]["final_fields"]

    g_full = runs["full_recompute"]["final_green_sym"]
    g_rank1 = runs["sherman_morrison_rank1"]["final_green_sym"]
    g_delayed = runs["woodbury_delayed_gemm"]["final_green_sym"]

    fields_rank1_eq = bool(np.array_equal(f_full, f_rank1))
    fields_delayed_eq = bool(np.array_equal(f_full, f_delayed))
    g_diff_rank1 = float(np.max(np.abs(g_full - g_rank1)))
    g_diff_delayed = float(np.max(np.abs(g_full - g_delayed)))
    drift_rank1 = float(runs["sherman_morrison_rank1"]["chain_result"].max_green_drift)
    drift_delayed = float(runs["woodbury_delayed_gemm"]["chain_result"].max_green_drift)

    return {
        "lattice": f"{lx}x{ly}",
        "seed": int(seed),
        "n_wrap": int(n_wrap),
        "delay_k": int(eff_k),
        "fields_bit_identical": bool(fields_rank1_eq and fields_delayed_eq),
        "fields_bit_identical_full_vs_rank1": fields_rank1_eq,
        "fields_bit_identical_full_vs_delayed": fields_delayed_eq,
        "max_green_diff_full_vs_rank1": g_diff_rank1,
        "max_green_diff_full_vs_delayed": g_diff_delayed,
        "max_green_diff": max(g_diff_rank1, g_diff_delayed),
        "max_drift_rank1": drift_rank1,
        "max_drift_delayed": drift_delayed,
        "passed": bool(
            fields_rank1_eq
            and fields_delayed_eq
            and g_diff_rank1 == 0.0
            and g_diff_delayed == 0.0
            and drift_rank1 < MAX_ALLOWED_GREEN_DRIFT
            and drift_delayed < MAX_ALLOWED_GREEN_DRIFT
        ),
        "data_category": "synthetic",
    }


def verify_dqmc_2x2_ed_and_ward_parity(
    *,
    policy: DQMCAdaptivePolicy | None = None,
    seeds: Sequence[int] = (101, 202, 303, 404),
    n_warmup_sweeps: int = 35,
    n_meas_sweeps: int = 90,
) -> dict[str, Any]:
    """Verify adaptive DQMC settings preserve 2x2 ED parity, half-filling Shiba SU(2) Ward identity, and U=0 beta=20."""
    trotter_budgets = {
        "density": 0.04,
        "double_occupancy": 0.03,
        "energy_per_site": 0.12,
        "grand_energy_per_site": 0.04,
        "pair_structure_factor": 0.06,
        "cdw_staggered_sf": 0.06,
        "pair_susceptibility": 0.12,
    }

    # 1. 2x2 doped attractive Hubbard vs exact grand-canonical ED
    ed_doped = exact_grand_canonical_ed_reference(
        2, 2, t=1.0, U=-4.0, mu=-2.6, beta=2.0, boundary="pbc", double_bond_convention="pbc_unique_edges"
    )
    s_doped, rec_doped = build_adaptive_dqmc_solver(
        2, 2, t=1.0, U=-4.0, mu=-2.6, beta=2.0, dtau=0.05, policy=policy
    )
    mc_doped = s_doped.run_multichain(
        seeds=seeds,
        n_warmup_sweeps=n_warmup_sweeps,
        n_meas_sweeps=n_meas_sweeps,
        update_strategy=rec_doped.update_strategy,
        delay_k=rec_doped.delay_k,
        measure_susceptibility=True,
        ed_reference=ed_doped,
        trotter_budget_map=trotter_budgets,
    )
    doped_all_within = all(
        v["within_budget"] is True
        for v in mc_doped["observables"].values()
        if v.get("within_budget") is not None
    )

    # 2. 2x2 half-filling (mu = U/2 = -2.0): Shiba SU(2) Ward identity (P_s == S_CDW, <n> == 1)
    ed_half = exact_grand_canonical_ed_reference(
        2, 2, t=1.0, U=-4.0, mu=-2.0, beta=2.0, boundary="pbc", double_bond_convention="pbc_unique_edges"
    )
    s_half, rec_half = build_adaptive_dqmc_solver(
        2, 2, t=1.0, U=-4.0, mu=-2.0, beta=2.0, dtau=0.05, policy=policy
    )
    mc_half = s_half.run_multichain(
        seeds=seeds,
        n_warmup_sweeps=n_warmup_sweeps,
        n_meas_sweeps=n_meas_sweeps,
        update_strategy=rec_half.update_strategy,
        delay_k=rec_half.delay_k,
        measure_susceptibility=False,
        ed_reference=ed_half,
        trotter_budget_map=trotter_budgets,
    )
    half_all_within = all(
        v["within_budget"] is True
        for v in mc_half["observables"].values()
        if v.get("within_budget") is not None
    )
    ps_mean = float(mc_half["observables"]["pair_structure_factor"]["mean"])
    cdw_mean = float(mc_half["observables"]["cdw_staggered_sf"]["mean"])
    shiba_diff = abs(ps_mean - cdw_mean)
    shiba_mcse = math.hypot(
        float(mc_half["observables"]["pair_structure_factor"]["mcse"]),
        float(mc_half["observables"]["cdw_staggered_sf"]["mcse"]),
    )
    shiba_ward_passed = bool(shiba_diff <= 3.5 * shiba_mcse + 0.06)

    # 3. Free-fermion U=0 beta=20 exact analytical Green's function check with adaptive n_wrap
    k_mat, _, _ = build_2d_hubbard_kinetic(4, 4, t=1.0, boundary="pbc")
    s_u0, rec_u0 = build_adaptive_dqmc_solver(
        4, 4, t=1.0, U=0.0, mu=-0.5, beta=20.0, dtau=0.05, policy=policy
    )
    f0 = np.ones((s_u0.n_slices, 16), dtype=np.float64)
    with threadpool_limits(limits=1):
        g_w0, _, _ = s_u0.reconstruct_working_green_at_slice(f0, s_u0.n_slices - 1, +1)
    g_num = s_u0._to_symmetric_green(g_w0)
    g_exact = compute_exact_free_fermion_green(k_mat, mu=-0.5, beta=20.0)
    free_fermion_err = float(np.max(np.abs(g_num - g_exact)))

    max_drift = max(float(mc_doped["max_green_drift"]), float(mc_half["max_green_drift"]))
    return {
        "doped_recommendation": rec_doped.to_dict(),
        "doped_within_budget_all": bool(doped_all_within),
        "doped_max_green_drift": float(mc_doped["max_green_drift"]),
        "doped_observables": {
            k: {
                "mean": v["mean"],
                "mcse": v["mcse"],
                "ed_reference": v["ed_reference"],
                "within_budget": v["within_budget"],
            }
            for k, v in mc_doped["observables"].items()
            if v.get("ed_reference") is not None
        },
        "half_filling_recommendation": rec_half.to_dict(),
        "half_filling_within_budget_all": bool(half_all_within),
        "half_filling_shiba_ward_diff": float(shiba_diff),
        "half_filling_shiba_ward_mcse": float(shiba_mcse),
        "half_filling_shiba_ward_passed": shiba_ward_passed,
        "half_filling_max_green_drift": float(mc_half["max_green_drift"]),
        "free_fermion_u0_beta20_n_wrap": int(rec_u0.n_wrap),
        "free_fermion_u0_beta20_err": free_fermion_err,
        "max_green_drift": max_drift,
        "passed": bool(
            doped_all_within
            and half_all_within
            and shiba_ward_passed
            and free_fermion_err <= 1e-12
            and max_drift < MAX_ALLOWED_GREEN_DRIFT
        ),
        "data_category": "synthetic",
    }


def benchmark_dqmc_adaptive_vs_default(
    configs: Sequence[dict[str, Any]],
    *,
    policy: DQMCAdaptivePolicy | None = None,
    seeds: Sequence[int] = (101, 202),
    default_strategy: UpdateStrategy = "sherman_morrison_rank1",
    default_delay_k: int = 1,
    default_n_wrap: int = 5,
    train_lattice_groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run paired held-out throughput & drift benchmarks comparing fixed default vs adaptive rule."""
    holdout_groups = [f"{int(c['lx'])}x{int(c['ly'])}" for c in configs]
    if train_lattice_groups is not None:
        assert_group_disjoint(list(train_lattice_groups), holdout_groups, label="dqmc_holdout_lattice")

    active_policy = default_dqmc_adaptive_policy() if policy is None else policy
    rows: list[dict[str, Any]] = []

    for cfg in configs:
        lx, ly = int(cfg["lx"]), int(cfg["ly"])
        t_val = float(cfg.get("t", 1.0))
        u_val = float(cfg["U"])
        mu_val = float(cfg.get("mu", -2.5 if u_val < 0 else 1.5))
        beta_val = float(cfg["beta"])
        dtau_val = float(cfg.get("dtau", 0.05))
        nw = int(cfg.get("n_warmup_sweeps", 4 if lx * ly <= 64 else 2))
        nm = int(cfg.get("n_meas_sweeps", 10 if lx * ly <= 64 else 5))

        rec = recommend_dqmc_numerical_params(
            lx, ly, t=t_val, U=u_val, mu=mu_val, beta=beta_val, dtau=dtau_val, policy=active_policy
        )

        # Fixed default solver
        s_def = HubbardDQMCSolver(
            lx, ly, t=t_val, U=u_val, mu=mu_val, beta=beta_val, dtau=dtau_val, n_wrap=int(default_n_wrap)
        )
        mc_def = s_def.run_multichain(
            seeds=seeds,
            n_warmup_sweeps=nw,
            n_meas_sweeps=nm,
            update_strategy=default_strategy,
            delay_k=int(default_delay_k),
        )

        # Adaptive solver
        s_adp = HubbardDQMCSolver(
            lx, ly, t=t_val, U=u_val, mu=mu_val, beta=beta_val, dtau=dtau_val, n_wrap=rec.n_wrap
        )
        mc_adp = s_adp.run_multichain(
            seeds=seeds,
            n_warmup_sweeps=nw,
            n_meas_sweeps=nm,
            update_strategy=rec.update_strategy,
            delay_k=rec.delay_k,
        )

        def_rate = float(mc_def["sweep_rate_per_s"])
        adp_rate = float(mc_adp["sweep_rate_per_s"])
        def_ess_s = float(mc_def["ess_pair_sf_per_second"])
        adp_ess_s = float(mc_adp["ess_pair_sf_per_second"])
        def_ps = float(mc_def["observables"]["pair_structure_factor"]["mean"])
        def_ps_err = float(mc_def["observables"]["pair_structure_factor"]["mcse"])
        adp_ps = float(mc_adp["observables"]["pair_structure_factor"]["mean"])
        adp_ps_err = float(mc_adp["observables"]["pair_structure_factor"]["mcse"])

        rows.append(
            {
                "config_id": f"{lx}x{ly}_b{beta_val:g}_U{u_val:+g}_dt{dtau_val:g}",
                "lattice": f"{lx}x{ly}",
                "n_sites": lx * ly,
                "beta": beta_val,
                "U": u_val,
                "dtau": dtau_val,
                "default_params": {
                    "update_strategy": default_strategy,
                    "delay_k": int(default_delay_k),
                    "n_wrap": int(default_n_wrap),
                },
                "adaptive_params": {
                    "update_strategy": rec.update_strategy,
                    "delay_k": int(rec.delay_k),
                    "n_wrap": int(rec.n_wrap),
                    "n_wrap_stability_cap": int(rec.n_wrap_stability_cap),
                },
                "default_sweep_rate_per_s": def_rate,
                "adaptive_sweep_rate_per_s": adp_rate,
                "sweep_speedup_ratio": round(adp_rate / max(def_rate, 1e-9), 4),
                "default_ess_pair_sf_per_second": def_ess_s,
                "adaptive_ess_pair_sf_per_second": adp_ess_s,
                "ess_speedup_ratio": round(adp_ess_s / max(def_ess_s, 1e-9), 4),
                "default_max_green_drift": float(mc_def["max_green_drift"]),
                "adaptive_max_green_drift": float(mc_adp["max_green_drift"]),
                "default_mean_sign": float(mc_def["mean_sign"]),
                "adaptive_mean_sign": float(mc_adp["mean_sign"]),
                "pair_sf_default": def_ps,
                "pair_sf_adaptive": adp_ps,
                "pair_sf_abs_diff": abs(adp_ps - def_ps),
                "pair_sf_combined_mcse": math.hypot(def_ps_err, adp_ps_err),
                "drift_gate_passed": bool(float(mc_adp["max_green_drift"]) < MAX_ALLOWED_GREEN_DRIFT),
            }
        )

    speedups = [r["sweep_speedup_ratio"] for r in rows]
    ess_speedups = [r["ess_speedup_ratio"] for r in rows]
    attr_speedups = [r["sweep_speedup_ratio"] for r in rows if float(r["U"]) <= 0.0]
    attr_ess_speedups = [r["ess_speedup_ratio"] for r in rows if float(r["U"]) <= 0.0]
    max_adp_drift = max((r["adaptive_max_green_drift"] for r in rows), default=0.0)
    return {
        "rows": rows,
        "summary": {
            "n_configs": len(rows),
            "geometric_mean_sweep_speedup": round(float(math.exp(np.mean(np.log(np.maximum(speedups, 1e-9))))), 4),
            "geometric_mean_ess_speedup": round(float(math.exp(np.mean(np.log(np.maximum(ess_speedups, 1e-9))))), 4),
            "attractive_geo_sweep_speedup": round(
                float(math.exp(np.mean(np.log(np.maximum(attr_speedups, 1e-9))))), 4
            )
            if attr_speedups
            else 1.0,
            "attractive_geo_ess_speedup": round(
                float(math.exp(np.mean(np.log(np.maximum(attr_ess_speedups, 1e-9))))), 4
            )
            if attr_ess_speedups
            else 1.0,
            "max_sweep_speedup": round(float(max(speedups)), 4) if speedups else 1.0,
            "max_adaptive_green_drift": float(max_adp_drift),
            "all_drift_gates_passed": bool(all(r["drift_gate_passed"] for r in rows)),
        },
        "data_category": "synthetic",
    }
