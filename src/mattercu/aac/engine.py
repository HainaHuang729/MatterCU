"""Reusable AdaptivePhysicsConvergence orchestration engine (Issue #23)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import tracemalloc
from typing import Any

import numpy as np

from mattercu.contracts.aac import (
    AACExitStatus,
    AACMode,
    AACPlanSpec,
    ComputedOptimizationRecord,
    ConvergenceDimensionSpec,
    ConvergenceStatusBreakdown,
    ConvergenceStepRecord,
    ConvergenceToleranceSpec,
    CostBudgetSpec,
    FidelityLevel,
    FrozenAACModelSnapshot,
)
from mattercu.contracts.hashing import canonical_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.electronic.workflow import SlurmConfig
from mattercu.workflows.checkpoint import CheckpointCorruptionError, TaskStore


def _metric_delta(
    prev_obs: Mapping[str, Any],
    cur_obs: Mapping[str, Any],
    tolerances: ConvergenceToleranceSpec,
) -> tuple[dict[str, float], bool]:
    """Compare consecutive ladder steps with near-zero denominator and peak-absence guards."""
    deltas: dict[str, float] = {}
    stable = True
    floor = tolerances.near_zero_floor

    if "exchange_mev" in prev_obs and "exchange_mev" in cur_obs:
        d_ex = abs(float(cur_obs["exchange_mev"]) - float(prev_obs["exchange_mev"]))
        deltas["exchange_mev"] = float(d_ex)
        if d_ex > tolerances.exchange_mev:
            stable = False

    p_prev = prev_obs.get("dd_peak_ev")
    p_cur = cur_obs.get("dd_peak_ev")
    if p_prev is not None and p_cur is not None:
        d_pk_mev = 1000.0 * abs(float(p_cur) - float(p_prev))
        deltas["dd_peak_mev"] = float(d_pk_mev)
        if d_pk_mev > tolerances.dd_peak_mev:
            stable = False
    elif (p_prev is None) != (p_cur is None):
        deltas["dd_peak_mev"] = float("inf")
        stable = False

    if "spectrum" in prev_obs and "spectrum" in cur_obs:
        s_prev = np.asarray(prev_obs["spectrum"], dtype=np.float64).ravel()
        s_cur = np.asarray(cur_obs["spectrum"], dtype=np.float64).ravel()
        if s_prev.shape == s_cur.shape:
            denom = max(float(np.linalg.norm(s_cur)), floor)
            rel_dist = float(np.linalg.norm(s_cur - s_prev) / denom)
        else:
            # Interpolate coarser spectrum onto finer uniform index span when grid refinement changes length.
            x_prev = np.linspace(0.0, 1.0, len(s_prev))
            x_cur = np.linspace(0.0, 1.0, len(s_cur))
            s_prev_interp = np.interp(x_cur, x_prev, s_prev)
            denom = max(float(np.linalg.norm(s_cur)), floor)
            rel_dist = float(np.linalg.norm(s_cur - s_prev_interp) / denom)
        deltas["spectral_distance_rel"] = rel_dist
        if rel_dist > tolerances.spectral_distance_rel:
            stable = False

    if "scalar" in prev_obs and "scalar" in cur_obs:
        v_prev = float(prev_obs["scalar"])
        v_cur = float(cur_obs["scalar"])
        rel_s = abs(v_cur - v_prev) / max(abs(v_cur), floor)
        deltas["scalar_rel"] = float(rel_s)
        if rel_s > tolerances.spectral_distance_rel:
            stable = False

    return deltas, stable


def _json_safe_observables(obs: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in obs.items():
        if isinstance(v, np.ndarray):
            # Preserve spectral arrays concisely while keeping hash fidelity
            out[k] = [float(x) for x in v.ravel().tolist()]
        elif isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, (np.integer, int)) and not isinstance(v, bool):
            out[k] = int(v)
        else:
            out[k] = v
    return out


class AdaptivePhysicsConvergence:
    """Cost-aware, provenance-checked adaptive convergence driver over physical models and ladders."""

    def __init__(
        self,
        *,
        material: str,
        mode: AACMode = "ab_initio",
        tolerances: ConvergenceToleranceSpec | None = None,
        budget: CostBudgetSpec | None = None,
        cache_dir: str | Path | None = None,
        slurm_config: SlurmConfig | None = None,
    ) -> None:
        self.material = str(material)
        self.mode: AACMode = mode
        self.tolerances = tolerances or ConvergenceToleranceSpec()
        self.budget = budget or CostBudgetSpec()
        self.cache_dir = Path(cache_dir).resolve() if cache_dir is not None else None
        self.slurm_config = slurm_config
        self._store: TaskStore | None = (
            TaskStore(self.cache_dir, schema="mattercu.aac.v1") if self.cache_dir is not None else None
        )
        self._total_wall_time_s = 0.0
        self._total_evals = 0
        self._history: list[ConvergenceStepRecord] = []

    @property
    def history(self) -> tuple[ConvergenceStepRecord, ...]:
        return tuple(self._history)

    def plan(
        self,
        dimensions: Sequence[ConvergenceDimensionSpec],
        fidelity_levels: Sequence[FidelityLevel],
    ) -> AACPlanSpec:
        """Build an immutable dry-run execution plan and optional Slurm script preview."""
        dims = tuple(dimensions)
        levels = tuple(fidelity_levels)
        est_steps = sum(len(d.ladder_values) for d in dims)
        est_cost_units = sum(sum(d.estimated_cost_weights) for d in dims)
        est_wall = round(0.15 * est_cost_units, 3)
        est_mem = float(min(self.budget.max_memory_mb * 0.5, 128.0 + 32.0 * len(levels)))
        preview = ""
        if self.slurm_config is not None:
            cmds = [
                f"mattercu aac run --material {self.material} --mode {self.mode} --step {i}"
                for i in range(max(1, est_steps))
            ]
            preview = self.slurm_config.render_array_script(cmds, manifest_file="aac_manifest.json")
        return AACPlanSpec(
            material=self.material,
            mode=self.mode,
            fidelity_levels=levels,
            dimensions=dims,
            tolerances=self.tolerances,
            budget=self.budget,
            estimated_steps=est_steps,
            estimated_wall_time_s=est_wall,
            estimated_peak_memory_mb=est_mem,
            slurm_script_preview=preview,
        )

    def run_ladder(
        self,
        axis_spec: ConvergenceDimensionSpec,
        evaluator: Callable[[Any], Mapping[str, Any]],
        *,
        fidelity_level: FidelityLevel,
        base_inputs: Mapping[str, Any] | None = None,
    ) -> tuple[tuple[ConvergenceStepRecord, ...], bool, AACExitStatus]:
        """Step through one controlled axis ladder with TaskStore caching, budget & stability checks."""
        steps: list[ConvergenceStepRecord] = []
        stable_streak = 0
        prev_obs: dict[str, Any] | None = None
        last_status: AACExitStatus = "insufficient_inputs"

        for value in axis_spec.ladder_values:
            if (
                self._total_evals >= self.budget.max_evaluations
                or self._total_wall_time_s >= self.budget.max_wall_time_s
            ):
                last_status = "budget_exhausted"
                break

            task_inputs = {
                "material": self.material,
                "mode": self.mode,
                "fidelity_level": fidelity_level,
                "axis_name": axis_spec.axis_name,
                "axis_value": value,
                **(dict(base_inputs) if base_inputs is not None else {}),
            }
            cache_hit = False
            wall_s = 0.0
            peak_mb = 0.0
            raw_obs: dict[str, Any] | None = None

            if self._store is not None:
                try:
                    cached = self._store.recover(task_inputs)
                except CheckpointCorruptionError:
                    cached = None
                if cached is not None and "payload_json" in cached:
                    cache_hit = True
                    raw_obs = json.loads(bytes(cached["payload_json"]).decode("utf-8"))

            if raw_obs is None:
                t0 = perf_counter()
                owns_trace = not tracemalloc.is_tracing()
                if owns_trace:
                    tracemalloc.start()
                start_bytes = tracemalloc.get_traced_memory()[0]
                try:
                    raw_res = evaluator(value)
                    raw_obs = _json_safe_observables(raw_res)
                finally:
                    wall_s = float(perf_counter() - t0)
                    peak_bytes = max(0, tracemalloc.get_traced_memory()[1] - start_bytes)
                    if owns_trace:
                        tracemalloc.stop()
                    peak_mb = float(peak_bytes / (1024.0**2))

                self._total_wall_time_s += wall_s
                self._total_evals += 1

                if self._store is not None:
                    claim = self._store.claim(task_inputs)
                    if claim is not None:
                        self._store.commit(
                            claim,
                            {
                                "payload_json": np.bytes_(
                                    json.dumps(raw_obs, sort_keys=True, allow_nan=False).encode("utf-8")
                                )
                            },
                        )

            solver_diag = dict(raw_obs.get("solver_diagnostics", {}))
            max_res = float(solver_diag.get("max_residual", 0.0))
            sum_err = float(solver_diag.get("sum_rule_error", 0.0))
            ref_stable = bool(raw_obs.get("reference_stable", True))
            inputs_ok = bool(raw_obs.get("inputs_sufficient", True))
            solver_ok = (
                bool(solver_diag.get("converged", True))
                and np.isfinite(max_res)
                and max_res <= self.tolerances.solver_residual_tol
                and np.isfinite(sum_err)
                and sum_err <= self.tolerances.sum_rule_tol
            )

            if prev_obs is None:
                deltas: dict[str, float] = {}
                num_stable = False
            else:
                deltas, num_stable = _metric_delta(prev_obs, raw_obs, self.tolerances)

            if not inputs_ok:
                step_status: AACExitStatus = "insufficient_inputs"
            elif not ref_stable:
                step_status = "unstable_reference"
            elif not solver_ok:
                step_status = "solver_failed"
            elif peak_mb > self.budget.max_memory_mb or self._total_wall_time_s > self.budget.max_wall_time_s:
                step_status = "budget_exhausted"
            elif num_stable:
                stable_streak += 1
                step_status = "converged"
            else:
                stable_streak = 0
                step_status = "model_incomplete"

            compact_obs = {k: v for k, v in raw_obs.items() if k not in ("spectrum", "solver_diagnostics")}
            if "spectrum" in raw_obs:
                spec_arr = np.asarray(raw_obs["spectrum"], dtype=np.float64)
                compact_obs["spectrum_norm"] = float(np.linalg.norm(spec_arr))
                compact_obs["spectrum_max"] = float(np.max(spec_arr)) if len(spec_arr) else 0.0

            art_sha = canonical_hash({"task": task_inputs, "obs": raw_obs})
            rec = ConvergenceStepRecord(
                step_index=len(self._history),
                fidelity_level=fidelity_level,
                axis_name=axis_spec.axis_name,
                axis_value=value,
                observables=compact_obs,
                deltas=deltas,
                solver_diagnostics=solver_diag,
                numerical_stable=bool(num_stable),
                solver_ok=bool(solver_ok),
                wall_time_s=wall_s,
                peak_memory_mb=peak_mb,
                cache_hit=cache_hit,
                artifact_sha256=art_sha,
                status=step_status,
                notes=str(raw_obs.get("notes", "")),
            )
            steps.append(rec)
            self._history.append(rec)
            prev_obs = raw_obs
            last_status = step_status

            if step_status in (
                "insufficient_inputs",
                "unstable_reference",
                "solver_failed",
                "budget_exhausted",
            ):
                break

        axis_converged = last_status in ("converged", "model_incomplete") and stable_streak >= min(
            self.tolerances.min_stable_steps, max(1, len(axis_spec.ladder_values) - 1)
        )
        return tuple(steps), bool(axis_converged), ("converged" if axis_converged else last_status)

    def freeze_snapshot(
        self,
        *,
        fidelity_level: FidelityLevel,
        parameter_values: Mapping[str, Any],
        parameter_origins: Mapping[str, str],
        computed_optimizations: Sequence[ComputedOptimizationRecord],
        evaluation_mask: Mapping[str, Any],
        numerical_converged: bool,
        solver_converged: bool,
        model_complete: bool,
        reference_stable: bool,
        inputs_sufficient: bool = True,
        model_gaps: Sequence[str] = (),
        used_target_observables: Sequence[str] = (),
        requested_exit_status: AACExitStatus | None = None,
    ) -> FrozenAACModelSnapshot:
        """Freeze parameters, tolerances, evaluation masks, and status breakdown prior to blind testing."""
        budget_ok = (
            self._total_wall_time_s <= self.budget.max_wall_time_s
            and self._total_evals <= self.budget.max_evaluations
        )
        if requested_exit_status is not None:
            exit_status = requested_exit_status
        elif not inputs_sufficient:
            exit_status = "insufficient_inputs"
        elif not reference_stable:
            exit_status = "unstable_reference"
        elif not solver_converged:
            exit_status = "solver_failed"
        elif not budget_ok:
            exit_status = "budget_exhausted"
        elif not model_complete:
            exit_status = "model_incomplete"
        elif numerical_converged:
            exit_status = "converged"
        else:
            exit_status = "model_incomplete"

        breakdown = ConvergenceStatusBreakdown(
            numerical_converged=bool(numerical_converged),
            solver_converged=bool(solver_converged),
            model_complete=bool(model_complete),
            reference_stable=bool(reference_stable),
            budget_ok=bool(budget_ok),
            inputs_sufficient=bool(inputs_sufficient),
            exit_status=exit_status,
            model_gaps=tuple(model_gaps),
        )
        return FrozenAACModelSnapshot(
            material=self.material,
            mode=self.mode,
            fidelity_level=fidelity_level,
            parameter_values=dict(parameter_values),
            parameter_origins=dict(parameter_origins),
            computed_optimizations=tuple(computed_optimizations),
            convergence_rules=asdict(self.tolerances),
            evaluation_mask=dict(evaluation_mask),
            exit_status=exit_status,
            status_breakdown=breakdown,
            used_target_observables=tuple(used_target_observables),
        )

    @staticmethod
    def evaluate_blind(
        snapshot: FrozenAACModelSnapshot,
        evaluator: Callable[[FrozenAACModelSnapshot], Mapping[str, Any]],
        *,
        is_target_calibrated: bool = False,
    ) -> dict[str, Any]:
        """Evaluate a frozen snapshot against reference data without permitting post-freeze mutation."""
        if not is_target_calibrated and snapshot.mode == "sample_constrained":
            raise ProvenanceViolationError(
                "A sample_constrained snapshot cannot be reported as an uncalibrated blind evaluation"
            )
        # Re-verify immutable integrity of frozen snapshot before scoring
        verified = FrozenAACModelSnapshot(
            material=snapshot.material,
            mode=snapshot.mode,
            fidelity_level=snapshot.fidelity_level,
            parameter_values=snapshot.parameter_values,
            parameter_origins=snapshot.parameter_origins,
            computed_optimizations=snapshot.computed_optimizations,
            convergence_rules=snapshot.convergence_rules,
            evaluation_mask=snapshot.evaluation_mask,
            exit_status=snapshot.exit_status,
            status_breakdown=snapshot.status_breakdown,
            used_target_observables=snapshot.used_target_observables,
            parameter_hash=snapshot.parameter_hash,
            convergence_rules_hash=snapshot.convergence_rules_hash,
            evaluation_mask_hash=snapshot.evaluation_mask_hash,
            snapshot_sha256=snapshot.snapshot_sha256,
        )
        metrics = dict(evaluator(verified))
        metrics["snapshot_sha256"] = verified.snapshot_sha256
        metrics["evaluation_class"] = (
            "target_calibrated_comparator" if is_target_calibrated else "blind_prediction"
        )
        return metrics


__all__ = ["AdaptivePhysicsConvergence"]
