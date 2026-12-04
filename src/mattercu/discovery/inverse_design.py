"""Conditional inverse design on explicit atomic structures and microscopic oxide models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from typing import Callable

import numpy as np

from mattercu.contracts.discovery import (
    IdentifiabilityDiagnostics,
    ParetoRecommendationBundle,
    StabilityAssessment,
)
from mattercu.contracts.records import ProvenanceRecord
from mattercu.discovery._native import local_cluster
from mattercu.discovery._supercell import site_distances, shortest_image
from mattercu.discovery.cross_material import (
    MaterialFamilyRecord,
    _MAGNON,
    _ObservableGP,
    _assert_blind,
    _native_solver_name,
    evaluate_native_observables,
)
from mattercu.discovery.ensembles import build_pressure_polymorph_ensemble
from mattercu.screening.candidates import CandidateMaterial
from mattercu.screening.pipeline import CandidateEvaluation, pareto_non_dominated_ranks
from mattercu.structure.crystal import Material


def compute_identifiability_diagnostics(
    jacobian: np.ndarray, param_covariance: np.ndarray | None = None, *, cond_threshold=1e4
) -> IdentifiabilityDiagnostics:
    """Diagnose scaled parameters. An optional posterior covariance supplies their variances.

    With unit observation noise, the default uses (JᵀJ + λI)⁻¹ with λ=1e-12
    times max(1, σ_max²). Unobservable parameter directions have infinite condition number.
    """
    if np.iscomplexobj(jacobian) or np.iscomplexobj(param_covariance):
        raise ValueError("Supply a real response Jacobian and covariance")
    j = np.asarray(jacobian, dtype=float)
    if j.ndim != 2 or min(j.shape) == 0 or not np.isfinite(j).all():
        raise ValueError("Jacobian must be a nonempty finite matrix")
    if not np.isfinite(cond_threshold) or cond_threshold < 1:
        raise ValueError("Condition threshold must be finite and at least one")
    # Include right-null directions for a wide Jacobian.
    _, s, vt = np.linalg.svd(j, full_matrices=j.shape[0] < j.shape[1])
    n = j.shape[1]
    rank = int(np.count_nonzero(s > 1e-8 * s[0]))
    singular = n > len(s) or s[-1] <= np.finfo(float).eps * max(j.shape) * s[0]
    condition = float("inf") if singular else float(s[0] / s[-1])
    if param_covariance is None:
        lam = 1e-12 * max(1.0, s[0] ** 2)
        precision = np.full(n, lam)
        precision[: len(s)] += s**2
        variances = (vt.T**2) @ (1.0 / precision)
    else:
        cov = np.asarray(param_covariance, dtype=float)
        if (
            cov.shape != (n, n)
            or not np.isfinite(cov).all()
            or not np.allclose(cov, cov.T)
            or np.linalg.eigvalsh(cov).min() < -1e-12
        ):
            raise ValueError("Parameter covariance must be finite, symmetric and positive semidefinite")
        variances = np.diag(cov)
    std = float(np.sqrt(max(0.0, variances.max())))
    return IdentifiabilityDiagnostics(
        condition, rank, n, std, rank == n and condition <= cond_threshold and isfinite(std)
    )


def _response_jacobian(record):
    """Conditional on composition: log basal spacing, log volume and local ED ligand-hole count.

    Coordinates are biaxial strain, pressure/B0 and ligand hopping multiplier.
    Corundum has only the two structural controls. The Poisson ratio of the fixture is 0.25.
    """
    model = record.material.metadata["native_model"]
    p, policy = record.member.pressure_gpa, record.pressure_policy
    eps = record.material.metadata["inplane_strain"]
    h = 1e-4
    dp = policy.b0_gpa * h
    dlogv = np.log(policy.volume_guess_ang3(p + dp) / policy.volume_guess_ang3(p - dp)) / (2 * h)
    basal = np.array([1 / (1 + eps), dlogv / 3])
    volume = [2 / (1 + eps) - (2 / 3) / (1 - 2 * eps / 3), dlogv]
    structure_jac = np.array([basal, volume])
    if model["kind"] == "corundum":
        return structure_jac
    stretch = np.linalg.solve(model["reference_lattice"], record.material.lattice)[0, 0]
    ligand = record.material.metadata.get("ligand_scale", 1.0)

    def occupancy(log_step, ligand_step):
        return local_cluster(
            model, stretch * np.exp(log_step), ligand + ligand_step
        ).ground_state_character()["n_ligand_holes"]

    d_basal = (occupancy(h, 0) - occupancy(-h, 0)) / (2 * h)
    d_ligand = (occupancy(0, h) - occupancy(0, -h)) / (2 * h)
    jac = np.zeros((3, 3))
    jac[:2, :2] = structure_jac
    jac[2] = (*tuple(d_basal * basal), d_ligand)
    return jac


def _design_coordinates(r):
    return dict(
        composition=r.group_label("composition"),
        strain=r.material.metadata.get("inplane_strain", 0.0),
        pressure_gpa=r.member.pressure_gpa,
        ligand_scale=r.material.metadata.get("ligand_scale", 1.0),
    )


@dataclass
class ConstrainedInverseDesigner:
    """Rank magnetic scale, excitation window misses, GP uncertainty and relative DFT workload.

    Pending stability evidence admits a conditional theory proposal. Set require_verified_stability
    to require affirmative thermodynamic and dynamical evidence on the exact design.
    """

    ood_threshold: float = 2.5
    cond_threshold: float = 1e4
    max_surrogate_error_mev: float = 35.0
    excitation_windows: dict[str, tuple[float, float]] = field(default_factory=dict)
    require_verified_stability: bool = False
    jacobian_fn: Callable = _response_jacobian

    def __post_init__(self):
        if (
            not np.isfinite([self.ood_threshold, self.max_surrogate_error_mev, self.cond_threshold]).all()
            or min(self.ood_threshold, self.max_surrogate_error_mev) < 0
            or self.cond_threshold < 1
        ):
            raise ValueError("Invalid OOD, accuracy or condition threshold")
        for name, (lo, hi) in self.excitation_windows.items():
            if name not in ("dd_peak_ev", "ct_gap_ev") or not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError("Use an ordered finite dd or CT energy window in eV")

    @property
    def objectives(self):
        return {
            _MAGNON: "maximize",
            **{name + "_window_miss_ev": "minimize" for name in self.excitation_windows},
            "gp_std_mev": "minimize",
            "relative_compute_cost": "minimize",
        }

    def design_at(self, reference, *, pressure_gpa=0.0, strain=0.0, ligand_scale=1.0, pressure_policy=None):
        """Construct an unlabelled evaluation candidate at fixed explicit reference composition."""
        if not np.isfinite(ligand_scale) or ligand_scale < 0:
            raise ValueError("Ligand hopping multiplier must be finite and nonnegative")
        meta = reference.material.metadata
        if meta["native_model"]["kind"] == "corundum" and ligand_scale != 1:
            raise ValueError("The corundum spin model has no local ligand coordinate")
        base = Material(
            meta["native_model"]["reference_lattice"],
            reference.material.sites,
            meta["reference_name"],
            meta,
        )
        policy = pressure_policy or reference.pressure_policy
        (trial,) = build_pressure_polymorph_ensemble(
            {reference.member.structure_type: base}, [pressure_gpa], biaxial_strains=[strain], policy=policy
        )
        uid = trial.spec.member_id.replace("/", "_")
        if ligand_scale != 1:
            uid += f"_ligand{float(ligand_scale)!r}"
        trial.material.name = uid
        trial.material.metadata["ligand_scale"] = float(ligand_scale)
        spec = replace(trial.spec, member_id=uid, defects=reference.member.defects)
        stability = StabilityAssessment(
            uid, "not_evaluated", None, None, notes="Candidate-specific phonons and hull pending."
        )
        return MaterialFamilyRecord(
            spec, trial.material, {}, stability, reference.provenance, reference.audit_flags, policy
        )

    def recommend(self, initial_records, candidates, *, evaluator_fn=evaluate_native_observables):
        """Screen and verify a Pareto front from a fixed native calibration design."""
        return ActiveDiscoveryLoop(self, iterations=0, evaluator_fn=evaluator_fn).run(
            initial_records, candidates
        )

    def assess_constraints(self, record):
        """Return the evidence and explicit reasons that prevent a candidate from entering a front."""
        s = record.stability
        reasons = []
        if record.epistemic_status != "theoretical_candidate":
            reasons.append(f"Member entered screening as {record.epistemic_status}")
        if s.member_id != record.member.member_id:
            reasons.append("Stability evidence belongs to a different member")
        if s.thermodynamic_stable is False:
            reasons.append("Thermodynamic instability against competing phases")
        if s.dynamical_stable is False or s.n_imaginary_optical:
            reasons.append("Dynamical instability or imaginary optical phonons")
        if self.require_verified_stability and (
            s.thermodynamic_stable is not True or s.dynamical_stable is not True
        ):
            reasons.append("Positive thermodynamic and dynamical evidence required")
        meta = record.material.metadata
        if meta.get("native_model", {}).get("metastable_reference"):
            reasons.append("Magnetic stability: archived FM energy is below the native AFM reference")
        if self.excitation_windows and record.member.material_family == "altermagnet":
            reasons.append("Local dd/CT window outside the corundum spin model")
        if self.jacobian_fn is _response_jacobian and (
            record.pressure_policy is None or "native_model" not in meta
        ):
            reasons.append("Missing microscopic model or pressure policy for identifiability")
        ok, reason = record.pressure_audit()
        if not ok or meta.get("requires_vc_relax"):
            reasons.append(
                reason if not ok else meta.get("pressure_reason", "Pressure trial requires vc-relax")
            )
        distances = site_distances(record.material)
        np.fill_diagonal(distances, np.inf)
        minimum = min(float(distances.min()), shortest_image(record.material.lattice))
        if minimum < 1.5:
            reasons.append("Minimum interatomic distance below 1.5 Å")
        diag = None
        if not reasons:
            try:
                diag = compute_identifiability_diagnostics(
                    self.jacobian_fn(record), cond_threshold=self.cond_threshold
                )
            except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
                reasons.append(f"Identifiability calculation failed: {exc}")
            if diag and not diag.well_conditioned:
                reasons.append(
                    "Identifiability failed for the rank-deficient or ill-conditioned response Jacobian"
                )
        diagnostics = asdict(diag) if diag else None
        if diagnostics and not isfinite(diag.condition_number):
            diagnostics["condition_number"] = "infinity"
        return dict(
            candidate_id=record.member.member_id,
            epistemic_status="rejected_candidate" if reasons else "theoretical_candidate",
            reasons=reasons,
            design=_design_coordinates(record),
            stability_level=s.evidence_level,
            stability=asdict(s),
            min_interatomic_distance_ang=minimum,
            audit_flags=record.audit_flags,
            identifiability_diagnostics=diagnostics,
        )

    def rank(self, records, rows):
        evaluations = []
        for r in records:
            row = rows[r.member.member_id]
            values = row.get("native_observables", row["surrogate_observables"])
            metrics = {
                _MAGNON: values[_MAGNON],
                "gp_std_mev": row["gp_std_mev"],
                "relative_compute_cost": (len(r.material.sites) / 4) ** 3,
            }
            for name, (lo, hi) in self.excitation_windows.items():
                metrics[name + "_window_miss_ev"] = max(lo - values[name], values[name] - hi, 0.0)
            row["objectives"] = metrics
            evaluations.append(
                CandidateEvaluation(
                    CandidateMaterial(r.member.member_id, r.material),
                    True,
                    [],
                    metrics,
                    {},
                    None,
                    "Native oxide model",
                    "Conditional stability",
                    "Phonon and enthalpy checks",
                    r.provenance.data_category,
                    r.provenance.parameter_source,
                )
            )
        ranks = pareto_non_dominated_ranks(evaluations, self.objectives)
        for r, rank in zip(records, ranks):
            rows[r.member.member_id]["pareto_rank"] = rank
        return sorted(records, key=lambda r: (rows[r.member.member_id]["pareto_rank"], r.member.member_id))


def _predict_row(gp, r, row, threshold):
    channels, distance, ratio = gp.predict(r)
    mean, std = channels[_MAGNON]
    row.update(
        surrogate_prediction=mean,
        gp_std_mev=std,
        uncertainty_interval_95=(mean - 1.96 * std, mean + 1.96 * std),
        surrogate_observables={k: mu for k, (mu, _) in channels.items()},
        uncertainty_intervals_95={k: (mu - 1.96 * s, mu + 1.96 * s) for k, (mu, s) in channels.items()},
        ood_score=max(distance, ratio),
        ood_threshold=threshold,
        ood_triggered=max(distance, ratio) > threshold,
        high_fidelity_value=None,
        abs_surrogate_hf_discrepancy=None,
    )


def _query(evaluator_fn, r, targets):
    values = evaluator_fn(replace(r, observables={}))
    for name in targets:
        if name not in values or not np.isfinite(values[name]):
            raise ValueError(f"Missing or nonfinite native observable {name}")
    return {name: float(value) for name, value in values.items() if np.isfinite(value)}


@dataclass
class ActiveDiscoveryLoop:
    designer: ConstrainedInverseDesigner = field(default_factory=ConstrainedInverseDesigner)
    iterations: int = 2
    kappa: float = 2.0
    evaluator_fn: Callable = evaluate_native_observables

    def run(self, initial_records, candidates) -> ParetoRecommendationBundle:
        """Query fresh calibration labels, acquire by UCB, verify OOD and rerank until the front is native."""
        if (
            not isinstance(self.iterations, int)
            or self.iterations < 0
            or not np.isfinite(self.kappa)
            or self.kappa < 0
        ):
            raise ValueError("Acquisition count and UCB multiplier must be nonnegative")
        initial, pool = list(initial_records), list(candidates)
        ids = [r.member.member_id for r in (*initial, *pool)]
        if not initial or len(set(ids)) != len(ids):
            raise ValueError("Provide an initial set and unique, disjoint calibration and candidate IDs")
        designer = self.designer
        targets = (_MAGNON, *designer.excitation_windows)
        rows, failures, training, history = {}, [], [], []
        for r in (*initial, *pool):
            _assert_blind(r)
            row = designer.assess_constraints(r)
            if row["reasons"]:
                failures.append(row)
            else:
                rows[r.member.member_id] = row
        solver_errors = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)

        def reject(row, reason):
            row["epistemic_status"] = "failure_case"
            row["reasons"].append(reason)
            failures.append(row)
            del rows[row["candidate_id"]]

        for r in initial:
            row = rows.get(r.member.member_id)
            if row is not None:
                try:
                    training.append(replace(r, observables=_query(self.evaluator_fn, r, targets)))
                except solver_errors as exc:
                    reject(row, f"Native calibration failed: {exc}")
        provenance = ProvenanceRecord(
            "unverified_prediction",
            "Native-calibrated GP and constrained Pareto selection",
            notes="Uncertainty intervals describe the conditional GP. Relative DFT cost is (atom count/4)^3. "
            "Identifiability uses structural metrics and native ligand occupation conditional on composition.",
        )
        if not training:
            for r in pool:
                if r.member.member_id in rows:
                    reject(rows[r.member.member_id], "No admissible native calibration samples")
            return ParetoRecommendationBundle(
                (), tuple(designer.objectives), provenance, rejected_or_failed_cases=tuple(failures)
            )
        remaining = [r for r in pool if r.member.member_id in rows]
        gp = _ObservableGP(training, targets)

        def verify(r, purpose):
            row = rows[r.member.member_id]
            try:
                values = _query(self.evaluator_fn, r, targets)
            except solver_errors as exc:
                reject(row, f"{purpose} failed: {exc}")
                return None
            error = abs(values[_MAGNON] - row["surrogate_prediction"])
            row.update(
                native_observables=values,
                high_fidelity_value=values[_MAGNON],
                abs_surrogate_hf_discrepancy=error,
                verification=purpose,
                fallback_solver=_native_solver_name(r, self.evaluator_fn),
            )
            errors_mev = [
                error,
                *(
                    1000 * abs(values[k] - row["surrogate_observables"][k])
                    for k in designer.excitation_windows
                ),
            ]
            if max(errors_mev) > designer.max_surrogate_error_mev:
                reject(row, f"Native discrepancy exceeds {designer.max_surrogate_error_mev:g} meV")
            return values

        for step in range(min(self.iterations, len(remaining))):
            for r in remaining:
                _predict_row(gp, r, rows[r.member.member_id], designer.ood_threshold)
            ucb = gp.models[_MAGNON].upper_confidence_bound(
                [item.feature_vector for item in remaining], minimize=False, kappa=self.kappa
            )
            selected = int(np.argmax(ucb))
            r = remaining.pop(selected)
            row = rows[r.member.member_id]
            count = len(training)
            values = verify(r, "active acquisition")
            if values is not None:
                # Even a failed extrapolation supplies a valid native training label.
                training.append(replace(r, observables=values))
                gp = _ObservableGP(training, targets)
            history.append(
                dict(
                    step=step + 1,
                    candidate_id=r.member.member_id,
                    epistemic_status=row["epistemic_status"],
                    training_count_before=count,
                    training_count_after=len(training),
                    ucb_mev=float(ucb[selected]),
                    surrogate_prediction=row["surrogate_prediction"],
                    high_fidelity_value=row["high_fidelity_value"],
                    ood_triggered=row["ood_triggered"],
                )
            )
        for r in remaining:
            row = rows[r.member.member_id]
            _predict_row(gp, r, row, designer.ood_threshold)
            if row["ood_triggered"]:
                verify(r, "OOD native fallback")

        # A verification can change dominance or reject a front member. Promote and
        # recompute until every surviving rank-zero point has had an independent final call.
        final_verified = set()
        while True:
            ranked = designer.rank([r for r in pool if r.member.member_id in rows], rows)
            front = [r for r in ranked if rows[r.member.member_id]["pareto_rank"] == 0]
            pending = [r for r in front if r.member.member_id not in final_verified]
            if not pending:
                break
            for r in pending:
                verify(r, "Pareto native recomputation")
                final_verified.add(r.member.member_id)
        top = tuple(rows[r.member.member_id] for r in front)
        alternatives = tuple(
            rows[r.member.member_id] for r in ranked if rows[r.member.member_id]["pareto_rank"] > 0
        )
        plan = tuple(
            dict(
                candidate_id=row["candidate_id"],
                epistemic_status=row["epistemic_status"],
                priority=i + 1,
                stability_level=row["stability_level"],
                calculations=(
                    "QE vc-relax",
                    "relaxed SCF and ph.x q mesh",
                    "competing magnetic and phase enthalpies",
                    "downfold relaxed structure and repeat native ED/LSWT",
                ),
            )
            for i, row in enumerate(top + alternatives)
        )
        return ParetoRecommendationBundle(
            tuple(r.member.member_id for r in front),
            tuple(designer.objectives),
            provenance,
            top,
            alternatives,
            tuple(failures),
            plan,
            tuple(history),
        )
