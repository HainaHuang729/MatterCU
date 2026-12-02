"""Multi-stage high-throughput screening pipeline with Pareto ranking and uncertainty reporting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from nickelsim.hamiltonian.spin import SpinHamiltonian
from nickelsim.screening.candidates import CandidateMaterial
from nickelsim.spectroscopy.kpath import square_2d_path
from nickelsim.spectroscopy.lswt import LSWTSolver, UnstableMagneticStateError


def _min_periodic_interatomic_distance(material: Any) -> float:
    """Compute shortest distance (Angstrom) between any two distinct periodic images of sites."""
    n = len(material.sites)
    if n < 2:
        return float(np.min(np.linalg.norm(material.lattice, axis=1)))
    shifts = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.float64)
    shift_cart = shifts @ material.lattice
    cart = material.cart_coords
    min_d = np.inf
    for i in range(n):
        for j in range(n):
            imgs = (cart[j] - cart[i])[None, :] + shift_cart
            dists = np.linalg.norm(imgs, axis=1)
            if i == j:
                dists = dists[dists > 1e-8]
            if len(dists) > 0:
                min_d = min(min_d, float(np.min(dists)))
    return float(min_d)


@dataclass
class ScreeningCriteria:
    """Physical filtering criteria and Pareto multi-objective specification."""

    min_interatomic_dist_ang: float = 1.4
    require_phonon_stable: bool = False
    require_lswt_stable: bool = True
    min_magnon_bandwidth_mev: float = 0.0
    max_magnon_bandwidth_mev: float | None = None
    min_abs_j_mev: float = 0.0
    objectives: dict[str, str] = field(
        default_factory=lambda: {"magnon_bandwidth_mev": "maximize", "volume_ang3": "minimize"}
    )


@dataclass
class CandidateEvaluation:
    """Full physical assessment, uncertainties, Pareto rank, and experimental guidance."""

    candidate: CandidateMaterial
    passed_filters: bool
    failure_reasons: list[str]
    observables: dict[str, float]
    uncertainties: dict[str, float]
    pareto_rank: int | None
    physical_basis: str
    model_limitations: str
    experimental_recommendation: str
    data_category: str
    reference: str


def pareto_non_dominated_ranks(
    evaluations: Sequence[CandidateEvaluation],
    objectives: dict[str, str],
) -> list[int | None]:
    """Compute Pareto non-dominated frontier ranks (0 = Pareto front; None for filtered-out candidates).

    Strictly avoids arbitrary linear-weighted pseudo-scores.
    """
    ranks: list[int | None] = [None] * len(evaluations)
    valid_indices = [i for i, ev in enumerate(evaluations) if ev.passed_filters]
    if not valid_indices or not objectives:
        return ranks

    obj_keys = list(objectives.keys())
    signs = np.array([1.0 if objectives[k] == "maximize" else -1.0 for k in obj_keys], dtype=np.float64)
    vals = np.array(
        [[float(evaluations[i].observables.get(k, -np.inf)) * signs[idx] for idx, k in enumerate(obj_keys)]
         for i in valid_indices],
        dtype=np.float64,
    )

    remaining = set(range(len(valid_indices)))
    current_rank = 0
    while remaining:
        front: list[int] = []
        rem_list = sorted(remaining)
        for p in rem_list:
            dominated = False
            for q in rem_list:
                if p == q:
                    continue
                if np.all(vals[q] >= vals[p] - 1e-12) and np.any(vals[q] > vals[p] + 1e-12):
                    dominated = True
                    break
            if not dominated:
                front.append(p)
        for p in front:
            ranks[valid_indices[p]] = current_rank
            remaining.remove(p)
        current_rank += 1
    return ranks


@dataclass
class ScreeningResult:
    """Aggregated screening outcomes sorted by Pareto rank with JSON export."""

    evaluations: list[CandidateEvaluation]
    passed: list[CandidateEvaluation]
    pareto_front: list[CandidateEvaluation]
    criteria: ScreeningCriteria

    def summary_table(self) -> list[dict[str, Any]]:
        """Return compact tabular summary dicts without arbitrary weighted scores."""
        rows = []
        for ev in self.evaluations:
            rows.append(
                {
                    "candidate_id": ev.candidate.candidate_id,
                    "passed": ev.passed_filters,
                    "pareto_rank": ev.pareto_rank,
                    "observables": ev.observables,
                    "uncertainties": ev.uncertainties,
                    "data_category": ev.data_category,
                    "failure_reasons": ev.failure_reasons,
                }
            )
        return rows

    def to_json(self, path: str | Path) -> None:
        """Serialize screening report and scientific disclaimers to JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_candidates": len(self.evaluations),
            "n_passed": len(self.passed),
            "n_pareto_front": len(self.pareto_front),
            "objectives": self.criteria.objectives,
            "scientific_disclaimer": (
                "Candidates are ordered solely by multi-objective Pareto dominance over computed "
                "physical observables. NickelSim does NOT assign empirical Tc scores."
            ),
            "evaluations": [
                {
                    "candidate_id": ev.candidate.candidate_id,
                    "passed_filters": ev.passed_filters,
                    "pareto_rank": ev.pareto_rank,
                    "failure_reasons": ev.failure_reasons,
                    "observables": ev.observables,
                    "uncertainties": ev.uncertainties,
                    "physical_basis": ev.physical_basis,
                    "model_limitations": ev.model_limitations,
                    "experimental_recommendation": ev.experimental_recommendation,
                    "data_category": ev.data_category,
                    "reference": ev.reference,
                    "modifications": ev.candidate.modifications,
                }
                for ev in self.evaluations
            ],
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class MaterialsScreener:
    """Physics-driven multi-stage high-throughput material screener."""

    def __init__(
        self,
        hamiltonian_builder: Callable[[CandidateMaterial], SpinHamiltonian],
        criteria: ScreeningCriteria | None = None,
        phonon_evaluator: Callable[[CandidateMaterial], tuple[bool, float]] | None = None,
        wannier_evaluator: Callable[[CandidateMaterial], dict[str, float]] | None = None,
        uncertainty_evaluator: Callable[[CandidateMaterial, dict[str, float]], dict[str, float]] | None = None,
        lswt_n_q: int = 12,
    ) -> None:
        self.hamiltonian_builder = hamiltonian_builder
        self.criteria = criteria or ScreeningCriteria()
        self.phonon_evaluator = phonon_evaluator
        self.wannier_evaluator = wannier_evaluator
        self.uncertainty_evaluator = uncertainty_evaluator
        self.lswt_n_q = int(lswt_n_q)

    def _recommend_experiment(self, cand: CandidateMaterial, obs: dict[str, float]) -> str:
        bw = obs.get("magnon_bandwidth_mev", 0.0)
        parts = []
        if abs(cand.pressure_gpa) > 1.0:
            parts.append(f"High-pressure XRD/DAC cell check near {cand.pressure_gpa:.1f} GPa")
        if bw > 20.0:
            parts.append("Ni/Cu L3-edge RIXS for high-energy paramagnon dispersion")
        else:
            parts.append("Inelastic neutron scattering (INS) for low-energy spin excitations")
        if cand.modifications.get("type") == "oxygen_vacancy":
            parts.append("STEM/EELS or neutron diffraction for apical/planar oxygen stoichiometry")
        return "; ".join(parts) + "."

    def screen(self, candidates: Sequence[CandidateMaterial]) -> ScreeningResult:
        """Evaluate, filter, quantify uncertainty, and Pareto-rank candidate structures."""
        crit = self.criteria
        evals: list[CandidateEvaluation] = []

        for cand in candidates:
            reasons: list[str] = []
            obs: dict[str, float] = {
                "volume_ang3": float(cand.material.volume),
                "min_interatomic_dist_ang": _min_periodic_interatomic_distance(cand.material),
            }

            if obs["min_interatomic_dist_ang"] < crit.min_interatomic_dist_ang:
                reasons.append(
                    f"Steric clash: min_dist={obs['min_interatomic_dist_ang']:.3f} A < {crit.min_interatomic_dist_ang:.3f} A"
                )

            if self.phonon_evaluator is not None:
                is_ph_stable, min_freq_thz = self.phonon_evaluator(cand)
                obs["min_phonon_thz"] = float(min_freq_thz)
                if crit.require_phonon_stable and not is_ph_stable:
                    reasons.append(f"Dynamical phonon instability (min_freq={min_freq_thz:.3f} THz)")

            if self.wannier_evaluator is not None:
                obs.update({k: float(v) for k, v in self.wannier_evaluator(cand).items()})

            ham = self.hamiltonian_builder(cand)
            max_j = max((float(np.max(np.abs(b.matrix))) for b in ham.bonds), default=0.0)
            obs["max_abs_j_mev"] = max_j
            if max_j < crit.min_abs_j_mev:
                reasons.append(f"Exchange scale {max_j:.3f} meV < min_abs_j_mev={crit.min_abs_j_mev:.3f} meV")

            # LSWT spin-wave stability & bandwidth
            if ham.n_sub >= 1:
                kp = square_2d_path(
                    n_per_segment=self.lswt_n_q,
                    supercell_matrix=ham.material.metadata.get("supercell_matrix"),
                )
                try:
                    lswt = LSWTSolver(ham).solve(kp)
                    bw = float(np.max(lswt.energies_mev))
                    gap = float(np.min(lswt.energies_mev))
                    obs["magnon_bandwidth_mev"] = bw
                    obs["spin_gap_mev"] = gap
                    if bw < crit.min_magnon_bandwidth_mev:
                        reasons.append(f"Magnon bandwidth {bw:.2f} < {crit.min_magnon_bandwidth_mev:.2f} meV")
                    if crit.max_magnon_bandwidth_mev is not None and bw > crit.max_magnon_bandwidth_mev:
                        reasons.append(f"Magnon bandwidth {bw:.2f} > {crit.max_magnon_bandwidth_mev:.2f} meV")
                except UnstableMagneticStateError as exc:
                    obs["magnon_bandwidth_mev"] = 0.0
                    if crit.require_lswt_stable:
                        reasons.append(f"LSWT magnetic state unstable: {exc}")

            unc = (
                self.uncertainty_evaluator(cand, obs)
                if self.uncertainty_evaluator is not None
                else {}
            )

            passed = len(reasons) == 0
            basis = (
                f"Periodic structural check, Hamiltonian exchange ({max_j:.2f} meV), and Colpa LSWT "
                f"over {len(ham.bonds)} symmetry bonds."
            )
            limitations = (
                "Classical/semiclassical LSWT and geometric descriptors capture magnetic stability and energy scales ONLY; "
                "they do NOT predict superconducting Tc or electronic pairing."
            )
            evals.append(
                CandidateEvaluation(
                    candidate=cand,
                    passed_filters=passed,
                    failure_reasons=reasons,
                    observables=obs,
                    uncertainties=unc,
                    pareto_rank=None,
                    physical_basis=basis,
                    model_limitations=limitations,
                    experimental_recommendation=self._recommend_experiment(cand, obs),
                    data_category=str(ham.metadata.get("data_category", cand.provenance)),
                    reference=str(ham.metadata.get("reference", "")),
                )
            )

        ranks = pareto_non_dominated_ranks(evals, crit.objectives)
        for ev, r in zip(evals, ranks):
            ev.pareto_rank = r

        evals.sort(key=lambda e: (e.pareto_rank if e.pareto_rank is not None else 10**6, e.candidate.candidate_id))
        passed_list = [e for e in evals if e.passed_filters]
        pareto_front = [e for e in evals if e.pareto_rank == 0]
        return ScreeningResult(
            evaluations=evals,
            passed=passed_list,
            pareto_front=pareto_front,
            criteria=crit,
        )
