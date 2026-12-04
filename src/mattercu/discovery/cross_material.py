"""Grouped transfer between oxide model systems with native verification of extrapolations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import reduce
import json
from math import gcd, lcm
from pathlib import Path
import sysconfig
from typing import ClassVar

import numpy as np

from mattercu.contracts.discovery import (
    EnsembleMemberSpec,
    GroupedSplitSpec,
    OODFallbackRecord,
    PressurePhasePolicy,
    StabilityAssessment,
)
from mattercu.contracts.hashing import canonical_hash, file_hash
from mattercu.contracts.records import OutOfDistributionError, ProvenanceRecord, ProvenanceViolationError
from mattercu.discovery._native import hematite_primitive, native_observables
from mattercu.discovery.ensembles import build_defect_supercell_ensemble, build_pressure_polymorph_ensemble
from mattercu.discovery.stability import assess_archived_s2_phonons
from mattercu.emulator.multi_fidelity import ParameterBounds, SplitIsolationContract, SplitLeakageError
from mattercu.structure import presets
from mattercu.structure.crystal import Material
from mattercu.uncertainty.gp import GaussianProcessSurrogate


_MAGNON = "magnon_zone_boundary_mev"
_TARGETS = (_MAGNON, "J1_eff_mev", "dd_peak_ev", "ct_gap_ev", "magnon_chiral_splitting_mev")


def _composition(counts):
    # Empirical formula independent of supercell size and species insertion order.
    amounts = {s: Fraction(str(v)).limit_denominator(1000000) for s, v in counts.items() if v}
    multiplier = lcm(*(n.denominator for n in amounts.values()))
    whole = {s: int(n * multiplier) for s, n in amounts.items()}
    divisor = reduce(gcd, whole.values())
    order = dict.fromkeys(["Sr", "La", "Nd", *sorted(set(whole) - {"O"}), "O"])
    return "".join(s + (str(whole[s] // divisor) if whole[s] != divisor else "") for s in order if s in whole)


@dataclass(frozen=True)
class MaterialFamilyRecord:
    """One physical design. GP descriptors are derived directly from the geometry and controls."""

    member: EnsembleMemberSpec
    material: Material
    observables: dict[str, float]
    stability: StabilityAssessment
    provenance: ProvenanceRecord
    audit_flags: tuple[str, ...] = ()
    pressure_policy: PressurePhasePolicy | None = None
    feature_vector: tuple[float, ...] = field(init=False)
    feature_names: ClassVar = (
        "volume_per_atom_ang3",
        "mean_spin",
        "sr_fraction",
        "ni_fraction",
        "fe_fraction",
        "oxygen_fraction",
        "biaxial_strain",
        "pressure_gpa",
        "ligand_scale",
    )

    def __post_init__(self):
        vector = self._microscopic_features()
        if not np.isfinite(vector).all():
            raise ValueError("Microscopic descriptors must be finite")
        object.__setattr__(self, "feature_vector", vector)
        object.__setattr__(self, "audit_flags", tuple(self.audit_flags))

    def _microscopic_features(self):
        counts = Counter(s.species for s in self.material.sites)
        n = len(self.material.sites)
        if not n:
            raise ValueError("An oxide design requires atomic sites")
        return (
            self.material.volume / n,
            sum(s.spin for s in self.material.sites) / n,
            *(counts[s] / n for s in ("Sr", "Ni", "Fe", "O")),
            float(self.material.metadata.get("inplane_strain", self.member.strain_tensor_diag[0])),
            self.member.pressure_gpa,
            float(self.material.metadata.get("ligand_scale", 1.0)),
        )

    def _checked_features(self):
        if self.feature_vector != self._microscopic_features():
            raise ValueError(f"Microscopic descriptors changed for frozen sample {self.member.member_id}")
        return self.feature_vector

    @property
    def epistemic_status(self):
        return self.member.epistemic_status

    def group_label(self, group_by: str) -> str:
        if group_by in ("material_family", "structure_type"):
            return getattr(self.member, group_by)
        if group_by == "composition":
            return _composition(self.member.composition_vector)
        if group_by == "pressure_regime":
            p = self.member.pressure_gpa
            if p < 0:
                return "tensile"
            if p == 0:
                return "ambient"
            return "moderate_pressure" if p < 10 else "high_pressure"
        raise ValueError(f"Unknown grouping {group_by!r}")

    def pressure_audit(self):
        p = self.member.pressure_gpa
        if self.pressure_policy is None:
            return (False, "Missing pressure phase policy") if p else (True, "Ambient pressure")
        reference = self.material.metadata.get("native_model", {}).get("reference_lattice")
        ratios = ()
        if reference is not None:

            def axial_ratio(lattice):
                # Reference cells are oriented in the physical basal/axial Cartesian frame.
                axes = np.linalg.norm(lattice, axis=0)
                return axes[2] / axes[0]

            ratios = (axial_ratio(np.asarray(reference)), axial_ratio(self.material.lattice))
        ok, reason, _ = self.pressure_policy.audit_pressure_regime(p, self.material.volume, *ratios)
        return ok, reason


def evaluate_native_observables(record: MaterialFamilyRecord) -> dict[str, float]:
    """Run Harrison-scaled LSWT and applicable local KH cluster ED from microscopic inputs."""
    kind = record.material.metadata.get("native_model", {}).get("kind")
    if kind not in ("plane", "bilayer", "corundum"):
        raise OutOfDistributionError("No native oxide Hamiltonian specified for this cell")
    ok, reason = record.pressure_audit()
    if not ok or record.material.metadata.get("requires_vc_relax"):
        raise ValueError(f"Native evaluation requires a relaxed phase: {reason}")
    return native_observables(record.material)


def _archive(filename):
    path = Path(__file__).resolve().parents[3] / "benchmarks" / "results" / filename
    if path.is_file():
        return path
    return Path(sysconfig.get_path("data")) / "share/mattercu/spectral" / filename


def _reference_cells(s2, la, nd):
    sr = s2["srcuo2"]
    sl = s2["slco_x025"]
    audit = s2["ndnio2_chpc_audit"]
    local = s2["parameter_propagation"]["nickelate_model_assumptions"]
    cluster = dict(kind="plane", element="Ni", delta_ct_ev=local["delta_ct_ev"], v_pd_ev=local["v_pd_ev"])
    # The Cu dp archives report the largest hopping. The relative orbital amplitudes
    # below are a modelling assumption. Use bare dp crystal fields with explicit ligands.
    cu_hopping_ratios = np.asarray(local["v_pd_ev"]) / max(local["v_pd_ev"])
    common = ("Fixed-B0 = 150 GPa, Harrison exponent 10 and local CT/Slater parameters are model inputs.",)
    sr_u = sl["hp_x"]["u_cu3d_ev"] - sl["hp_x"]["u_shift_vs_srcuo2_ev"]
    yield (
        presets.srcuo2(),
        "P4/mmm",
        "cuprate",
        dict(
            cluster,
            j1_ref_mev=sr["j1_u10p2581_mev"],
            u_ev=sr_u,
            element="Cu",
            cf_ev=sr["wannier_11wf"]["cf_hole_matrix_real_ev"],
            cf_imag_ev=sr["wannier_11wf"]["cf_hole_matrix_imag_ev"],
            v_pd_ev=(cu_hopping_ratios * sr["wannier_11wf"]["max_v_pd_ev"]).tolist(),
        ),
        common,
        "srcuo2",
        (),
    )
    ordered = build_defect_supercell_ensemble(
        presets.slco(),
        [(2, 2, 1)],
        vacancy_counts=(),
        dopant_species={"Sr": "La"},
        dopant_counts=(1, 3),
        spin_states=(0,),
        max_configs_per_cell=1,
    )
    for item in ordered:
        count = item.spec.defects[0].count
        item.material.name = "SLCO_xLa025" if count == 1 else "SLCO_xSr025"
        item.material.metadata.update(
            explicit_la_sites=True,
            nominal_composition=item.spec.formula,
            composition_model="explicit ordered 2x2x1 A-site substitution",
        )
        flags = (sl["structure_note"], "In-plane J uses the single-band 4t²/U estimate.")
        if count == 3:
            flags += ("25% Sr design uses the 25% La electronic inputs as an unverified transfer.",)
        hopping = sl["wannier_20wf"]["t_dd_nn_diag_ev"][3]
        yield (
            item.material,
            "P4/mmm",
            "cuprate",
            dict(
                cluster,
                j1_ref_mev=4000 * hopping**2 / sl["hp_x"]["u_cu3d_ev"],
                u_ev=sl["hp_x"]["u_cu3d_ev"],
                element="Cu",
                cf_ev=sl["wannier_44wf"]["cf_hole_matrix_real_ev"],
                cf_imag_ev=sl["wannier_44wf"]["cf_hole_matrix_imag_ev"],
                v_pd_ev=(cu_hopping_ratios * sl["wannier_44wf"]["max_v_pd_ev"]).tolist(),
            ),
            common + flags,
            None,
            item.spec.defects,
        )
    bilayer = presets.la3ni2o7_i4mmm_primitive()
    # Rotate the bct primitive basis into conventional basal/axial Cartesian directions for epitaxy.
    v1, v2, v3 = bilayer.lattice
    a, b, c = np.linalg.norm([v1 - v2, v1 - v3, v2 + v3], axis=1) / 2
    bilayer.lattice = np.array([[a, b, c], [-a, b, c], [a, -b, c]])
    bands = la["wannier_10wf"]
    u = la["hp_x"]["u_ev"]
    yield (
        bilayer,
        "I4/mmm",
        "nickelate",
        dict(
            cluster,
            kind="bilayer",
            u_ev=u,
            cf_ev=la["wannier_31wf"]["bare_cf_hole_diag_ev"],
            v_pd_ev=la["wannier_31wf"]["t_dL_intra_ev"],
            j1_ref_mev=4000 * bands["t_parallel_dx2y2_ev"] ** 2 / u,
            j_perp_ref_mev=4000 * bands["t_perp_diag_ev"][0] ** 2 / u,
        ),
        common
        + (
            "4t²/U bilayer spin model with local 3d8 plaquette ED.",
            f"At U=4 eV the archived bilayer E_FM - E_AFM is {s2['la3ni2o7']['e_fm_minus_e_afm_u4_mev']:.2f} meV. "
            "Magnetic order at the linear-response U requires an enthalpy comparison.",
            s2["la3ni2o7"]["u9p4721_negative_convergence_note"],
        ),
        "la3ni2o7",
        (),
    )
    yield (
        presets.ndnio2(),
        "P4/mmm",
        "nickelate",
        dict(
            cluster,
            u_ev=audit["hubbard_u_ni3d_ev"],
            j1_ref_mev=audit["j1_ns_mev"],
            cf_ev=nd["nm_5wf_crystal_field_and_edrixs"]["cf_hole_diag_ev"],
            metastable_reference=not audit["afm_ground_state_stable"],
        ),
        common
        + tuple(audit["audit_flags"])
        + ("Nd local cluster uses a d-only Wannier field and assumed ligand mixing.",),
        None,
        (),
    )
    yield (
        hematite_primitive(),
        "R-3c",
        "altermagnet",
        dict(kind="corundum", j1_ref_mev=8.0),
        (
            "R-3c centrosymmetric structure. Opposite magnon chiralities arise in the assumed four-Fe exchange model.",
            "Fixed-B0 = 150 GPa and exchange constants are screening assumptions.",
        ),
        None,
        (),
    )


def build_reference_material_batch(
    s2_archive_path=None, s2_la3ni2o7_path=None
) -> tuple[MaterialFamilyRecord, ...]:
    """Build frozen native-model references on explicit oxide cells at 0, 4 and 12 GPa."""
    path = (
        Path(s2_archive_path) if s2_archive_path is not None else _archive("abinitio_s2_closure_summary.json")
    )
    la_path = (
        Path(s2_la3ni2o7_path)
        if s2_la3ni2o7_path is not None
        else _archive("abinitio_la3ni2o7_phy_summary.json")
    )
    s2 = json.loads(path.read_text())
    la = json.loads(la_path.read_text())
    nd_filename = Path(s2["ndnio2_chpc_audit"]["source_file"]).name
    nd_path = path.with_name(nd_filename)
    if not nd_path.is_file():
        nd_path = _archive(nd_filename)
    hashes = {p.name: file_hash(p) for p in (path, la_path, nd_path)}
    if hashes[nd_path.name] != s2["ndnio2_chpc_audit"]["source_sha256"]:
        raise ValueError("NdNiO2 microscopic source does not match the S2 audit")
    phonons = assess_archived_s2_phonons(path)
    records = []
    for base, symmetry, family, model, flags, phonon_key, defects in _reference_cells(
        s2, la, json.loads(nd_path.read_text())
    ):
        model["reference_lattice"] = base.lattice.tolist()
        sources = {} if model["kind"] == "corundum" else {path.name: hashes[path.name]}
        if model["kind"] == "bilayer":
            sources[la_path.name] = hashes[la_path.name]
        if base.name == "NdNiO2":
            sources[nd_path.name] = hashes[nd_path.name]
        base.metadata.update(
            material_family=family, native_model=model, archive_sha256=sources, reference_name=base.name
        )
        policy = PressurePhasePolicy(base.volume, 150.0)
        members = build_pressure_polymorph_ensemble(
            {symmetry: base}, (0, 4, 12), policy=policy, biaxial_strains=(0, -0.01)
        )
        for item in members:
            mat = item.material
            mat.name = item.spec.member_id.replace("/", "_")
            spec = replace(item.spec, member_id=mat.name, defects=defects)
            provenance = ProvenanceRecord(
                "unverified_prediction",
                "Preset structure and native forward models with "
                + ("archived microscopic inputs" if sources else "assumed exchange"),
                citations=(base.metadata["reference"], *sources),
                notes=" ".join(flags),
            )
            if phonon_key and spec.pressure_gpa == 0 and mat.metadata["inplane_strain"] == 0:
                stability = replace(phonons[phonon_key], member_id=mat.name)
            else:
                stability = StabilityAssessment(
                    mat.name,
                    "not_evaluated",
                    None,
                    None,
                    notes="This geometry needs its own phonon and competing-phase calculations.",
                )
            record = MaterialFamilyRecord(spec, mat, {}, stability, provenance, flags, policy)
            records.append(replace(record, observables=evaluate_native_observables(record)))
    return tuple(records)


class _ObservableGP:
    """Independent Matérn outputs on a common training design, allowing missing physical channels."""

    def __init__(self, records, targets):
        x = np.array([r._checked_features() for r in records])
        self.center = x.mean(axis=0)
        self.scale = np.where(x.std(axis=0) > 1e-10, x.std(axis=0), 1.0)
        z = (x - self.center) / self.scale
        # Ridge in standardized coordinates retains sensitivity along unobserved directions.
        self.precision = np.linalg.inv(z.T @ z / len(z) + 0.02 * np.eye(x.shape[1]))
        self.models = {}
        self.reference_std = {}
        for name in targets:
            rows = [i for i, r in enumerate(records) if name in r.observables]
            if not rows:
                continue
            y = np.array([records[i].observables[name] for i in rows])
            if not np.isfinite(y).all():
                raise ValueError(f"Nonfinite training target {name}")
            gp = GaussianProcessSurrogate().fit(x[rows], y, optimize=False)
            self.models[name] = gp
            # A floor of 20% of training spread avoids dividing by interpolation noise.
            # For constant targets, use the GP's unit prior standard deviation.
            spread = float(y.std()) if y.std() > 1e-12 else 1.0
            self.reference_std[name] = max(float(gp.predict(x[rows])[1].mean()), 0.2 * spread)
        if _MAGNON not in self.models:
            raise ValueError(f"Training requires {_MAGNON}")

    def predict(self, record):
        x = np.asarray(record._checked_features())
        z = (x - self.center) / self.scale
        distance = float(np.sqrt(max(0.0, z @ self.precision @ z) / len(z)))
        predictions = {}
        ratios = []
        for name, gp in self.models.items():
            if name in ("ct_gap_ev", "dd_peak_ev") and record.member.material_family == "altermagnet":
                continue
            if name == "magnon_chiral_splitting_mev" and record.member.material_family != "altermagnet":
                continue
            mu, sigma = (float(a[0]) for a in gp.predict(x))
            predictions[name] = (mu, sigma)
            ratios.append(sigma / self.reference_std[name])
        return predictions, distance, max(ratios)


def _geometry_key(mat):
    # Canonicalize periodic origin and site order. Names, labels and metadata cannot disguise a copy.
    species = [s.species for s in mat.sites]
    anchor = min(set(species), key=lambda s: (species.count(s), s))
    frac = mat.frac_coords
    positions = min(
        sorted((s, *np.round((f - origin) % 1, 9) % 1) for s, f in zip(species, frac))
        for s0, origin in zip(species, frac)
        if s0 == anchor
    )
    return canonical_hash(
        [np.round(mat.lattice @ mat.lattice.T, 9).tolist(), [list(row) for row in positions]]
    )


def _assert_blind(record):
    for provenance in (record.provenance, record.member.provenance):
        provenance.assert_blind_for("cross-material transfer")
        if provenance.used_target_observables:
            raise ProvenanceViolationError(
                f"{record.member.member_id} used target observables {provenance.used_target_observables}"
            )


def _partition(records, split, blind):
    # Revalidate even if the deserialized contract was supplied by an external caller.
    split = GroupedSplitSpec(split.group_by, split.train_groups, split.holdout_groups)
    train, holdout = [], []
    seen_ids, seen_cells = set(), set()
    for r in records:
        label = r.group_label(split.group_by)
        if label not in (*split.train_groups, *split.holdout_groups):
            continue
        cell = _geometry_key(r.material)
        if r.member.member_id in seen_ids or cell in seen_cells:
            raise SplitLeakageError(f"Duplicate member or physical material: {r.member.member_id}")
        seen_ids.add(r.member.member_id)
        seen_cells.add(cell)
        if blind:
            _assert_blind(r)
        (train if label in split.train_groups else holdout).append(r)
    for rows, labels in ((train, split.train_groups), (holdout, split.holdout_groups)):
        if not rows or set(labels) != {r.group_label(split.group_by) for r in rows}:
            raise ValueError("Every requested train and holdout group must contain samples")
    # Equivalent unit/supercells can differ by a few ulps in their volume per atom.
    x = np.round([r.feature_vector for r in train], 10)
    bounds = ParameterBounds(
        MaterialFamilyRecord.feature_names,
        x.min(axis=0),
        x.min(axis=0) + np.maximum(np.ptp(x, axis=0), 1.0),
    )
    SplitIsolationContract(bounds).validate(x, X_holdout=np.round([r.feature_vector for r in holdout], 10))
    return train, holdout


@dataclass(frozen=True)
class GroupedHoldoutResult:
    split: GroupedSplitSpec
    claim_blind_transfer: bool
    train_ids: tuple[str, ...]
    holdout_ids: tuple[str, ...]
    predictions: tuple[dict, ...]
    fallback_records: tuple[OODFallbackRecord, ...]
    failure_cases: tuple[dict, ...]
    metrics: dict
    primary_observable: str = _MAGNON


def _native_solver_name(record, evaluator):
    if evaluator is evaluate_native_observables:
        return "HarrisonSuperexchangeModel + LSWTSolver" + (
            "" if record.member.material_family == "altermagnet" else " + NiOClusterRIXSModel"
        )
    return getattr(evaluator, "__name__", type(evaluator).__name__)


def evaluate_grouped_holdout(
    records,
    split: GroupedSplitSpec,
    *,
    evaluator_fn=evaluate_native_observables,
    ood_threshold=2.5,
    claim_blind_transfer=True,
    error_tolerance_mev=15.0,
) -> GroupedHoldoutResult:
    """Score pre-fallback GP intervals against frozen native labels. Tolerance applies to the magnon at X."""
    if (
        not np.isfinite([ood_threshold, error_tolerance_mev]).all()
        or min(ood_threshold, error_tolerance_mev) < 0
    ):
        raise ValueError("OOD and error thresholds must be finite and nonnegative")
    train, holdout = _partition(records, split, claim_blind_transfer)
    gp = _ObservableGP(train, _TARGETS)
    predictions, fallbacks, failures = [], [], []
    errors = {name: [] for name in gp.models}
    for r in holdout:
        uid = r.member.member_id
        predicted, distance, uncertainty_ratio = gp.predict(r)
        score = max(distance, uncertainty_ratio)
        triggered = score > ood_threshold
        mu = predicted[_MAGNON][0]
        channels = {}
        for name, (mean, std) in predicted.items():
            if name not in r.observables:
                continue
            truth = float(r.observables[name])
            if not np.isfinite(truth):
                raise ValueError(f"Nonfinite holdout reference {name} for {uid}")
            interval = (mean - 1.96 * std, mean + 1.96 * std)
            err, covered = abs(truth - mean), interval[0] <= truth <= interval[1]
            channels[name] = dict(
                mean=mean, std=std, interval_95=interval, reference=truth, abs_error=err, covered_95=covered
            )
            errors[name].append((err, covered))
        if _MAGNON not in channels:
            raise ValueError(f"Missing holdout reference {_MAGNON} for {uid}")
        hf, reason = None, ""
        if triggered:
            try:
                verified = evaluator_fn(replace(r, observables={}))
                for name in channels:
                    if name in verified:
                        value = float(verified[name])
                        if not np.isfinite(value):
                            raise ValueError(f"Nonfinite native response for {name}")
                        channels[name].update(
                            high_fidelity_value=value,
                            abs_fallback_error=abs(value - channels[name]["mean"]),
                        )
                if _MAGNON not in verified:
                    raise ValueError(f"Missing native response for {_MAGNON}")
                hf = float(verified[_MAGNON])
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                hf, reason = None, str(exc)
        fallback = OODFallbackRecord(
            uid,
            triggered,
            "max(normalized_mahalanobis, GP_std_ratio)",
            score,
            ood_threshold,
            _native_solver_name(r, evaluator_fn) if triggered else "",
            mu,
            hf,
            None if hf is None else abs(hf - mu),
        )
        fallbacks.append(fallback)
        if channels[_MAGNON]["abs_error"] > error_tolerance_mev:
            reason = reason or "Held-out magnon error exceeds tolerance"
        if fallback.abs_fallback_error is not None and fallback.abs_fallback_error > error_tolerance_mev:
            reason = reason or "Native recomputation discrepancy exceeds tolerance"
        status = "failure_case" if reason else r.epistemic_status
        if reason:
            failures.append(
                dict(
                    candidate_id=uid,
                    epistemic_status=status,
                    reason=reason,
                    ood_triggered=triggered,
                    abs_holdout_error_mev=channels[_MAGNON]["abs_error"],
                    error_tolerance_mev=error_tolerance_mev,
                    abs_fallback_error=fallback.abs_fallback_error,
                )
            )
        predictions.append(
            dict(
                candidate_id=uid,
                epistemic_status=status,
                group=r.group_label(split.group_by),
                mahalanobis=distance,
                gp_uncertainty_ratio=uncertainty_ratio,
                observables=channels,
                unavailable_channels=tuple(
                    name for name in _TARGETS if name in r.observables and name not in predicted
                ),
                audit_flags=r.audit_flags,
            )
        )
    metrics = {
        name: dict(
            n=len(rows),
            mae=float(np.mean([e for e, _ in rows])),
            empirical_coverage_95=float(np.mean([c for _, c in rows])),
        )
        for name, rows in errors.items()
        if rows
    }
    return GroupedHoldoutResult(
        split,
        claim_blind_transfer,
        tuple(r.member.member_id for r in train),
        tuple(r.member.member_id for r in holdout),
        tuple(predictions),
        tuple(fallbacks),
        tuple(failures),
        metrics,
    )
