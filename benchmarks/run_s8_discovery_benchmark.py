"""Reproduce the S8 pressure, vacancy, oxide transfer and inverse-design archive."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

# Set before the first numerical import, including in the array worker.
os.environ.update(
    VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from mattercu.contracts.discovery import ChemicalPotentialBounds, GroupedSplitSpec, PressurePhasePolicy
from mattercu.contracts.hashing import canonical_hash, file_hash
from mattercu.contracts.records import ProvenanceViolationError
from mattercu.discovery import (
    ActiveDiscoveryLoop,
    ConstrainedInverseDesigner,
    assess_archived_s2_phonons,
    build_defect_supercell_ensemble,
    build_discovery_job_manifest,
    build_nonideal_crystal_ensemble,
    build_reference_material_batch,
    evaluate_defect_formation_energy,
    evaluate_grouped_holdout,
    evaluate_native_observables,
    evaluate_pressure_enthalpy_and_magnetic_order,
)
from mattercu.electronic.qe import RY_TO_EV
from mattercu.electronic.workflow import SlurmConfig
from mattercu.emulator.multi_fidelity import SplitLeakageError
from mattercu.structure import presets
from mattercu.workflows import TaskStore


RESULTS = ROOT / "benchmarks/results"
S2 = RESULTS / "abinitio_s2_closure_summary.json"
ARCHIVE = RESULTS / "s8_materials_discovery_summary.json"
SEED = 1708
MAGNON = "magnon_zone_boundary_mev"
LIVE = "live_qe_srcuo2_pressure_and_defects"
QE_CONTENT_HASH = "6f4e964fac7fdd7a258a10e9fc1c5b97fa04f5fabadc9ab0481f131cc4d8479b"


def read_inputs(qe_summary, pytest_log):
    """Only the two observations are imported. Every derived section is recomputed."""
    archived = {}
    if qe_summary is None or pytest_log is None:
        archived = json.loads(ARCHIVE.read_bytes())
    if qe_summary is None:
        snapshot = archived[LIVE]["qe_summary"]
        source_hash = archived[LIVE]["qe_summary_file_sha256"]
    else:
        source = qe_summary.read_bytes()
        snapshot = json.loads(source)
        source_hash = sha256(source).hexdigest()
    # Bind the out-of-band Slurm metadata and teardown diagnosis to their actual campaign.
    if canonical_hash(snapshot) != QE_CONTENT_HASH:
        raise ValueError("The supplied QE summary does not match the parsed results of Slurm job 493677")
    if pytest_log is None:
        verification = archived["local_verification"]
    else:
        transcript = pytest_log.read_bytes()
        summary_line = transcript.decode().strip().splitlines()[-1]
        counts = re.fullmatch(
            r"(\d+) passed(?:, (\d+) skipped)?(?:, (\d+) warnings?)? in (\d+(?:\.\d+)?)s(?: \([\d:]+\))?",
            summary_line,
        )
        if counts is None:
            raise ValueError(f"Expected a successful full S8 pytest -q transcript, got {summary_line!r}")
        passed, skipped, warnings, seconds = counts.groups()
        verification = {
            "command": "VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
            f"PYTHONPATH={ROOT}/src .venv/bin/python -m pytest -q",
            "passed": int(passed),
            "skipped": int(skipped or 0),
            "warnings": int(warnings or 0),
            "failed": 0,
            "elapsed_seconds": float(seconds),
            "summary_line": summary_line,
            "transcript_sha256": sha256(transcript).hexdigest(),
            "measurement": "Full-suite run before sealing the archive. Replays preserve the observed wall time.",
        }
    return snapshot, source_hash, verification


def pressure_series(snapshot):
    series = snapshot["pressure_series"]
    ambient = next(r for r in series if r["pressure_gpa"] == 0 and r["magnetic_seed"] == "afm")
    policy = PressurePhasePolicy(ambient["final_volume_ang3"], b0_gpa=150.0)
    a0 = np.linalg.norm(ambient["final_cell_ang"][0]) / np.sqrt(2)
    c0 = np.linalg.norm(ambient["final_cell_ang"][2])
    afm, excluded, eligible = [], [], {}
    for run in series:
        p = run["pressure_gpa"]
        if not run["scf_converged"]:
            excluded.append(dict(tag=run["tag"], reason="SCF iteration limit (100)", pressure_gpa=p))
            continue
        a, _, c = np.linalg.norm(run["final_cell_ang"], axis=1) / [np.sqrt(2), np.sqrt(2), 1]
        v = run["final_volume_ang3"]
        da, dc = a / a0 - 1, c / c0 - 1
        admissible, reason, warnings = policy.audit_pressure_regime(p, v, c0 / a0, c / a)
        bm = policy.volume_guess_ang3(p)
        afm.append(
            dict(
                tag=run["tag"],
                pressure_gpa=p,
                scf_converged=run["scf_converged"],
                bfgs_converged=run["bfgs_converged"],
                status="relaxed" if run["bfgs_converged"] else "last_ionic_step",
                total_energy_ry=run["total_energy_ry"],
                final_enthalpy_ry=run["final_enthalpy_ry"],
                volume_ang3=v,
                a_ang=a,
                c_ang=c,
                c_over_a=c / a,
                absolute_magnetization_ub=run["absolute_magnetization_bohr"],
                volume_change_pct=100 * (v / policy.v0_ang3 - 1),
                a_change_pct=100 * da,
                c_change_pct=100 * dc,
                c_over_a_change_pct=100 * ((c / a) / (c0 / a0) - 1),
                c_to_a_compression_ratio=dc / da if p else None,
                bm_volume_ang3=bm,
                bm_minus_qe_volume_ang3=bm - v,
                bm_c_over_a=c0 / a0,
                bm_pressure_audit=dict(admissible=admissible, reason=reason, warnings=warnings),
            )
        )
        if not run["bfgs_converged"]:
            excluded.append(dict(tag=run["tag"], reason="BFGS step cap", pressure_gpa=p))
            continue
        eligible[p] = [
            dict(
                magnetic_order="AFM",
                polymorph="P4/mmm",
                n_formula_units=2,
                total_energy_ry=run["total_energy_ry"],
                volume_ang3=v,
                pressure_policy=policy,
                e0_ry=ambient["total_energy_ry"],
                converged=run["scf_converged"],
                ionic_converged=run["bfgs_converged"],
            )
        ]
    comparison = evaluate_pressure_enthalpy_and_magnetic_order(eligible)
    return {
        "fixed_b0_policy": asdict(policy),
        "afm_cells": afm,
        "enthalpy_comparison": comparison,
        "excluded_from_enthalpy": excluded,
        "magnetic_ground_state": "undetermined",
        "magnetic_order_note": "Each eligible pressure has only one converged seed. FM–AFM splitting is unavailable.",
        "teardown": {
            "affected_tags": [r["tag"] for r in series if r["returncode"] == 139],
            "note": "OpenMPI teardown segfault (returncode 139) after Begin final coordinates and Final enthalpy. "
            "The SCF and BFGS convergence records and final output hashes are retained.",
        },
    }


def oxygen_vacancies(snapshot):
    series = snapshot["defect_series"]
    rich = 0.5 * series["o2_triplet_relax"]["total_energy_ry"] * RY_TO_EV
    bounds = ChemicalPotentialBounds(
        {"O": (rich - 1.0, rich)},
        "Rich = half the computed triplet O2 energy. Poor = rich minus 1 eV/O, an illustrative reservoir offset. "
        "A competing-phase oxygen-poor bound is unavailable.",
    )
    primitive = presets.srcuo2()
    rows = {}
    for key, sc in series.items():
        if "supercell" not in sc:
            continue
        bulk = sc["bulk_scf"]
        relaxed = sc["vo0_relaxed"]
        unrelaxed = sc["vo0_unrelaxed_scf"]
        if not (
            all(row["scf_converged"] for row in (bulk, relaxed, unrelaxed)) and relaxed["bfgs_converged"]
        ):
            raise ValueError(f"Incomplete defect energies for {key}")
        args = (bulk["total_energy_ry"], {"O": 1}, bounds)
        before = evaluate_defect_formation_energy(unrelaxed["total_energy_ry"], *args)
        after = evaluate_defect_formation_energy(relaxed["total_energy_ry"], *args)
        lengths = np.linalg.norm(primitive.lattice, axis=1) * sc["supercell"]
        rows["x".join(map(str, sc["supercell"]))] = dict(
            n_atoms_bulk=sc["n_atoms_bulk"],
            n_atoms_defect=sc["n_atoms_defect"],
            kgrid=sc["kgrid"],
            periodic_lengths_ang=lengths.tolist(),
            min_image_ang=min(lengths),
            min_in_plane_image_ang=min(lengths[:2]),
            unrelaxed_rich_ev=before["formation_energy_rich_ev"],
            unrelaxed_poor_ev=before["formation_energy_poor_ev"],
            relaxed_rich_ev=after["formation_energy_rich_ev"],
            relaxed_poor_ev=after["formation_energy_poor_ev"],
            relaxation_energy_ev=after["formation_energy_rich_ev"] - before["formation_energy_rich_ev"],
            bulk_abs_mag_ub=bulk["absolute_magnetization_bohr"],
            unrelaxed_abs_mag_ub=unrelaxed["absolute_magnetization_bohr"],
            relaxed_abs_mag_ub=relaxed["absolute_magnetization_bohr"],
            magnetic_quench=bulk["absolute_magnetization_bohr"] > 0
            and relaxed["absolute_magnetization_bohr"] == 0,
        )
    small, large = rows["2x1x1"], rows["2x2x1"]
    ref = series["sc_2x2x1"]
    fit = evaluate_defect_formation_energy(
        ref["vo0_relaxed"]["total_energy_ry"],
        ref["bulk_scf"]["total_energy_ry"],
        {"O": 1},
        bounds,
        image_distances_ang=[r["min_in_plane_image_ang"] for r in (small, large)],
        finite_size_energies_ev=[r["relaxed_rich_ev"] for r in (small, large)],
    )
    return {
        "charge": 0,
        "removed_atoms": {"O": 1},
        "ry_to_ev": RY_TO_EV,
        "chemical_potentials": asdict(bounds),
        "cells": rows,
        "relaxed_size_shift_ev": large["relaxed_rich_ev"] - small["relaxed_rich_ev"],
        "unrelaxed_size_shift_ev": large["unrelaxed_rich_ev"] - small["unrelaxed_rich_ev"],
        "in_plane_1_over_L": {
            k: fit[k] for k in ("slope_ev_ang", "extrapolated_formation_energy_ev", "finite_size_error_ev")
        },
        "fit_scope": "Two-point O-rich sensitivity to inverse shortest basal repeat at fixed c. "
        "The two cells also have different magnetic solutions.",
        "three_dimensional_dilute_limit_ev": None,
        "next_supercells": ["2x2x2", "3x3x2"],
        "finite_size_warning": "The broken two-Cu chain quenches in 2x1x1. The larger basal cell retains "
        "a finite cell-integrated moment. Both repeat along z at 3.435 Å, leaving the 3D 1/L fit unresolved.",
    }


def phase_trial(records, designer):
    la = next(r for r in records if r.group_label("composition") == "La3Ni2O7")
    policy = replace(la.pressure_policy, known_transition_pressures_gpa=(14.0,))
    return designer.design_at(la, pressure_gpa=20, pressure_policy=policy)


def ensemble_statistics(records, transition):
    systems = {}
    for r in records:
        name = r.material.metadata["reference_name"]
        systems.setdefault("SLCO" if name.startswith("SLCO_") else name, []).append(r)
    stats = {}
    for name, group in systems.items():
        channels = {}
        for target in (MAGNON, "J1_eff_mev", "dd_peak_ev", "ct_gap_ev", "magnon_chiral_splitting_mev"):
            values = [r.observables[target] for r in group if target in r.observables]
            if values:
                channels[target] = dict(
                    n=len(values),
                    mean=np.mean(values),
                    std_population=np.std(values),
                    min=min(values),
                    max=max(values),
                )
        reference = group[0]
        disorder = build_nonideal_crystal_ensemble(reference.material, seed=SEED)
        displacements = np.array([m.material.metadata["displacements_ang"] for m in disorder])
        stats[name] = dict(
            members=len(group),
            compositions=sorted({r.group_label("composition") for r in group}),
            native_observables=channels,
            stability_levels=dict(Counter(r.stability.evidence_level for r in group)),
            nonideal_control=dict(
                reference_id=reference.member.member_id,
                realizations=len(disorder),
                rms_vector_displacement_ang=np.sqrt(np.mean(np.sum(displacements**2, axis=-1))),
            ),
        )
    defects = build_defect_supercell_ensemble(
        presets.srcuo2(),
        [(2, 2, 1)],
        vacancy_counts=(2,),
        spin_states=(0,),
        max_configs_per_cell=32,
        seed=SEED,
    )
    admissible, reason = transition.pressure_audit()
    return {
        "pressure_grid_gpa": sorted({r.member.pressure_gpa for r in records}),
        "biaxial_strains": sorted({r.material.metadata["inplane_strain"] for r in records}),
        "by_material": stats,
        "nonideal_settings": "Four Philox realizations per listed reference, Cartesian sigma 0.03 Å, shear amplitude 0.01.",
        "divacancy_control": {
            "scope": "2x2x1 SrCuO2, neutral 2S=0. Boltzmann weights at 300 K use the geometric energy proxy.",
            "orbits": [
                dict(
                    sites=m.material.metadata["defect_site_indices"],
                    multiplicity=m.material.metadata["orbit_multiplicity"],
                    probability=m.material.metadata["boltzmann_probability"],
                    proxy_energy_ev=m.material.metadata["configuration_energy_ev"],
                )
                for m in defects
            ],
            "possible_configurations": defects[0].material.metadata["possible_configurations"],
            "configurational_std_ev": defects[0].spec.configurational_sampling_error_ev,
        },
        "reference_members": [
            dict(
                id=r.member.member_id,
                material=r.material.metadata["reference_name"],
                composition=r.group_label("composition"),
                pressure_gpa=r.member.pressure_gpa,
                biaxial_strain=r.material.metadata["inplane_strain"],
                native_observables=r.observables,
                feature_vector=r.feature_vector,
                stability_level=r.stability.evidence_level,
                epistemic_status=r.epistemic_status,
                provenance=r.provenance.to_dict(),
                source_sha256=r.material.metadata["archive_sha256"],
            )
            for r in records
        ],
        "feature_names": records[0].feature_names,
        "la3ni2o7_phase_guard": dict(
            trial_id=transition.member.member_id,
            pressure_gpa=transition.member.pressure_gpa,
            policy=asdict(transition.pressure_policy),
            admissible=admissible,
            reason=reason,
            requires_vc_relax=transition.material.metadata["requires_vc_relax"],
            scope="14 GPa is a declared structural guard informed by the reported Amam/Fmmm transition. "
            "The I4/mmm trial supplies a model geometry. S8 did not determine the phase boundary.",
            reference="https://doi.org/10.1093/nsr/nwaf220",
        ),
        "s2_phonons": {k: asdict(v) for k, v in assess_archived_s2_phonons(S2).items()},
    }


def expect_rejection(error, operation):
    try:
        operation()
    except error as exc:
        return {"passed": True, "exception": type(exc).__name__, "reason": str(exc)}
    raise AssertionError(f"{error.__name__} guard admitted the negative control")


def grouped_validation(records):
    by_axis = {}
    for axis, held in (
        ("material_family", "altermagnet"),
        ("pressure_regime", "high_pressure"),
        ("composition", "SrLa3Cu4O8"),
        ("structure_type", "I4/mmm"),
    ):
        groups = {r.group_label(axis) for r in records}
        split = GroupedSplitSpec(axis, tuple(sorted(groups - {held})), (held,))
        result = asdict(evaluate_grouped_holdout(records, split))
        post_errors = {target: [] for target in result["metrics"]}
        for pred, fb in zip(result["predictions"], result["fallback_records"], strict=True):
            if pred["candidate_id"] != fb["candidate_id"]:
                raise ValueError("Mismatched OOD and prediction rows")
            for name, channel in pred["observables"].items():
                value = channel["mean"]
                if fb["triggered"]:
                    value = (
                        channel.get("high_fidelity_value") if fb["high_fidelity_value"] is not None else None
                    )
                error = None if value is None else abs(value - channel["reference"])
                channel["post_fallback_abs_error_vs_reference"] = error
                if error is not None:
                    post_errors[name].append(error)
        result["post_fallback_metrics"] = {
            name: {"n": len(values), "mae": np.mean(values) if values else None}
            for name, values in post_errors.items()
        }
        result["ood_count"] = sum(fb["triggered"] for fb in result["fallback_records"])
        by_axis[axis] = result

    family = GroupedSplitSpec(**by_axis["material_family"]["split"])
    held = next(r for r in records if r.group_label("material_family") in family.holdout_groups)
    contaminated = replace(held, provenance=replace(held.provenance, used_target_observables=(MAGNON,)))
    return {
        "splits": by_axis,
        "ood_threshold": 2.5,
        "magnon_error_tolerance_mev": 15.0,
        "reference": "Frozen native-model outputs on held-out geometries. GP MAE and 95% coverage use the pre-fallback prediction.",
        "post_fallback_reference": "Routed result against the same frozen native label. The fallback record's "
        "abs_fallback_error measures the change from the GP to the native value.",
        "anti_leakage_checks": {
            "overlapping_groups": expect_rejection(
                SplitLeakageError, lambda: replace(family, train_groups=family.holdout_groups)
            ),
            "duplicate_geometry": expect_rejection(
                SplitLeakageError,
                lambda: evaluate_grouped_holdout(
                    [*records, replace(held, member=replace(held.member, member_id="renamed_held_cell"))],
                    family,
                ),
            ),
            "target_used_in_holdout": expect_rejection(
                ProvenanceViolationError,
                lambda: evaluate_grouped_holdout([contaminated if r is held else r for r in records], family),
            ),
        },
    }


def discovery_manifest(pool, transition, bundle, split, directory):
    # Stage native jobs for the surviving designs and a QE input-preparation task for the phase crossing.
    survivors = {row["candidate_id"] for row in (*bundle.top_candidates, *bundle.alternative_candidates)}
    members = [r for r in pool if r.member.member_id in survivors] + [transition]
    resources = SlurmConfig(
        job_name="mattercu_s8", ntasks_per_node=1, cpus_per_task=1, mem_gb=4, array_concurrency=4, modules=()
    )
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        pseudos = {
            s.species: stage / "upf_names_only" / f"{s.species}.UPF" for s in transition.material.sites
        }
        m = build_discovery_job_manifest(
            members,
            stage,
            seed=SEED,
            slurm=resources,
            grouped_split=split,
            recommendations=bundle,
            portable_source_hash=True,
            pseudopotentials=pseudos,
        )
        script = stage / "discovery_array.slurm"
        manifest_path = stage / "discovery_manifest.json"
        store = TaskStore(stage / "tasks", schema=m.input_manifest["schema"], code_hash=m.code_tree_hash)
        verified = {}
        tasks = m.input_manifest["tasks"]
        for candidate in bundle.top_candidates:
            uid = candidate["candidate_id"]
            index, task = next((i, t) for i, t in enumerate(tasks) if t["member"]["member_id"] == uid)
            env = dict(
                os.environ,
                SLURM_SUBMIT_DIR=str(stage),
                SLURM_ARRAY_TASK_ID=str(index),
                PYTHONPATH=str(ROOT / "src"),
                PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            )
            subprocess.run(["bash", str(script)], cwd=stage, env=env, check=True)
            native = store.recover(task)
            expected = candidate["native_observables"]
            values = {name: float(native[name]) for name in expected}
            errors = {name: abs(value - expected[name]) for name, value in values.items()}
            if any(error > 1e-9 for error in errors.values()):
                raise ValueError(f"Array worker did not reproduce the native recommendation for {uid}")
            verified[uid] = dict(
                task_key=store.key(task),
                array_index=index,
                native_observables=values,
                abs_difference_from_pareto_recomputation=errors,
            )
        if directory is not None:
            shutil.copytree(stage, directory, dirs_exist_ok=True, ignore=shutil.ignore_patterns("tasks"))
        return {
            **json.loads(manifest_path.read_bytes()),
            "manifest_file_sha256": file_hash(manifest_path),
            "slurm_array_script": script.read_text(),
            "slurm_array_script_sha256": file_hash(script),
            "verified_array_tasks": verified,
            "execution": "Top native_forward tasks ran locally through the generated Slurm array script. "
            "The phase-crossing task stages input templates with UPF filenames. No new QE job was submitted.",
        }


def inverse_design(records, transition, designer, split, directory):
    initial = [
        r
        for r in records
        if r.member.pressure_gpa in (0, 12)
        and r.material.metadata["inplane_strain"] == 0
        and r.member.material_family != "altermagnet"
        and not r.material.metadata["native_model"].get("metastable_reference")
    ]
    sr = next(r for r in initial if r.group_label("composition") == "SrCuO2")
    pool = [r for r in records if r.member.pressure_gpa == 4] + [
        designer.design_at(sr, pressure_gpa=65),
        designer.design_at(sr, strain=-0.004, ligand_scale=1.05),
        designer.design_at(sr, strain=-0.004, ligand_scale=0.0),
        transition,
    ]
    loop = ActiveDiscoveryLoop(designer, evaluator_fn=evaluate_native_observables)
    bundle = loop.run(initial, pool)
    return dict(
        **asdict(bundle),
        initial_ids=[r.member.member_id for r in initial],
        pool_ids=[r.member.member_id for r in pool],
        settings=dict(
            excitation_windows_ev=designer.excitation_windows,
            max_surrogate_error_mev=designer.max_surrogate_error_mev,
            ood_threshold=designer.ood_threshold,
            condition_number_limit=designer.cond_threshold,
            iterations=loop.iterations,
            ucb_kappa=loop.kappa,
            objectives=designer.objectives,
        ),
        manifest=discovery_manifest(pool, transition, bundle, split, directory),
    )


def run_benchmark(qe_summary=None, pytest_log=None, manifest_dir=None):
    snapshot, source_hash, verification = read_inputs(qe_summary, pytest_log)
    records = build_reference_material_batch(S2)
    designer = ConstrainedInverseDesigner(
        excitation_windows={"dd_peak_ev": (1.4, 2.3)}, max_surrogate_error_mev=100
    )
    transition = phase_trial(records, designer)
    validation = grouped_validation(records)
    split = GroupedSplitSpec(**validation["splits"]["material_family"]["split"])
    design = inverse_design(records, transition, designer, split, manifest_dir)
    archives = {RESULTS / name for r in records for name in r.material.metadata["archive_sha256"]}
    structures = [
        ROOT / "data/structures" / name
        for name in ("SrCuO2.cif", "SLCO.cif", "La3Ni2O7_I4mmm_prim.cif", "NdNiO2.cif", "alpha_Fe2O3.cif")
    ]
    return {
        "metadata": {
            "schema_version": "mattercu.s8.materials_discovery.v1",
            "issue": 17,
            "seed": SEED,
            "blas_threads": 1,
            "code_hash": design["manifest"]["code_tree_hash"],
            "harness_hash": file_hash(Path(__file__)),
            "code_hash_scheme": design["manifest"]["input_manifest"]["code_hash_scheme"],
            "input_sha256": {
                p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(archives.union(structures))
            },
            "library_versions": {
                "python": platform.python_version(),
                **{p: version(p) for p in ("numpy", "scipy")},
            },
            "scope_guardrails": dict(
                experimental_discovery_claim="none (theoretical candidates only)",
                tc_prediction_claim="none",
                full_convex_hull_stability="not_evaluated",
            ),
        },
        LIVE: {
            "qe_summary": snapshot,
            "qe_summary_file_sha256": source_hash,
            "qe_summary_content_hash": canonical_hash(snapshot),
            "run": dict(
                cluster="phy-gpus",
                node="a6",
                slurm_job_id=493677,
                elapsed="01:06:32",
                cpu_mpi_ranks=32,
                executable="pw.x",
                qe_version="7.6",
                functional="PBE+U",
                pressure_cell="sqrt(2) x sqrt(2) x 1",
                pressure_atoms=8,
                pressure_kgrid=[4, 4, 6],
                fm_scf_step_limit=100,
                provenance="Job metadata and teardown diagnosis from the live campaign record. "
                "Per-output SHA-256 digests are the values recorded by its parser.",
            ),
            "pressure": pressure_series(snapshot),
            "oxygen_vacancies": oxygen_vacancies(snapshot),
        },
        "ensembles_and_stability": ensemble_statistics(records, transition),
        "cross_material_grouped_validation": validation,
        "constrained_inverse_design_and_manifest": design,
        "local_verification": verification,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--qe-summary", type=Path, help="Import the parsed job 493677 JSON (default: embedded snapshot)."
    )
    parser.add_argument(
        "--pytest-log", type=Path, help="Import a measured full-suite transcript (default: archived run)."
    )
    parser.add_argument(
        "--manifest-dir", type=Path, help="Also write the runnable manifest, Slurm script and QE templates."
    )
    args = parser.parse_args()
    result = run_benchmark(args.qe_summary, args.pytest_log, args.manifest_dir)
    payload = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / args.output.name
        path.write_text(payload, encoding="utf-8")
        path.replace(args.output)
    print(f"{sha256(payload.encode()).hexdigest()}  {args.output}")


if __name__ == "__main__":
    main()
