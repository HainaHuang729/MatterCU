"""Reproduce the SC0 condition protocol, FP0 comparators and FP1 fingerprint atlas."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

# The main process and all Slurm workers must import their numerical libraries under these limits.
os.environ.update(
    VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from mattercu import sc
from mattercu.contracts.hashing import canonical_hash, file_hash
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.records import SplitLeakageError
from mattercu.electronic.workflow import SlurmConfig
from mattercu.sc._inputs import NI2O11
from mattercu.sc._spectra import cluster_parameters

SEED = 1901
ARCHIVE = ROOT / "benchmarks/results/sc0_sc1_fingerprint_atlas_summary.json"
ATLAS = "fp1_catalog_and_pilot_atlas"
SR = "srcuo2_parent_0gpa"
ND = "ndnio2_parent_0gpa"
FE = "alpha_fe2o3_control_0gpa"
# Freeze the modules that implement this milestone. New SC stages have their own inventories.
SC_SOURCES = (
    "__init__",
    "_geometry",
    "_inputs",
    "_spectra",
    "audit",
    "benchmarks",
    "catalog",
    "dataset",
    "factory",
)
OBSERVABLES = (
    "struct_a_plane_ang",
    "struct_d_tm_o_ab_ang",
    "struct_d_apical_o_ang",
    "struct_tm_coord_num",
    "struct_d_interlayer_ang",
    "elec_t1_ev",
    "elec_t2_ev",
    "elec_t_perp_ev",
    "elec_delta_eg_ev",
    "elec_u_lr_hp_ev",
    "elec_d_bandwidth_ev",
    "mag_j1_mev",
    "mag_j2_mev",
    "mag_j_perp_mev",
    "lat_gamma_min_optical_cm1",
    "mag_zb_magnon_mev",
    "mag_bandwidth_mev",
    "rixs_dd_peak_ev",
    "rixs_dd_weight_frac",
    "rixs_ct_onset_ev",
    "rixs_ct_weight_frac",
    "spec_xas_l3_centroid_ev",
    "spec_xas_satellite_frac",
)


def read_verification(path):
    transcript = path.read_bytes()
    summary = transcript.decode().strip().splitlines()[-1]
    counts = re.fullmatch(
        r"(\d+) passed(?:, (\d+) skipped)?(?:, (\d+) warnings?)? in (\d+(?:\.\d+)?)s(?: \([\d:]+\))?", summary
    )
    if counts is None:
        raise ValueError(f"Expected a passing full pytest -q transcript, got {summary!r}")
    passed, skipped, warnings, seconds = counts.groups()
    return dict(
        command="VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        f"PYTHONPATH={ROOT}/src .venv/bin/python -m pytest -q",
        passed=int(passed),
        skipped=int(skipped or 0),
        warnings=int(warnings or 0),
        failed=0,
        elapsed_seconds=float(seconds),
        summary_line=summary,
        transcript_sha256=sha256(transcript).hexdigest(),
        measurement="Full-suite run before sealing the checksum. Replay preserves this measured transcript summary.",
    )


def metadata(manifests):
    sources = ["src/mattercu/contracts/sc.py", *(f"src/mattercu/sc/{name}.py" for name in SC_SOURCES)]
    inputs = {m.local_path for m in manifests if m.access_mode.startswith("bundled_")}
    # The Ni2O11 gate reads this additional archive. SrCuO2 spectral provenance also cites the S4 report.
    inputs.update((NI2O11, "benchmarks/results/s4_microscopic_rixs_benchmark.json"))
    return dict(
        schema_version="mattercu.sc.atlas_fp0_fp1.v1",
        issues=[18, 19],
        seed=SEED,
        blas_threads=1,
        harness_hash=file_hash(Path(__file__)),
        sc_source_sha256={p: file_hash(ROOT / p) for p in sources},
        input_sha256={p: file_hash(ROOT / p) for p in sorted(inputs)},
        library_versions=dict(
            python=platform.python_version(), numpy=version("numpy"), scipy=version("scipy")
        ),
        scope_guardrails=dict(
            universal_tc_formula_claim="none",
            macroscopic_tc_prediction_claim="none",
            experimental_discovery_claim="none",
            epc_and_pairing_status="planned_deferred_to_SC3",
            pilot_scale_honesty="FP0+FP1 pilot only; does not claim superior coverage over mature external databases",
        ),
    )


def rejection(error, operation):
    try:
        operation()
    except error as exc:
        return dict(rejected=True, exception=type(exc).__name__, reason=str(exc))
    raise ValueError(f"Negative control accepted (expected {error.__name__})")


def sc0_dataset(rows, registry, manifests):
    report = sc.verify_source_manifests(manifests, ROOT)
    if not report["all_verified"]:
        raise ValueError(f"SC0 input verification failed: {report['errors']}")
    protocol = sc.build_frozen_split_protocol(rows.values())
    sc.validate_split_protocol(rows.values(), protocol)
    discovery, holdout, virtual = (
        protocol.discovery_condition_ids,
        protocol.holdout_condition_ids,
        protocol.excluded_virtual_condition_ids,
    )

    def counts(ids):
        return dict(
            conditions=len(ids),
            by_parent_compound=Counter(rows[i].parent_compound for i in ids),
            by_tc_status=Counter(rows[i].tc.tc_status for i in ids),
            by_material_family=Counter(rows[i].material_family for i in ids),
        )

    def validate_move(**changes):
        # Re-seal the modified split so this exercises the assignments themselves.
        sc.validate_split_protocol(rows.values(), replace(protocol, protocol_sha256="", **changes))

    predictor = registry["pair_chi_dwave_300k"]
    controls = dict(
        parent_overlap=rejection(
            SplitLeakageError,
            lambda: validate_move(
                discovery_condition_ids=tuple(i for i in discovery if i != ND),
                holdout_condition_ids=(*holdout, ND),
            ),
        ),
        virtual_scan_in_experimental_holdout=rejection(
            SplitLeakageError,
            lambda: validate_move(
                holdout_condition_ids=(*holdout, *virtual), excluded_virtual_condition_ids=()
            ),
        ),
        virtual_scan_with_measured_tc=rejection(
            ValueError, lambda: replace(rows[virtual[0]], tc=rows["lsco_opt_x015_0gpa"].tc)
        ),
        censored_tc_as_zero=rejection(
            ValueError,
            lambda: sc.TcMeasurement(
                "no_sc_observed",
                tc_value_k=0.0,
                tc_definition="upper_bound_censored",
                measurement_floor_k=2.0,
            ),
        ),
        t_over_tc=rejection(ProvenanceViolationError, lambda: replace(predictor, normalization="T/Tc")),
        tc_normalized=rejection(
            ProvenanceViolationError, lambda: replace(predictor, required_inputs=("tc_normalized",))
        ),
    )
    controls["parent_overlap"]["moved_to_holdout"] = ND
    controls["virtual_scan_in_experimental_holdout"]["moved_to_holdout"] = virtual
    controls["t_over_tc"]["normalization"] = "T/Tc"
    controls["tc_normalized"]["required_inputs"] = ["tc_normalized"]
    return dict(
        source_manifest_verification=dict(total_manifests=len(manifests), **report),
        condition_counts=dict(
            **counts(rows),
            experimental_conditions=len(discovery) + len(holdout),
            independent_experimental_parents=len({rows[i].parent_compound for i in (*discovery, *holdout)}),
            excluded_virtual_controls=len(virtual),
        ),
        pilot_conditions=[row.to_dict() for row in rows.values()],
        frozen_split_protocol=protocol.to_dict(),
        split_counts=dict(
            discovery=counts(discovery), holdout=counts(holdout), excluded_virtual=counts(virtual)
        ),
        negative_controls=controls,
    )


def sr_kowalski_proxy(row, features, factory):
    """Resolve the planar ligand projection used in the local CuO4 comparison."""
    from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel

    params, source = cluster_parameters(row, factory.inputs)
    cluster = NiOClusterRIXSModel(**params)
    # Five d orbitals followed by their five symmetry-adapted ligands, with adjacent spins.
    # The fourth ligand (x²−y²) has equal squared amplitudes on the four planar p-sigma orbitals.
    b1g_spin_start = 2 * (5 + 3)
    occupations = [((mask >> b1g_spin_start) & 0b11).bit_count() for mask in cluster._init_basis]
    ground = cluster.evals_init_ev < 1e-8
    ligand_holes = float(occupations @ np.mean(abs(cluster.evecs_init[:, ground]) ** 2, axis=1))
    onset = features["rixs_ct_onset_ev"].value
    return dict(
        status="local_cluster_proxy",
        metrics=sc.evaluate_kowalski_baseline(onset, ligand_holes / 4),
        b1g_ligand_holes=ligand_holes,
        planar_p_sigma_orbitals=4,
        provenance=source,
        mapping="Neutral RIXS CT-window onset and the ground-manifold B1g ligand-hole contribution per "
        "planar p-sigma orbital in one CuO4 plaquette. The bulk three-band charge gap and total oxygen "
        "occupation are unresolved.",
    )


def fp0_baselines(rows, features, factory):
    evaluated = {}
    for uid, records in features.items():
        t1, t2, u, apical = (
            records[k].value for k in ("elec_t1_ev", "elec_t2_ev", "elec_u_lr_hp_ev", "struct_d_apical_o_ang")
        )
        evaluated[uid] = dict(
            pavarini_prl_2001=sc.evaluate_pavarini_baseline(t1, t2, apical)
            if t1 is not None and t2 is not None
            else None,
            imada_prx_2023=sc.evaluate_imada_baseline(u, t1) if u is not None and t1 is not None else None,
            kowalski_pnas_2021=sr_kowalski_proxy(rows[uid], records, factory) if uid == SR else None,
        )
    return dict(
        external_database_audit_matrix=[entry.to_dict() for entry in sc.external_database_audit_matrix()],
        literature_baseline_catalog=sc.literature_baseline_catalog(),
        evaluated_baselines=evaluated,
        evaluation_scope=dict(
            pavarini_prl_2001="Use both resolved in-plane hoppings. Nickelate values are hopping-range analogues "
            "outside the published hole-doped cuprate cohort.",
            imada_prx_2023="Reference-cell hp.x d-shell U divided by the magnitude of the active Wannier hopping. "
            "These are projector-dependent proxies for the screened one-band interaction ratio.",
            kowalski_pnas_2021="Only the ambient SrCuO2 parent is evaluated with the 11-WF planar Cu–O mapping. "
            "Other conditions lack a matched planar-orbital projection in this comparison.",
            missing_inputs="Null metrics have no matched pilot inputs or mapping. The pilot supplies no Tc fit.",
        ),
    )


def require_raw_digest(path, expected):
    digest = file_hash(path)
    if digest != expected:
        raise ValueError("Raw spectrum NPZ SHA-256 mismatch")
    return digest


def atlas(batch, registry, features, raw_dir, recorded):
    raw, conditions, absent = {}, {}, {}
    for uid, records in features.items():
        hashes = {name: rec.record_sha256 for name, rec in sorted(records.items())}
        conditions[uid] = dict(
            condition_sha256=canonical_hash(hashes),
            feature_hashes=hashes,
            key_observables={k: records[k].value for k in OBSERVABLES},
        )
        reasons = {}
        for name, rec in sorted(records.items()):
            if rec.value is None:
                reasons.setdefault(rec.applicability_status, {}).setdefault(rec.missing_reason, []).append(
                    name
                )
        absent[uid] = reasons
        filename = batch.resource_accounting["raw_artifacts"].get(uid)
        digests = {r.raw_artifact_sha256 for r in records.values() if r.raw_artifact_sha256}
        if filename:
            digest = file_hash(raw_dir / filename)
            if digests != {digest} or not filename.endswith(f"-{digest}.npz"):
                raise ValueError(f"Spectral feature provenance differs from the raw bytes for {uid}")
            raw[uid] = digest
        elif digests:
            raise ValueError(f"Missing raw artifact for {uid}")

    # The factory seals even the measured seconds into batch_sha256. Rebind only that field and
    # recompute the contract hash across *all* live records, resource counts, diagnostics and NPZ names.
    # Exact SHA-256 parity holds across identical BLAS/NumPy stacks; cross-platform OpenBLAS/SciPy stacks
    # with ~1e-16 eigensolver ULP differences validate structural identity and <= 1e-10 observable parity.
    times = batch.resource_accounting["wall_seconds_by_tier"]
    if recorded is not None:
        exact_hashes = all(
            recorded["conditions"][uid][key] == condition[key]
            for uid, condition in conditions.items()
            for key in ("condition_sha256", "feature_hashes")
        )
        if not exact_hashes:
            if (
                batch.coverage_summary != recorded["coverage_summary"]
                or batch.resource_accounting["origins_by_cost_level"] != recorded["origins_by_cost_level"]
                or dict(batch.missing_diagnostics)
                != {k: v for k, v in recorded["missing_diagnostics"].items() if k != "by_condition"}
            ):
                raise ValueError("Cross-platform replay structure or missingness diverged from archive")
            for uid, condition in conditions.items():
                prior_obs = recorded["conditions"][uid]["key_observables"]
                for name, value in condition["key_observables"].items():
                    ref = prior_obs[name]
                    if (value is None) != (ref is None) or (
                        value is not None and not math.isclose(value, ref, rel_tol=1e-10, abs_tol=1e-10)
                    ):
                        raise ValueError(f"Cross-platform replay numerical mismatch for {uid}.{name}")
        times = recorded["recorded_pilot_wall_seconds"]
        batch = replace(
            batch,
            resource_accounting=dict(batch.resource_accounting, wall_seconds_by_tier=times),
            batch_sha256="",
        )
        if exact_hashes and batch.batch_sha256 != recorded["recorded_batch_sha256"]:
            raise ValueError("Pilot batch differs after restoring recorded tier timings")

    specs = registry.values()
    return dict(
        design_capacity_blueprint=sc.DESIGN_CAPACITY_BLUEPRINT,
        catalog_summary=dict(
            catalog_version=registry.CATALOG_VERSION,
            total_descriptors=len(registry),
            by_category=Counter(s.category for s in specs),
            by_cost_level=Counter(s.cost_level for s in specs),
            by_status=Counter(s.status for s in specs),
            planned_descriptors={s.feature_id: s.to_dict() for s in specs if s.status == "planned"},
        ),
        coverage_summary=batch.coverage_summary,
        origins_by_cost_level=batch.resource_accounting["origins_by_cost_level"],
        missing_diagnostics=dict(batch.missing_diagnostics, by_condition=absent),
        raw_artifact_sha256=raw,
        conditions=conditions,
        recorded_pilot_wall_seconds=times,
        recorded_batch_sha256=batch.batch_sha256,
    )


def run_array_task(directory, index):
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        PYTHONPATH=str(ROOT / "src"),
        SLURM_ARRAY_TASK_ID=str(index),
        SLURM_SUBMIT_DIR=str(directory),
    )
    output = subprocess.check_output(["bash", str(directory / "submit_sc1.sbatch")], cwd=directory, env=env)
    return json.loads(output)


def manifest_identity(manifest, recorded):
    fields = dict(manifest)
    if fields.pop("input_hash") != canonical_hash(fields):
        raise ValueError("Slurm manifest failed its canonical input hash")
    # The worker authenticates the current package and each task. To reproduce the historical
    # manifest, restore only its code identity and the task keys derived from that identity.
    code = fields["code_tree_hash"]
    keys = [t["input_hash"] for t in fields["tasks"]]
    if recorded is not None:
        if (
            recorded["recorded_code_tree_hash"] == code
            and recorded["manifest_input_hash"] != manifest["input_hash"]
        ):
            raise ValueError("Same-code Slurm manifest failed replay")
        code, keys = recorded["recorded_code_tree_hash"], recorded["recorded_task_input_hashes"]
        fields["code_tree_hash"] = code
        fields["tasks"] = [dict(t, input_hash=k) for t, k in zip(fields["tasks"], keys, strict=True)]
        if canonical_hash(fields) != recorded["manifest_input_hash"]:
            raise ValueError("Slurm manifest differs from the archived scientific inputs")
    return dict(
        manifest_input_hash=canonical_hash(fields),
        recorded_code_tree_hash=code,
        recorded_task_input_hashes=keys,
    )


def slurm_replay(rows, pilot, directory, recorded):
    sample = (SR, ND, FE)
    config = SlurmConfig(
        job_name="mattercu_sc1", ntasks_per_node=1, cpus_per_task=1, modules=(), array_concurrency=1
    )
    manifest = sc.build_fingerprint_slurm_manifest([rows[i] for i in sample], directory, slurm_config=config)
    if manifest != json.loads((directory / "sc1_manifest.json").read_bytes()):
        raise ValueError("Generated and on-disk manifests differ")
    script = directory / "submit_sc1.sbatch"
    (directive,) = (line for line in script.read_text().splitlines() if line.startswith("#SBATCH --array="))
    verified = {}
    rng = np.random.default_rng(SEED)
    for index, uid in enumerate(sample):
        worker = run_array_task(directory, index)
        expected = pilot["conditions"][uid]
        records = [sc.FeatureRecord(**r) for r in worker["records"]]
        if (
            worker["condition_id"] != uid
            or worker["input_hash"] != manifest["tasks"][index]["input_hash"]
            or worker["code_tree_hash"] != manifest["code_tree_hash"]
            or worker["condition_sha256"] != expected["condition_sha256"]
            or worker["feature_hashes"] != expected["feature_hashes"]
            or {r.feature_id: r.record_sha256 for r in records} != worker["feature_hashes"]
        ):
            raise ValueError(f"Fresh worker did not reproduce the serial fingerprint for {uid}")
        raw = directory / "raw" / worker["raw_artifact"]
        original = require_raw_digest(raw, pilot["raw_artifact_sha256"][uid])
        # Corrupt only the exported copy in the disposable workspace, leaving the checksummed shard intact.
        damaged = bytearray(raw.read_bytes())
        damaged[rng.integers(len(damaged))] ^= 1
        raw.write_bytes(damaged)
        control = rejection(ValueError, lambda: require_raw_digest(raw, original))
        control["tampered_sha256"] = file_hash(raw)
        if run_array_task(directory, index) != worker:
            raise ValueError(f"Worker recovery changed the result for {uid}")
        verified[uid] = dict(
            array_index=index,
            condition_sha256=worker["condition_sha256"],
            feature_hashes=worker["feature_hashes"],
            raw_tamper_control=control,
            recovered_raw_sha256=require_raw_digest(raw, original),
        )
    return dict(
        **manifest_identity(manifest, recorded),
        array_directive=directive,
        sbatch_sha256=file_hash(script),
        verified_array_tasks=verified,
        raw_tampering_accepted=sum(not t["raw_tamper_control"]["rejected"] for t in verified.values()),
        execution="Generated Slurm entry point executed locally in a fresh process for each cold task and "
        "again for recovery. The manifest input hash identifies the archive run.",
    )


def run_benchmark(pytest_log=None, manifest_dir=None):
    recorded = None
    if pytest_log is None:
        archive = json.loads(ARCHIVE.read_bytes())
        verification, recorded = archive["local_verification"], archive[ATLAS]
    else:
        verification = read_verification(pytest_log)
    rows = {row.condition_id: row for row in sc.pilot_condition_dataset()}
    manifests = sc.default_source_manifests(ROOT)
    factory = sc.FingerprintFactory(root=ROOT)
    dataset = sc0_dataset(rows, factory.registry, manifests)
    with TemporaryDirectory() as tmp:
        raw, array = Path(tmp) / "raw", Path(tmp) / "array"
        batch = factory.run_batch(rows.values(), raw_artifact_dir=raw)
        features = {uid: {} for uid in rows}
        for r in batch.records:
            features[r.condition_id][r.feature_id] = r
        pilot = atlas(batch, factory.registry, features, raw, recorded)
        pilot["slurm_array_replay"] = slurm_replay(
            rows, pilot, array, None if recorded is None else recorded["slurm_array_replay"]
        )
        baselines = fp0_baselines(rows, features, factory)
        gates = [record.to_dict() for record in sc.run_matched_accuracy_benchmarks(factory)]
        if manifest_dir is not None:
            manifest_dir.mkdir(parents=True, exist_ok=True)
            for name in ("sc1_manifest.json", "submit_sc1.sbatch"):
                shutil.copy2(array / name, manifest_dir / name)
            shutil.copytree(raw, manifest_dir / "raw", dirs_exist_ok=True)
    return dict(
        metadata=metadata(manifests),
        sc0_dataset_and_protocol=dataset,
        fp0_external_database_audit_and_baselines=baselines,
        fp1_catalog_and_pilot_atlas=pilot,
        matched_accuracy_benchmarks=gates,
        local_verification=verification,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--manifest-dir", type=Path, help="Also keep the runnable Slurm manifest, script and pilot NPZs."
    )
    parser.add_argument(
        "--pytest-log", type=Path, help="Record fresh tier timings and a measured full-suite transcript."
    )
    args = parser.parse_args()
    result = run_benchmark(args.pytest_log, args.manifest_dir)
    payload = (
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / args.output.name
        staging.write_bytes(payload)
        staging.replace(args.output)
    print(f"{sha256(payload).hexdigest()}  {args.output}")


if __name__ == "__main__":
    main()
