"""Portable S8 manifests, Slurm array worker and compact offline discovery fixture."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from mattercu.contracts.discovery import DiscoveryJobManifest, EnsembleMemberSpec, GroupedSplitSpec
from mattercu.contracts.hashing import canonical_hash, code_tree_hash, file_hash
from mattercu.contracts.records import ProvenanceRecord
from mattercu.discovery._native import native_observables
from mattercu.discovery._supercell import shortest_image, site_distances
from mattercu.discovery.cross_material import (
    MaterialFamilyRecord,
    build_reference_material_batch,
    evaluate_grouped_holdout,
)
from mattercu.discovery.ensembles import EnsembleMember, generate_qe_relax_bundle
from mattercu.discovery.inverse_design import ActiveDiscoveryLoop, ConstrainedInverseDesigner
from mattercu.electronic.workflow import SlurmConfig
from mattercu.structure.crystal import Material, Site
from mattercu.workflows import TaskStore


_SCHEMA = "mattercu.discovery.s8.v1"
_PACKAGE_SOURCES = "mattercu_python_sources_v1"


def _manifest_code_hash(scheme):
    if scheme == "git_tree":
        return code_tree_hash()
    if scheme != _PACKAGE_SOURCES:
        raise ValueError(f"Unknown discovery code hash scheme {scheme!r}")
    package = Path(__file__).resolve().parents[1]
    return canonical_hash({p.relative_to(package).as_posix(): file_hash(p) for p in package.rglob("*.py")})


def _publish(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        stream.write(content)
        temporary = Path(stream.name)
    temporary.replace(path)


def _json(data):
    def numeric(value):
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        raise TypeError(f"Unsupported manifest value {type(value).__name__}")

    return (
        json.dumps(data, default=numeric, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
        + "\n"
    )


def _task_input(item, seed):
    if isinstance(item, EnsembleMemberSpec):
        spec, mat, needs_relax = item, None, False
    elif isinstance(item, EnsembleMember):
        spec, mat, needs_relax = item.spec, item.material, item.requires_vc_relax
    elif isinstance(item, MaterialFamilyRecord):
        spec, mat = item.member, item.material
        needs_relax = not item.pressure_audit()[0] or bool(mat.metadata.get("requires_vc_relax"))
    else:
        raise TypeError("Supply ensemble members, material family records or member specifications")
    task = dict(
        member=asdict(spec),
        seed=seed,
        epistemic_status=spec.epistemic_status,
        operation="specification_audit",
    )
    if mat is not None:
        keys = (
            "native_model",
            "archive_sha256",
            "inplane_strain",
            "pressure_gpa",
            "ligand_scale",
            "data_category",
            "requires_vc_relax",
            "pressure_reason",
        )
        task["geometry"] = dict(
            lattice=mat.lattice.tolist(),
            sites=[dict(asdict(s), frac_coords=s.frac_coords.tolist()) for s in mat.sites],
            metadata={k: mat.metadata[k] for k in keys if k in mat.metadata},
        )
        task["operation"] = "native_forward" if "native_model" in mat.metadata else "geometry_audit"
    if isinstance(item, MaterialFamilyRecord):
        task.update(
            stability=asdict(item.stability),
            provenance=item.provenance.to_dict(),
            audit_flags=item.audit_flags,
            pressure_policy=asdict(item.pressure_policy) if item.pressure_policy else None,
        )
    if needs_relax:
        task["operation"] = "plan_vc_relax"
    # Fingerprint the same scalar types the worker reads from JSON.
    return spec, json.loads(_json(task))


def _qe_task(item, spec, task, pseudos, root, slurm, code):
    """Stage supplied UPFs and bind their bytes. Filenames alone produce preparation-only tasks."""
    needed = {s.species for s in item.material.sites}
    files = {s: Path(pseudos[s]) for s in sorted(needed)}
    names = {s: p.name for s, p in files.items()}
    digests = {s: file_hash(p) if p.is_file() else None for s, p in files.items()}
    if len(set(names.values())) != len(set(zip(names.values(), digests.values()))):
        raise ValueError("Distinct UPFs must have distinct filenames in a QE bundle")
    task["pseudopotentials"] = {s: dict(filename=names[s], sha256=digests[s]) for s in files}
    directory = Path("qe") / canonical_hash([task, asdict(slurm), _SCHEMA, code])
    with TemporaryDirectory(dir=root) as scratch:
        staged = Path(scratch)
        (staged / "pseudo").mkdir()
        for s, path in files.items():
            if digests[s]:
                target = staged / "pseudo" / names[s]
                shutil.copyfile(path, target)
                if file_hash(target) != digests[s]:
                    raise ValueError(f"UPF changed during staging: {path}")
        decks = generate_qe_relax_bundle(
            EnsembleMember(spec, item.material, True),
            staged,
            names,
            slurm=replace(slurm, array=None, array_concurrency=None),
            include_phonons=True,
        )
        task["qe_files_sha256"] = {p.name: file_hash(p) for p in decks.values()}
        dest = root / directory
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            try:
                staged.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
        _verify_qe_files(task, dest)
    task.update(
        qe_directory=directory.as_posix(),
        operation="qe_vc_relax_phonons" if all(digests.values()) else "prepare_qe_inputs",
    )


def _verify_qe_files(task, directory):
    for name, digest in task["qe_files_sha256"].items():
        if file_hash(directory / name) != digest:
            raise ValueError(f"QE deck checksum mismatch for {name}")
    for upf in task["pseudopotentials"].values():
        if upf["sha256"] and file_hash(directory / "pseudo" / upf["filename"]) != upf["sha256"]:
            raise ValueError(f"UPF checksum mismatch for {upf['filename']}")


def build_discovery_job_manifest(
    members,
    out_dir,
    *,
    pseudopotentials=None,
    slurm=None,
    seed=1708,
    grouped_split=None,
    recommendations=None,
    portable_source_hash=False,
) -> DiscoveryJobManifest:
    """Write discovery_manifest.json and an array script. Submit from out_dir.

    MaterialFamilyRecord carries native parameters. Geometry-only members receive a geometry
    audit, bare specifications a specification audit. Flagged structures can receive QE decks.
    Portable archives fingerprint package source bytes independently of the enclosing Git tree.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Seed must be an integer")
    items = list(members)
    rows = sorted([(*_task_input(item, seed), item) for item in items], key=lambda row: row[0].member_id)
    if not rows or len({spec.member_id for spec, _, _ in rows}) != len(rows):
        raise ValueError("Manifest requires a nonempty collection of unique member IDs")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    slurm = slurm or SlurmConfig(
        job_name="mattercu_s8",
        ntasks_per_node=1,
        cpus_per_task=2,
        mem_gb=4,
        array_concurrency=4,
        modules=(),
    )
    if slurm.array is None:
        slurm = replace(slurm, array=f"0-{len(rows)-1}")
    indices, sep, concurrency = slurm.array.partition("%")
    if sep and not re.fullmatch(r"[1-9]\d*", concurrency):
        raise ValueError("Invalid Slurm array concurrency")
    for span in indices.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+)(?::[1-9]\d*)?)?", span)
        if not match or not int(match[1]) <= int(match[2] or match[1]) < len(rows):
            raise ValueError("Slurm array indices must identify zero-based manifest rows")
    scheme = _PACKAGE_SOURCES if portable_source_hash else "git_tree"
    code = _manifest_code_hash(scheme)
    store = TaskStore(root / "tasks", schema=_SCHEMA, code_hash=code)
    tasks = [row[1] for row in rows]
    statuses = (
        {r["candidate_id"]: r["epistemic_status"] for r in recommendations.rejected_or_failed_cases}
        if recommendations
        else {}
    )
    for spec, task, item in rows:
        task["epistemic_status"] = statuses.get(task["member"]["member_id"], task["epistemic_status"])
        task["member"]["epistemic_status"] = task["epistemic_status"]
        if task["operation"] == "plan_vc_relax" and pseudopotentials:
            _qe_task(item, spec, task, pseudopotentials, root, slurm, code)
    specs = tuple(replace(spec, epistemic_status=task["epistemic_status"]) for spec, task, _ in rows)
    domain = dict(
        material_families=sorted({s.material_family for s in specs}),
        structure_types=sorted({s.structure_type for s in specs}),
        compositions=sorted({s.formula for s in specs}),
        sampled_pressures_gpa=sorted({s.pressure_gpa for s in specs}),
        sampled_strain_tensors=sorted({s.strain_tensor_diag for s in specs}),
        sampled_ligand_scales=sorted(
            {t["geometry"]["metadata"].get("ligand_scale", 1.0) for t in tasks if "geometry" in t}
        ),
        fixed_b0_restricted_members=[
            t["member"]["member_id"]
            for t in tasks
            if t["operation"] in ("plan_vc_relax", "prepare_qe_inputs", "qe_vc_relax_phonons")
        ],
        scope="Sampled oxide cells and declared magnetic/cluster models. Phase crossings require variable-cell verification.",
    )
    inputs = dict(
        schema=_SCHEMA,
        code_tree_hash=code,
        seed=seed,
        slurm=asdict(slurm),
        tasks=tasks,
        domain_of_applicability=domain,
    )
    if portable_source_hash:
        inputs["code_hash_scheme"] = scheme
    if grouped_split is not None:
        inputs["grouped_split"] = asdict(grouped_split)
    if recommendations is not None:
        inputs["recommended_ids"] = recommendations.candidate_ids
    digest = canonical_hash(inputs)
    manifest = DiscoveryJobManifest(
        "s8-" + digest,
        specs,
        ProvenanceRecord("unverified_prediction", "S8 task specifications", seed=seed),
        grouped_split=grouped_split,
        recommendations=recommendations,
        code_tree_hash=code,
        input_hash=digest,
        input_manifest=inputs,
        task_keys={t["member"]["member_id"]: store.key(t) for t in tasks},
        domain_of_applicability=domain,
    )
    script = (
        slurm.render_header() + '\nset -euo pipefail\ncd "${SLURM_SUBMIT_DIR:-$PWD}"\n'
        f'python -m mattercu.discovery.workflows discovery_manifest.json "${{SLURM_ARRAY_TASK_ID:-0}}" {digest}\n'
    )
    _publish(root / "discovery_array.slurm", script)
    _publish(root / "discovery_manifest.json", _json(asdict(manifest)))
    return manifest


def _run_array_task(path, index, expected_hash):
    manifest = json.loads(path.read_text())
    inputs = manifest["input_manifest"]
    if canonical_hash(inputs) != expected_hash or manifest["input_hash"] != expected_hash:
        raise ValueError("Discovery input manifest checksum mismatch")
    if _manifest_code_hash(inputs.get("code_hash_scheme", "git_tree")) != inputs["code_tree_hash"]:
        raise ValueError("Worker source differs from the frozen code tree")
    if not 0 <= index < len(inputs["tasks"]):
        raise ValueError("Slurm array index outside manifest")
    task = inputs["tasks"][index]
    key = task["member"]["member_id"]
    store = TaskStore(path.parent / "tasks", schema=_SCHEMA, code_hash=inputs["code_tree_hash"])
    if store.key(task) != manifest["task_keys"][key]:
        raise ValueError("Discovery task key mismatch")
    directory = path.parent / task.get("qe_directory", ".")
    if "qe_directory" in task:
        _verify_qe_files(task, directory)
    claim = store.claim(task, wait=True)
    if claim is None:
        return
    with claim:
        operation = task["operation"]
        result = dict(candidate_id=key, epistemic_status=task["epistemic_status"], operation=operation)
        if operation in ("geometry_audit", "native_forward"):
            geo = task["geometry"]
            mat = Material(geo["lattice"], [Site(**s) for s in geo["sites"]], key, geo["metadata"])
            distances = site_distances(mat)
            np.fill_diagonal(distances, np.inf)
            result["min_interatomic_distance_ang"] = min(shortest_image(mat.lattice), float(distances.min()))
            if operation == "native_forward":
                result.update(native_observables(mat))
        if operation == "qe_vc_relax_phonons":
            subprocess.run(
                ["bash", "submit_slurm.sh"],
                cwd=directory,
                env=dict(os.environ, SLURM_SUBMIT_DIR=str(directory.resolve())),
                check=True,
            )
            _verify_qe_files(task, directory)
            result.update(
                {
                    name + "_sha256": file_hash(directory / (name + ".out"))
                    for name in ("vc-relax", "scf", "ph")
                }
            )
        store.commit(claim, result)


def run_discovery_fixture(fixture_name="compact_oxide_s8", out_dir=None, write_manifest=False):
    """Run deterministic model validation and design locally. The optional manifest is ready for staging."""
    if fixture_name != "compact_oxide_s8":
        raise ValueError(f"Unknown discovery fixture {fixture_name!r}")
    records = build_reference_material_batch()
    validations = {}
    for by, reserved in (
        ("material_family", "altermagnet"),
        ("structure_type", "I4/mmm"),
        ("pressure_regime", "high_pressure"),
        ("composition", "SrLa3Cu4O8"),
    ):
        groups = {r.group_label(by) for r in records}
        split = GroupedSplitSpec(by, tuple(sorted(groups - {reserved})), (reserved,))
        validations[by] = asdict(evaluate_grouped_holdout(records, split))
    designer = ConstrainedInverseDesigner()
    initial = [
        r
        for r in records
        if r.member.pressure_gpa in (0, 12)
        and r.material.metadata["inplane_strain"] == 0
        and r.member.material_family != "altermagnet"
        and not r.material.metadata["native_model"].get("metastable_reference")
    ]
    pool = [r for r in records if r.member.pressure_gpa == 4]
    parent = next(r for r in initial if r.group_label("composition") == "SrCuO2")
    high_pressure = designer.design_at(parent, pressure_gpa=65)
    ligand = designer.design_at(parent, strain=-0.004, ligand_scale=1.05)
    decoupled = designer.design_at(parent, strain=-0.004, ligand_scale=0.0)
    trials = (high_pressure, ligand, decoupled)
    bundle = ActiveDiscoveryLoop(designer).run(initial, [*pool, *trials])
    root = Path(out_dir) if out_dir is not None else (Path.cwd() if write_manifest else None)
    with TemporaryDirectory() as scratch:
        manifest = build_discovery_job_manifest(
            (*records, *trials),
            root if write_manifest else scratch,
            grouped_split=GroupedSplitSpec(**validations["material_family"]["split"]),
            recommendations=bundle,
        )
    summary = dict(
        fixture=fixture_name,
        epistemic_status="theoretical_candidate",
        reference_members=[
            dict(
                candidate_id=r.member.member_id,
                epistemic_status=r.epistemic_status,
                material_family=r.member.material_family,
                structure_type=r.member.structure_type,
                composition=r.group_label("composition"),
                feature_vector=r.feature_vector,
                provenance=r.provenance.to_dict(),
                observables=r.observables,
                audit_flags=r.audit_flags,
                stability=asdict(r.stability),
            )
            for r in records
        ],
        feature_names=MaterialFamilyRecord.feature_names,
        observable_definitions={
            "magnon_zone_boundary_mev": "Highest LSWT energy at (1/2,0,0) in planar structural or corundum primitive reciprocal units.",
            "dd_peak_ev": "Strongest crossed-polarization local KH transition above 0.15 eV with fewer than 0.5 ligand holes.",
            "ct_gap_ev": "Lowest neutral cluster excitation above 0.15 eV with at least 0.5 ligand holes.",
        },
        grouped_holdouts=validations,
        recommendations=asdict(bundle),
        manifest=dict(
            job_id=manifest.job_id,
            input_hash=manifest.input_hash,
            code_tree_hash=manifest.code_tree_hash,
            task_count=len(manifest.task_keys),
            domain_of_applicability=manifest.domain_of_applicability,
        ),
    )
    # Return the exact JSON representation written by the CLI, including array/list conversion.
    encoded = _json(summary)
    if root is not None:
        _publish(root / "discovery_summary.json", encoded)
    return json.loads(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Execute one frozen discovery task under a TaskStore claim.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("input_hash")
    args = parser.parse_args()
    _run_array_task(args.manifest, args.index, args.input_hash)
