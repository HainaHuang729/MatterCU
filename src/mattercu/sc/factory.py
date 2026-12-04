"""Execute tiered FP1 fingerprints on individual material conditions or a batch."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import csv
from dataclasses import fields, replace
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from zipfile import ZipFile, ZipInfo

import numpy as np

from mattercu.contracts.sc import CostLevel, FeatureRecord, FingerprintBatchResult, MaterialConditionRecord
from mattercu.sc import _geometry, _inputs
from mattercu.sc._inputs import Estimate, Inputs, NO_WANNIER, cif_path, missing, model_key, proxy_note
from mattercu.sc.catalog import FingerprintRegistry, default_fingerprint_registry
from mattercu.sc.audit import evaluate_pavarini_baseline

if TYPE_CHECKING:
    from mattercu.electronic.workflow import SlurmConfig

_LEVELS = ("L0", "L1", "L2", "L3")
_STATUSES = ("applicable", "missing_upstream", "unconverged", "not_applicable", "planned")
_SPIN = {"mag_zb_magnon_mev", "mag_bandwidth_mev", "mag_lswt_norm_sqw_weight", "spec_ins_zb_kinematic_ratio"}
_PARAMETERS = {"corr_u_dd_ev", "corr_jh_ev", "corr_delta_ct_ev"}
_RATIOS = {
    "elec_t2_over_t1_pavarini",
    "mag_j2_over_j1",
    "corr_covalency_ratio",
    "rixs_dd_to_ct_weight_ratio",
    "dim_u_over_w",
    "dim_delta_ct_over_u",
    "dim_abs_t2_over_t1",
    "dim_j1_over_abs_t1",
}


def _domain(row, uid):
    if uid.startswith("struct_"):
        return _geometry.structure_domain(row, uid)
    if uid in ("elec_t_perp_ev", "mag_j_perp_mev") and row.n_layers != 2:
        return "FP1 intrabilayer coupling requires a two-plane Cu/Ni dimer"
    if uid.startswith(("corr_", "rixs_", "spec_xas_")) and row.material_family not in (
        "nickelate",
        "cuprate",
    ):
        return "Cu/Ni d9/d8 ligand-hole cluster and L3 edge do not apply to this control"
    if row.parent_compound == "EuAl4" and (uid.startswith("mag_") or uid in _SPIN):
        return "no spin Hamiltonian for the EuAl4 intermetallic control in FP1"
    return None


def _unavailable(row, uid):
    if uid.startswith("elec_"):
        if model_key(row) not in ("nd", "slco", "bilayer", "sr", "strain"):
            return missing(NO_WANNIER)
        return missing(f"{uid} is absent from the archived hopping shells, band extrema or response report")
    if uid.startswith("lat_"):
        return missing("no matching S2 Gamma optical mode set at this composition, strain and pressure")
    if uid.startswith("mag_j"):
        return missing(f"no archived or literature-constrained {uid} exchange for this condition")
    if uid.startswith("struct_"):
        return missing(
            "the supplied CIF does not resolve the required ligand or plane environment",
            source=row.structure_ref,
        )
    if uid in _SPIN:
        return missing("no resolved exchange Hamiltonian for LSWT")
    if uid.startswith(("corr_", "rixs_", "spec_xas_")):
        return missing("no bundled Cu/Ni cluster parameters or resolved spectral window for this condition")
    return missing(f"no FP1 implementation or resolved inputs for {uid}")


def _derived(spec, observations):
    uid = spec.feature_id
    left, right = (observations[k] for k in spec.dependencies)
    a, b = left.value, right.value
    source = " | ".join(dict.fromkeys([left.source, right.source]))
    if uid == "corr_covalency_ratio":
        b += a
    elif uid == "dim_j1_over_abs_t1":
        b = 1000 * abs(b)
    if uid == "elec_t2_over_t1_pavarini":
        if a == 0:
            return missing("unresolved nearest-neighbor hopping scale", source=source)
        value = evaluate_pavarini_baseline(a, b)["r"]
    elif b == 0:
        return missing("undefined ratio with a zero normalization scale", source=source)
    else:
        value = a / b
        if uid == "dim_abs_t2_over_t1":
            value = abs(value)
    return Estimate(
        value,
        spec.definition,
        "Derived ratio",
        source,
        parameter="Propagates both input parameter conventions.",
        physical=spec.normalization,
    )


def _atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def _artifact(arrays, directory, condition_id):
    if not arrays:
        return None, None
    # Empty axes document an uncomputed channel. No synthetic zero-intensity spectra.
    schema = dict(
        omega_ev=(0,),
        rixs_pi_intrinsic=(0,),
        rixs_sigma_intrinsic=(0,),
        rixs_pi_broadened=(0,),
        lswt_q_rlu=(0, 3),
        lswt_energies_mev=(0, 0),
    )
    arrays = {**{name: np.empty(shape) for name, shape in schema.items()}, **arrays}
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, data in sorted(arrays.items()):
            buf = BytesIO()
            np.lib.format.write_array(buf, np.asarray(data, dtype="<f8"), allow_pickle=False)
            # Explicit 1980 ZIP epoch. Identical data have identical hashes in memory and on disk.
            archive.writestr(ZipInfo(name + ".npy"), buf.getvalue())
    payload = stream.getvalue()
    digest = sha256(payload).hexdigest()
    filename = f"{quote(condition_id, safe='')}-{digest}.npz"
    if directory is not None:
        _atomic_write(Path(directory) / filename, payload)
    return digest, filename


def _spectral(uid):
    return uid in _SPIN or uid.startswith(
        ("rixs_", "spec_xas_", "corr_ligand_", "corr_metal_", "corr_covalency_")
    )


def _collect(estimates, wanted, operation, *args):
    if wanted:
        try:
            estimates.update(operation(*args))
        except (OSError, ValueError, KeyError) as exc:
            estimates.update({uid: missing(str(exc)) for uid in wanted})


def _observation(row, spec, limit, estimates, observations):
    uid = spec.feature_id
    if spec.status == "planned" or uid.startswith(("epc_", "pair_")):
        reason = (
            "external DFPT+EPW alpha2F calculation"
            if uid.startswith("epc_")
            else "converged finite-temperature pairing solver at 300 K"
        )
        return missing(f"deferred to #18 SC3: {reason} required", "planned")
    domain = _domain(row, uid)
    if domain:
        return missing(domain, "not_applicable")
    if spec.cost_level > limit:
        return missing(f"{spec.cost_level} exceeds max_cost_level={limit}")
    absent = [dep for dep in spec.dependencies if observations[dep].status != "applicable"]
    if absent:
        if uid.startswith("elec_") and any(observations[d].reason == NO_WANNIER for d in absent):
            return missing(NO_WANNIER)
        return missing("unavailable prerequisites: " + ", ".join(absent))
    if uid in _RATIOS:
        return _derived(spec, observations)
    return estimates.get(uid) or _unavailable(row, uid)


class FingerprintFactory:
    """A factory caches verified inputs. Spectra, feature values and timings belong to the current run."""

    def __init__(self, registry: FingerprintRegistry | None = None, root: Path | None = None):
        self.registry = default_fingerprint_registry() if registry is None else registry
        self.inputs = Inputs(root)

    def load_structure(self, record):
        """Load the registered CIF and apply any declared structural transformation."""
        return _geometry.load_structure(record, self.inputs)

    def _geometry(self, row, material):
        if material is None:
            material = self.load_structure(row)
            source = self.inputs.source(cif_path(row.structure_ref))
        else:
            from mattercu.contracts.hashing import canonical_hash

            # This optional entry point also accepts perturbed test cells.
            source = "Supplied periodic cell " + canonical_hash(
                [material.lattice, material.frac_coords, [s.species for s in material.sites]]
            )
        return _geometry.geometry(row, material, source)

    def _spin(self, row, estimates, wanted, arrays, material):
        from mattercu.sc._spectra import spin_spectrum
        from mattercu.spectroscopy.lswt import UnstableMagneticStateError

        j1 = estimates.get("mag_j1_mev")
        if j1 is None or j1.value is None:
            return {}
        separation = None
        if model_key(row) == "bilayer":
            interlayer = estimates.get("mag_j_perp_mev")
            if interlayer is None or interlayer.value is None:
                return {
                    uid: missing("bilayer spin model needs a resolved interplane exchange") for uid in wanted
                }
            spacing = estimates.get("struct_d_interlayer_ang")
            if spacing is None:
                spacing = self._geometry(row, material).get("struct_d_interlayer_ang")
            if spacing is None or spacing.value is None:
                return {
                    uid: missing("bilayer spin model needs a resolved interplane separation")
                    for uid in wanted
                }
            separation = spacing.value
        if model_key(row) == "fe":
            self.inputs.path(cif_path(row.structure_ref))
        try:
            values, raw = spin_spectrum(row, estimates, separation)
        except (UnstableMagneticStateError, np.linalg.LinAlgError) as exc:
            return {uid: missing(str(exc), "unconverged", j1.source) for uid in wanted}
        arrays.update(raw)
        return values

    def _cluster(self, row, wanted, arrays):
        from mattercu.sc import _spectra

        if model_key(row) not in ("sr", "strain", "slco", "lco", "bilayer", "nd"):
            return {}
        params, source = _spectra.cluster_parameters(row, self.inputs)
        values = _spectra.cluster_scalars(params, source)
        if wanted - _PARAMETERS:
            try:
                spectral, raw = _spectra.cluster_spectrum(params, source)
                arrays.update(raw)
                values.update(spectral)
            except np.linalg.LinAlgError as exc:
                values.update({uid: missing(str(exc), "unconverged", source) for uid in wanted - _PARAMETERS})
        return values

    def _evaluate(self, row, specs, limit, raw_dir, material=None):
        estimates, observations, arrays = {}, {}, {}
        elapsed = dict.fromkeys(_LEVELS, 0.0)
        for level in _LEVELS:
            tier = [s for s in specs if s.cost_level == level]
            wanted = {s.feature_id for s in tier if level <= limit and not _domain(row, s.feature_id)}
            direct = wanted - _RATIOS
            start = perf_counter()
            if level == "L0":
                _collect(estimates, {i for i in direct if i.startswith("comp_")}, _geometry.composition, row)
                _collect(
                    estimates, {i for i in direct if i.startswith("struct_")}, self._geometry, row, material
                )
            elif level == "L1":
                _collect(
                    estimates,
                    {i for i in direct if i.startswith("elec_")},
                    _inputs.electronic,
                    row,
                    self.inputs,
                )
                _collect(
                    estimates, {i for i in direct if i.startswith("mag_")}, _inputs.exchange, row, self.inputs
                )
                _collect(estimates, direct & {"lat_gamma_min_optical_cm1"}, _inputs.phonon, row, self.inputs)
            elif level == "L2":
                spin = direct & _SPIN
                cluster = {i for i in direct if i.startswith(("corr_", "rixs_", "spec_xas_"))}
                _collect(estimates, spin, self._spin, row, estimates, spin, arrays, material)
                _collect(estimates, cluster, self._cluster, row, cluster, arrays)
            for spec in tier:
                observations[spec.feature_id] = _observation(row, spec, limit, estimates, observations)
            if wanted:
                elapsed[level] = perf_counter() - start

        start = perf_counter()
        digest, filename = _artifact(arrays, raw_dir, row.condition_id)
        if arrays:
            elapsed["L2"] += perf_counter() - start
        sample = row.proxy_structure_note or row.stoichiometry_note
        condition = f"{row.formula}, {row.actual_phase}, {row.pressure_gpa:g} GPa, strain {row.epitaxial_strain_pct:g}%, {row.sample_form}"
        features = []
        proxy = proxy_note(row)
        for spec in specs:
            uid = spec.feature_id
            obs = observations[uid]
            source = obs.source
            if spec.cost_level in ("L1", "L2") and obs.value is not None and proxy:
                source += ". " + proxy
            features.append(
                FeatureRecord(
                    row.condition_id,
                    uid,
                    obs.value,
                    spec.unit,
                    spec.definition,
                    obs.method,
                    obs.model,
                    source,
                    None,
                    dict(
                        numerical_discretization=obs.numerical,
                        parameter=obs.parameter,
                        physical_model=obs.physical,
                        experimental_sample=sample,
                    ),
                    obs.status,
                    condition,
                    obs.reason,
                    digest if _spectral(uid) and obs.value is not None else None,
                )
            )
        return tuple(features), observations, elapsed, filename

    def compute_condition(
        self,
        record: MaterialConditionRecord,
        feature_ids=None,
        max_cost_level: CostLevel = "L3",
        raw_artifact_dir: Path | None = None,
        *,
        material=None,
    ) -> tuple[FeatureRecord, ...]:
        """Return requested rows and their prerequisites, including explicit out-of-budget diagnostics."""
        specs = self._selection(feature_ids, max_cost_level)
        return self._evaluate(record, specs, max_cost_level, raw_artifact_dir, material)[0]

    def _selection(self, feature_ids, limit):
        if limit not in _LEVELS:
            raise ValueError(f"Unknown cost level {limit}")
        return self.registry.resolve_execution_order(feature_ids)

    def run_batch(
        self,
        records: Iterable[MaterialConditionRecord],
        feature_ids=None,
        max_cost_level: CostLevel = "L3",
        raw_artifact_dir: Path | None = None,
        batch_id="fp1_pilot",
    ) -> FingerprintBatchResult:
        rows = tuple(records)
        ids = tuple(r.condition_id for r in rows)
        if not rows or len(ids) != len(set(ids)):
            raise ValueError("A batch requires unique condition IDs and at least one condition")
        specs = self._selection(feature_ids, max_cost_level)
        features, reasons, missing_by_feature = [], Counter(), Counter()
        totals = Counter(dict.fromkeys(_STATUSES, 0))
        by_tier = {level: totals.copy() for level in _LEVELS}
        by_category, by_condition, raw = {}, {}, {}
        elapsed = dict.fromkeys(_LEVELS, 0.0)
        origins = Counter(computed_live=0, reused_archived=0)
        origins_by_tier = {level: origins.copy() for level in _LEVELS}
        for row in rows:
            result, observations, times, filename = self._evaluate(
                row, specs, max_cost_level, raw_artifact_dir
            )
            features.extend(result)
            if filename:
                raw[row.condition_id] = filename
            counts = Counter(dict.fromkeys(_STATUSES, 0))
            for level, seconds in times.items():
                elapsed[level] += seconds
            for spec in specs:
                obs = observations[spec.feature_id]
                counts[obs.status] += 1
                by_tier[spec.cost_level][obs.status] += 1
                by_category.setdefault(spec.category, Counter(dict.fromkeys(_STATUSES, 0)))[obs.status] += 1
                if obs.value is None:
                    reasons[obs.reason] += 1
                    missing_by_feature[spec.feature_id] += 1
                else:
                    origins[obs.origin] += 1
                    origins_by_tier[spec.cost_level][obs.origin] += 1
            totals.update(counts)
            by_condition[row.condition_id] = dict(counts)
        experiment = [r for r in rows if r.is_experimental_condition]
        coverage = dict(
            total_records=len(features),
            by_status=dict(totals),
            by_cost_level=by_tier,
            by_category=by_category,
            by_condition=by_condition,
            total_conditions=len(rows),
            independent_parents=len({r.parent_compound for r in experiment}),
            experimental_conditions=len(experiment),
            excluded_virtual_controls=len(rows) - len(experiment),
        )
        return FingerprintBatchResult(
            batch_id,
            self.registry.CATALOG_VERSION,
            ids,
            tuple(features),
            coverage,
            dict(by_reason=dict(reasons), by_feature=dict(missing_by_feature)),
            dict(
                max_cost_level=max_cost_level,
                wall_seconds_by_tier=elapsed,
                **origins,
                origins_by_cost_level=origins_by_tier,
                raw_artifacts=raw,
            ),
        )


def export_feature_table_csv(batch: FingerprintBatchResult, path: Path) -> Path:
    """One row per (condition, descriptor). Empty scalar fields are null and budgets are JSON."""
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=[f.name for f in fields(FeatureRecord)])
    writer.writeheader()
    for rec in batch.records:
        row = rec.to_dict()
        row["error_budget"] = json.dumps(row["error_budget"], sort_keys=True, ensure_ascii=False)
        if isinstance(row["value"], list):
            row["value"] = json.dumps(row["value"])
        writer.writerow(row)
    return _atomic_write(Path(path), output.getvalue().encode("utf-8"))


_SCHEMA = "mattercu.sc.fp1.array.v1"
_MANIFEST = "sc1_manifest.json"


def _code_digest(portable):
    from mattercu.contracts.hashing import canonical_hash, code_tree_hash, file_hash

    if portable:
        package = Path(__file__).resolve().parents[1]
        return canonical_hash(
            {p.relative_to(package).as_posix(): file_hash(p) for p in package.rglob("*.py")}
        )
    return code_tree_hash()


def _source_names(row, limit):
    files = {cif_path(row.structure_ref)}
    if limit >= "L1":
        key = model_key(row)
        if key in ("sr", "strain"):
            files.update((_inputs.SR, _inputs.S2))
        elif key == "slco":
            files.add(_inputs.S2)
        elif key == "bilayer":
            files.update((_inputs.LA, _inputs.S2))
        elif key == "nd":
            files.update((_inputs.HR, _inputs.TB2J))
            if limit >= "L2":
                files.update((_inputs.ND, _inputs.S2))
        elif key == "lco" and limit >= "L2":
            files.add(_inputs.S2)
    return sorted(files)


def _task_inputs(task, inputs):
    return dict(
        condition=task["condition"],
        max_cost_level=task["max_cost_level"],
        catalog_version=task["catalog_version"],
        source_hashes=task["sources"],
        source_artifacts={name: str(inputs.path(name)) for name in task["sources"]},
    )


def build_fingerprint_slurm_manifest(
    records,
    output_dir: Path,
    max_cost_level: CostLevel = "L3",
    slurm_config: SlurmConfig | None = None,
    portable_source_hash=True,
) -> dict[str, Any]:
    """Freeze input bytes and condition records. Submit submit_sc1.sbatch from output_dir."""
    import re

    from mattercu.contracts.hashing import canonical_hash
    from mattercu.electronic.workflow import SlurmConfig
    from mattercu.workflows import TaskStore

    rows = tuple(records)
    if not rows or len(rows) != len({r.condition_id for r in rows}) or max_cost_level not in _LEVELS:
        raise ValueError("Expected distinct condition IDs, at least one task and a valid cost level")
    directory = Path(output_dir)
    config = slurm_config or SlurmConfig(
        job_name="mattercu_sc1", nodes=1, ntasks_per_node=1, cpus_per_task=1, modules=()
    )
    config = replace(config, array=config.array or f"0-{len(rows)-1}")
    indices, marker, concurrency = config.array.partition("%")
    if marker and not re.fullmatch(r"[1-9]\d*", concurrency):
        raise ValueError("Slurm array concurrency must be a positive integer")
    for span in indices.split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+)(?::[1-9]\d*)?)?", span)
        if not m or not int(m[1]) <= int(m[2] or m[1]) < len(rows):
            raise ValueError("Slurm array indices must identify zero-based manifest tasks")
    code = _code_digest(portable_source_hash)
    store = TaskStore(directory / "tasks", schema=_SCHEMA, code_hash=code)
    inputs = Inputs(None)
    tasks = []
    for row in rows:
        names = _source_names(row, max_cost_level)
        sources = {name: inputs.digest(name) for name in names}
        task = dict(
            condition=row.to_dict(),
            max_cost_level=max_cost_level,
            catalog_version=FingerprintRegistry.CATALOG_VERSION,
            sources=sources,
        )
        task["input_hash"] = store.key(_task_inputs(task, inputs))
        tasks.append(task)
    manifest = dict(
        schema=_SCHEMA,
        code_tree_hash=code,
        portable_source_hash=portable_source_hash,
        max_cost_level=max_cost_level,
        tasks=tasks,
    )
    manifest["input_hash"] = canonical_hash(manifest)
    _atomic_write(directory / _MANIFEST, (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode())
    script = (
        config.render_header()
        + """
set -euo pipefail
# Under Slurm the script is spooled. Submit from the manifest directory or pass its path as argument 1.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
manifest=${1:-"${SLURM_SUBMIT_DIR:-$script_dir}/sc1_manifest.json"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec "${PYTHON:-python3}" -m mattercu.cli sc worker "$manifest" "${SLURM_ARRAY_TASK_ID:?missing array index}"
"""
    )
    _atomic_write(directory / "submit_sc1.sbatch", script.encode()).chmod(0o755)
    return manifest


def run_fingerprint_array_worker(manifest_path: Path, array_index: int) -> dict[str, Any]:
    """Verify a portable manifest, then recover or atomically commit one pickle-free feature shard."""
    from mattercu.contracts.hashing import canonical_hash
    from mattercu.contracts.sc import TcMeasurement
    from mattercu.workflows import TaskStore

    directory = Path(manifest_path).resolve().parent
    manifest = json.loads(Path(manifest_path).read_bytes())
    digest = manifest.pop("input_hash")
    if manifest["schema"] != _SCHEMA or canonical_hash(manifest) != digest:
        raise ValueError("Fingerprint manifest input_hash mismatch")
    code = _code_digest(manifest["portable_source_hash"])
    if code != manifest["code_tree_hash"]:
        raise ValueError("Fingerprint manifest code_tree_hash mismatch")
    if (
        isinstance(array_index, bool)
        or not isinstance(array_index, int)
        or not 0 <= array_index < len(manifest["tasks"])
    ):
        raise ValueError("Array index is outside the manifest")
    task = manifest["tasks"][array_index]
    factory = FingerprintFactory()
    store = TaskStore(directory / "tasks", schema=_SCHEMA, code_hash=code)
    inputs = _task_inputs(task, factory.inputs)
    if task["input_hash"] != store.key(inputs):
        raise ValueError("Fingerprint task input_hash mismatch")
    claim = store.claim(inputs, wait=True)
    if claim is None:
        shard = store.recover(inputs)
        result = json.loads(shard["features_json"].tobytes())
        if "raw_npz" in shard:
            _atomic_write(directory / "raw" / result["raw_artifact"], shard["raw_npz"].tobytes())
        return result
    with claim:
        data = task["condition"].copy()
        data["tc"] = TcMeasurement(**data["tc"])
        row = MaterialConditionRecord(**data)
        batch = factory.run_batch(
            [row], max_cost_level=task["max_cost_level"], raw_artifact_dir=directory / "raw"
        )
        feature_hashes = {r.feature_id: r.record_sha256 for r in batch.records}
        raw = batch.resource_accounting["raw_artifacts"].get(row.condition_id)
        result = dict(
            condition_id=row.condition_id,
            input_hash=claim.key,
            code_tree_hash=code,
            feature_hashes=feature_hashes,
            condition_sha256=canonical_hash(feature_hashes),
            records=[r.to_dict() for r in batch.records],
            raw_artifact=raw,
        )
        shard = {
            "features_json": np.frombuffer(
                json.dumps(result, sort_keys=True, allow_nan=False).encode(), dtype=np.uint8
            )
        }
        if raw:
            shard["raw_npz"] = np.frombuffer((directory / "raw" / raw).read_bytes(), dtype=np.uint8)
        store.commit(claim, shard)
    return result
